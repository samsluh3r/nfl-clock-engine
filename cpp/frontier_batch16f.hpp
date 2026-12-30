#pragma once
// AVX-512 / portable FP32 B=16 batched single-drive 5-channel DP kernel.
// Processes 16 lambdas simultaneously per 512-bit register (__m512) using 8-byte MergedEntryF CSRs.
// Total C_stop + C_run = (5+3) * 3388 * 5 * 16 * 4 = 8.27 MiB (fits 100% in 16 MiB L3!).
// Unclipped J_lambda = W_total + lambda * P_viable (NO [0,1] clamps!).

namespace {

static constexpr int32_t BATCH_LF = 16;

struct alignas(64) Vec5BF {
    float d[5][BATCH_LF];
};

static inline void v5bf_zero(Vec5BF& a) {
    std::memset(a.d, 0, sizeof(a.d));
}

static inline void v5bf_set_scalar_all(Vec5BF& a, const Vec5& s) {
    for (int ch = 0; ch < 5; ++ch) {
        const float v = float(s.d[ch]);
        for (int b = 0; b < BATCH_LF; ++b) a.d[ch][b] = v;
    }
}

static inline void v5bf_add_w_scalar(Vec5BF& dst, float src_w, float w) {
    const float add = w * src_w;
#if defined(__AVX512F__)
    _mm512_store_ps(dst.d[4], _mm512_add_ps(_mm512_load_ps(dst.d[4]), _mm512_set1_ps(add)));
#else
    for (int b = 0; b < BATCH_LF; ++b) dst.d[4][b] += add;
#endif
}

static inline void v5bf_axpy_scalar_v5(Vec5BF& dst, const Vec5& src, float w) {
#if defined(__AVX512F__)
    for (int ch = 0; ch < 5; ++ch)
        _mm512_store_ps(dst.d[ch], _mm512_add_ps(_mm512_load_ps(dst.d[ch]), _mm512_set1_ps(w * float(src.d[ch]))));
#else
    for (int ch = 0; ch < 5; ++ch) {
        const float add = w * float(src.d[ch]);
        for (int b = 0; b < BATCH_LF; ++b) dst.d[ch][b] += add;
    }
#endif
}

static inline void v5bf_axpy(Vec5BF& __restrict__ dst, const Vec5BF& __restrict__ src, float w) {
#if defined(__AVX512F__)
    const __m512 wv = _mm512_set1_ps(w);
    _mm512_store_ps(dst.d[0], _mm512_fmadd_ps(wv, _mm512_load_ps(src.d[0]), _mm512_load_ps(dst.d[0])));
    _mm512_store_ps(dst.d[1], _mm512_fmadd_ps(wv, _mm512_load_ps(src.d[1]), _mm512_load_ps(dst.d[1])));
    _mm512_store_ps(dst.d[2], _mm512_fmadd_ps(wv, _mm512_load_ps(src.d[2]), _mm512_load_ps(dst.d[2])));
    _mm512_store_ps(dst.d[3], _mm512_fmadd_ps(wv, _mm512_load_ps(src.d[3]), _mm512_load_ps(dst.d[3])));
    _mm512_store_ps(dst.d[4], _mm512_fmadd_ps(wv, _mm512_load_ps(src.d[4]), _mm512_load_ps(dst.d[4])));
#else
    for (int ch = 0; ch < 5; ++ch)
        for (int b = 0; b < BATCH_LF; ++b)
            dst.d[ch][b] += w * src.d[ch][b];
#endif
}

static inline void v5bf_axpy_sub(Vec5BF& __restrict__ dst, const Vec5BF& __restrict__ a, const Vec5BF& __restrict__ b, float w) {
#if defined(__AVX512F__)
    const __m512 wv = _mm512_set1_ps(w);
    for (int ch = 0; ch < 5; ++ch) {
        __m512 diff = _mm512_sub_ps(_mm512_load_ps(a.d[ch]), _mm512_load_ps(b.d[ch]));
        _mm512_store_ps(dst.d[ch], _mm512_fmadd_ps(wv, diff, _mm512_load_ps(dst.d[ch])));
    }
#else
    for (int ch = 0; ch < 5; ++ch)
        for (int k = 0; k < BATCH_LF; ++k)
            dst.d[ch][k] += w * (a.d[ch][k] - b.d[ch][k]);
#endif
}

static inline Vec5 v5bf_extract(const Vec5BF& a, int b) {
    return {{double(a.d[0][b]), double(a.d[1][b]), double(a.d[2][b]), double(a.d[3][b]), double(a.d[4][b])}};
}

static inline void v5bf_insert(Vec5BF& a, int b, const Vec5& v) {
    for (int ch = 0; ch < 5; ++ch) a.d[ch][b] = float(v.d[ch]);
}

static inline void eval_merged_v5bf(
    const MergedEntryF* data, int32_t a0, int32_t a1,
    bool oob_all_stop, float p_oob_stop, float p_oob_run,
    const Vec5BF* __restrict__ cs_gen,
    const Vec5BF* __restrict__ cr_gen,
    const Vec5BF* __restrict__ c10_ags,
    const Vec5BF* __restrict__ c10_agr,
    const float* __restrict__ c10_agf,
    Vec5BF& __restrict__ out
) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps();
    auto fmadd = [&](const Vec5BF& s, float p) {
        __m512 w = _mm512_set1_ps(p);
        acc0 = _mm512_fmadd_ps(w, _mm512_load_ps(s.d[0]), acc0);
        acc1 = _mm512_fmadd_ps(w, _mm512_load_ps(s.d[1]), acc1);
        acc2 = _mm512_fmadd_ps(w, _mm512_load_ps(s.d[2]), acc2);
        acc3 = _mm512_fmadd_ps(w, _mm512_load_ps(s.d[3]), acc3);
        acc4 = _mm512_fmadd_ps(w, _mm512_load_ps(s.d[4]), acc4);
    };
    int32_t i = a0;
    while (i < a1) {
        const uint8_t bid = data[i].buf_id;
        if (bid < 5) {
            const Vec5BF* base = cs_gen + size_t(bid) * N_ST;
            while (i < a1 && data[i].buf_id == bid) { fmadd(base[data[i].dst], data[i].prob); ++i; }
        } else if (bid < 8) {
            const Vec5BF* base = cr_gen + size_t(bid - 5) * N_ST;
            while (i < a1 && data[i].buf_id == bid) { fmadd(base[data[i].dst], data[i].prob); ++i; }
        } else if (bid < 11) {
            const int32_t r = bid - 8;
            const Vec5BF* bs = cs_gen + size_t(r + 2) * N_ST;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { fmadd(bs[data[i].dst], data[i].prob); ++i; }
            } else {
                const Vec5BF* br = cr_gen + size_t(r) * N_ST;
                while (i < a1 && data[i].buf_id == bid) {
                    const int32_t d = data[i].dst; const float p = data[i].prob;
                    fmadd(bs[d], p * p_oob_stop); fmadd(br[d], p * p_oob_run); ++i;
                }
            }
        } else if (bid < 16) {
            const Vec5BF* base = c10_ags + size_t(bid - 11) * N_YDL;
            while (i < a1 && data[i].buf_id == bid) { fmadd(base[data[i].dst], data[i].prob); ++i; }
        } else if (bid < 19) {
            const Vec5BF* base = c10_agr + size_t(bid - 16) * N_YDL;
            while (i < a1 && data[i].buf_id == bid) { fmadd(base[data[i].dst], data[i].prob); ++i; }
        } else if (bid < 22) {
            const int32_t r = bid - 19;
            const Vec5BF* bs = c10_ags + size_t(r + 2) * N_YDL;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { fmadd(bs[data[i].dst], data[i].prob); ++i; }
            } else {
                const Vec5BF* br = c10_agr + size_t(r) * N_YDL;
                while (i < a1 && data[i].buf_id == bid) {
                    const int32_t d = data[i].dst; const float p = data[i].prob;
                    fmadd(bs[d], p * p_oob_stop); fmadd(br[d], p * p_oob_run); ++i;
                }
            }
        } else {
            const float* base = c10_agf + size_t(bid - 22) * N_YDL;
            while (i < a1 && data[i].buf_id == bid) {
                acc4 = _mm512_add_ps(acc4, _mm512_set1_ps(data[i].prob * base[data[i].dst]));
                ++i;
            }
        }
    }
    _mm512_store_ps(out.d[0], acc0);
    _mm512_store_ps(out.d[1], acc1);
    _mm512_store_ps(out.d[2], acc2);
    _mm512_store_ps(out.d[3], acc3);
    _mm512_store_ps(out.d[4], acc4);
#else
    v5bf_zero(out);
    for (int32_t i = a0; i < a1; ++i) {
        const uint8_t bid = data[i].buf_id;
        const int32_t dst = data[i].dst;
        const float p = data[i].prob;
        if (bid < 5) v5bf_axpy(out, cs_gen[size_t(bid) * N_ST + dst], p);
        else if (bid < 8) v5bf_axpy(out, cr_gen[size_t(bid - 5) * N_ST + dst], p);
        else if (bid < 11) {
            const int32_t r = bid - 8;
            if (oob_all_stop) v5bf_axpy(out, cs_gen[size_t(r + 2) * N_ST + dst], p);
            else { v5bf_axpy(out, cs_gen[size_t(r + 2) * N_ST + dst], p * p_oob_stop); v5bf_axpy(out, cr_gen[size_t(r) * N_ST + dst], p * p_oob_run); }
        } else if (bid < 16) v5bf_axpy(out, c10_ags[size_t(bid - 11) * N_YDL + dst], p);
        else if (bid < 19) v5bf_axpy(out, c10_agr[size_t(bid - 16) * N_YDL + dst], p);
        else if (bid < 22) {
            const int32_t r = bid - 19;
            if (oob_all_stop) v5bf_axpy(out, c10_ags[size_t(r + 2) * N_YDL + dst], p);
            else { v5bf_axpy(out, c10_ags[size_t(r + 2) * N_YDL + dst], p * p_oob_stop); v5bf_axpy(out, c10_agr[size_t(r) * N_YDL + dst], p * p_oob_run); }
        } else v5bf_add_w_scalar(out, c10_agf[size_t(bid - 22) * N_YDL + dst], p);
    }
#endif
}

struct Batch16FScratch {
    std::vector<Vec5BF> v_stop_ot[2][4];
    std::vector<Vec5BF> v_stop_ro;
    std::vector<Vec5BF> v_run_ring;
    std::vector<Vec5BF> C_stop;
    std::vector<Vec5BF> C_run;
    std::vector<Vec5BF> C_pen_po, C_pen_pd, C_pen_acc;
    std::vector<Vec5BF> C10_ag_stop, C10_ag_run;
    std::vector<float> C10_ag_stop_f, C10_stop_f;
    std::vector<Vec5BF> E_dpi, E_punt_live;
    std::vector<float> E_int, E_fum[2], E_fg_blk;

    void ensure(int32_t n_t, int32_t max_dt) {
        const size_t st_sz = size_t(n_t) * N_ST;
        for (int r = 0; r < 2; ++r)
            for (int dt = 0; dt <= max_dt; ++dt)
                if (v_stop_ot[r][dt].size() < st_sz) v_stop_ot[r][dt].resize(st_sz);
        if (v_run_ring.size() < size_t(RING_LEN) * N_ST) v_run_ring.resize(size_t(RING_LEN) * N_ST);
        if (v_stop_ro.size() < size_t(61) * N_ST) v_stop_ro.resize(size_t(61) * N_ST);
        if (C_stop.size() < size_t(N_AG) * N_ST) C_stop.resize(size_t(N_AG) * N_ST);
        if (C_run.size() < size_t(N_AG_RUN) * N_ST) C_run.resize(size_t(N_AG_RUN) * N_ST);
        if (C_pen_po.size() < N_ST) C_pen_po.resize(N_ST);
        if (C_pen_pd.size() < N_ST) C_pen_pd.resize(N_ST);
        if (C_pen_acc.size() < N_ST) C_pen_acc.resize(N_ST);
        if (C10_ag_stop.size() < size_t(N_AG) * N_YDL) C10_ag_stop.resize(size_t(N_AG) * N_YDL);
        if (C10_ag_run.size() < size_t(N_AG_RUN) * N_YDL) C10_ag_run.resize(size_t(N_AG_RUN) * N_YDL);
        if (C10_ag_stop_f.size() < size_t(N_AG) * N_YDL) C10_ag_stop_f.resize(size_t(N_AG) * N_YDL);
        if (C10_stop_f.size() < size_t(N_CLK_GRP) * N_YDL) C10_stop_f.resize(size_t(N_CLK_GRP) * N_YDL);
        if (E_dpi.size() < N_YDL) E_dpi.resize(N_YDL);
        if (E_punt_live.size() < N_YDL) E_punt_live.resize(N_YDL);
        if (E_int.size() < N_YDL) E_int.resize(N_YDL);
        if (E_fum[0].size() < N_YDL) E_fum[0].resize(N_YDL);
        if (E_fum[1].size() < N_YDL) E_fum[1].resize(N_YDL);
        if (E_fg_blk.size() < N_YDL) E_fg_blk.resize(N_YDL);
    }
};

static void solve_single_drive_batch16f(
    const SolverInputs* inp,
    const FactoredModel& fm,
    const FrontierMeta& meta,
    const FrozenSdTerminals* ft,
    const FrontierConfig* cfg,
    const BdbParams* bdb,
    const double lams[BATCH_LF],
    int32_t n_active,
    int32_t eff_policy_mode,
    const LockedDefense0* lock_in,
    const FrontierQuery* queries,
    int32_t n_queries,
    double* out_v5_batch,
    int32_t* out_act_batch,
    int32_t* out_run_batch,
    int32_t* out_dto_batch,
    Batch16FScratch& sc
) {
    const int32_t dt_mode = meta.dt_mode;
    const int32_t ti_max = meta.ti_max;
    const int32_t n_t = meta.n_t;
    const int32_t max_ot = std::clamp(cfg->max_o_to, 0, 3);
    const int32_t max_dt = std::clamp(cfg->max_d_to, 0, 3);
    const bool is_nash = (cfg->regime == 1);
    const bool use_bdb = (cfg->regime == 2 && bdb != nullptr && bdb->use_bdb != 0);
    const int32_t bdb_ydl_max = use_bdb ? std::clamp(bdb->bdb_ydl_max, 1, 99) : 0;
    const bool use_slide = (cfg->enable_slide != 0);
    const float p_slide_stop = float(std::clamp(cfg->p_slide_stop_at_1, 0.0, 1.0));
    const bool use_concede = (is_nash && cfg->enable_concede_td != 0);
    const bool use_locked_d0 = (is_nash && lock_in != nullptr);
    const bool fg_viab = meta.fg_is_viable;
    const int32_t off_delay = std::max(0, cfg->off_to_delay);
    const int32_t def_delay = std::max(0, cfg->def_to_delay);
    const int32_t forced_tempo = (eff_policy_mode == 1) ? 1 : ((eff_policy_mode == 2) ? 0 : ((eff_policy_mode == 3) ? 2 : -1));
    const double v_end = meta.v_end;

    float eff_lams[BATCH_LF];
    for (int b = 0; b < BATCH_LF; ++b) eff_lams[b] = float((eff_policy_mode == 4) ? 0.50 : lams[b]);

    sc.ensure(n_t, max_dt);

    struct QItem { int32_t qi; int32_t r; double w; };
    std::vector<std::vector<QItem>> q_buckets(size_t((max_ot + 1) * (max_dt + 1)) * n_t);
    auto qb_idx = [&](int32_t ot, int32_t dt, int32_t ti) -> size_t {
        return (size_t(ot * (max_dt + 1) + dt) * n_t) + size_t(ti);
    };
    std::vector<Vec5BF> q_acc(n_queries);
    for (int32_t qi = 0; qi < n_queries; ++qi) {
        v5bf_zero(q_acc[qi]);
        int32_t ot = std::clamp(queries[qi].o_to, 0, max_ot);
        int32_t dt = std::clamp(queries[qi].d_to, 0, max_dt);
        auto tw = tsec_to_ti_weights(std::max(0, queries[qi].t_sec), dt_mode, ti_max);
        for (int32_t r = 0; r < tw.n; ++r) q_buckets[qb_idx(ot, dt, tw.ti[r])].push_back({qi, r, tw.w[r]});
    }
    std::vector<int32_t> q_act(size_t(n_active) * n_queries, -1);
    std::vector<int32_t> q_run(size_t(n_active) * n_queries, -1);
    std::vector<int32_t> q_dto(size_t(n_active) * n_queries, 0);
    std::vector<double> q_wmax(n_queries, -1.0);

    auto eval_ft_td = [&](int32_t t_rem, int32_t to_idx) -> Vec5 {
        auto tw = tsec_to_ti_weights(t_rem, dt_mode, ti_max);
        double wtd = 0.0;
        for (int32_t r = 0; r < tw.n; ++r) wtd += tw.w[r] * ft->w_post_td[size_t(tw.ti[r]) * N_TO + to_idx];
        return {{1.0, 0.0, wtd, double(t_rem), wtd}};
    };
    auto eval_ft_fg = [&](int32_t t_rem, int32_t to_idx) -> Vec5 {
        auto tw = tsec_to_ti_weights(t_rem, dt_mode, ti_max);
        double wfg = 0.0;
        for (int32_t r = 0; r < tw.n; ++r) wfg += tw.w[r] * ft->w_post_fg[size_t(tw.ti[r]) * N_TO + to_idx];
        if (fg_viab) return {{0.0, 1.0, wfg, double(t_rem), wfg}};
        return {{0.0, 1.0, 0.0, 0.0, wfg}};
    };
    auto eval_ft_saf = [&](int32_t t_rem, int32_t to_idx) -> double {
        auto tw = tsec_to_ti_weights(t_rem, dt_mode, ti_max);
        double ws = 0.0;
        for (int32_t r = 0; r < tw.n; ++r) ws += tw.w[r] * ft->w_post_saf[size_t(tw.ti[r]) * N_TO + to_idx];
        return ws;
    };
    auto eval_ft_p6 = [&](int32_t t_rem, int32_t to_idx) -> double {
        auto tw = tsec_to_ti_weights(t_rem, dt_mode, ti_max);
        double wp = 0.0;
        for (int32_t r = 0; r < tw.n; ++r) wp += tw.w[r] * ft->v_opp_td[size_t(tw.ti[r]) * N_TO + to_idx];
        return wp;
    };
    auto eval_ft_opp10 = [&](int32_t t_rem, int32_t to_idx, int32_t opp_ydl) -> double {
        auto m1 = fm.sm.map_1st10(std::clamp(opp_ydl, 1, 99));
        auto tw = tsec_to_ti_weights(t_rem, dt_mode, ti_max);
        double val = 0.0;
        for (int32_t r = 0; r < tw.n; ++r) {
            const double* row = ft->v_opp_1st10 + (size_t(tw.ti[r]) * N_TO + to_idx) * N_YDL;
            double v1 = 0.0;
            for (int32_t k = 0; k < m1.n; ++k) v1 += m1.w[k] * row[m1.iy[k]];
            val += tw.w[r] * v1;
        }
        return val;
    };

    const double b_comp = use_bdb ? bdb->base_comp : 0.0;
    const double b_oob = use_bdb ? bdb->base_oob_given_comp : 0.0;
    const double b_exp = use_bdb ? bdb->base_exp15 : 0.0;
    const double b_exp1 = use_bdb ? bdb->base_exp15_1h : 0.0;
    const double b_int2 = use_bdb ? bdb->base_int_2h : 0.0;
    const double b_int1 = use_bdb ? bdb->base_int_1h : 0.0;
    const double d_oob = use_bdb ? bdb->delta_oob_cut : 0.0;
    const double d_exp = use_bdb ? bdb->delta_explosive_cut : 0.0;
    const double d_sh = use_bdb ? bdb->delta_short_yield : 0.0;

    for (int32_t ot = 0; ot <= max_ot; ++ot) {
        const int32_t r_cur = ot & 1, r_prv = 1 - r_cur;
        for (int32_t dt = 0; dt <= max_dt; ++dt) {
            const int32_t to_idx = ot * 4 + dt;
            Vec5BF* vs_cur = sc.v_stop_ot[r_cur][dt].data();
            const Vec5BF* vs_om1 = (ot > 0) ? sc.v_stop_ot[r_prv][dt].data() : nullptr;
            const Vec5BF* vs_dm1 = (dt > 0) ? sc.v_stop_ot[r_cur][dt - 1].data() : nullptr;
            Vec5BF* vr_ring = sc.v_run_ring.data();
            auto get_vs = [&](int32_t ti) -> Vec5BF* { return vs_cur + size_t(ti) * N_ST; };
            auto get_vr = [&](int32_t ti) -> Vec5BF* { return vr_ring + size_t(ti & (RING_LEN - 1)) * N_ST; };

            for (int32_t ti = 0; ti <= ti_max; ++ti) {
                const int32_t t_sec = ti_to_tsec(ti, dt_mode);
                const auto& qb_here = q_buckets[qb_idx(ot, dt, ti)];
                if (ti == 0) {
                    Vec5BF* vs0 = get_vs(0); Vec5BF* vr0 = get_vr(0);
                    Vec5BF ve; v5bf_set_scalar_all(ve, Vec5::w_only(v_end));
                    for (int32_t st = 0; st < N_ST; ++st) { vs0[st] = ve; vr0[st] = ve; sc.v_stop_ro[st] = ve; }
                    for (const auto& qi : qb_here) {
                        v5bf_axpy(q_acc[qi.qi], ve, float(qi.w));
                        if (qi.w > q_wmax[qi.qi]) {
                            q_wmax[qi.qi] = qi.w;
                            for (int b = 0; b < n_active; ++b) {
                                q_act[size_t(b) * n_queries + qi.qi] = 0;
                                q_run[size_t(b) * n_queries + qi.qi] = 0;
                                q_dto[size_t(b) * n_queries + qi.qi] = 0;
                            }
                        }
                    }
                    continue;
                }

                const bool oob_all_stop = (t_sec <= 300);
                const float p_oob_stop = float(oob_all_stop ? 1.0 : inp->oob_stop_rates[1]);
                const float p_oob_run = 1.0f - p_oob_stop;
                const int32_t cb = get_clock_bucket(t_sec);
                const int32_t qr = get_qtr_regime(t_sec, meta.sd);
                const int32_t t_prev_max = ti_to_tsec(ti - 1, dt_mode);
                const int32_t ti_p1 = ti - 1, ti_p2 = (ti >= 2) ? (ti - 2) : -1;
                const int32_t dt_cur = t_sec - t_prev_max;
                const int32_t dt_prev = (ti_p2 >= 0) ? (t_prev_max - ti_to_tsec(ti_p2, dt_mode)) : 0;
                // Do NOT linearly extrapolate multi-channel Vec5BF across policy-switch boundaries (dt_mode != 1);
                // evaluate k < dt_cur at t_prev_max to preserve exact convexity & channel positivity [0, 1].
                const bool ext_dt = false;

                struct KMap { int32_t n; int32_t tir[2]; double w[2]; bool hit_2mw; bool use_ext; double ext_frac; };
                KMap kmap[ACT_CLK_LEN];
                for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
                    if (ext_dt && k < dt_cur) kmap[k] = {0, {0, 0}, {0, 0}, false, true, double(dt_cur - k) / double(dt_prev)};
                    else {
                        int32_t ta = std::max(0, std::min(t_prev_max, t_sec - k));
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        kmap[k] = {tw.n, {tw.ti[0], tw.ti[1]}, {tw.w[0], tw.w[1]}, (t_sec > 120 && ta <= 120), false, 0.0};
                    }
                }
                int32_t uniq_tir[2 * ACT_CLK_LEN]; bool uniq_2mw[2 * ACT_CLK_LEN];
                float w_ag_u[2 * ACT_CLK_LEN][N_AG] = {}, w_ext_ag[N_AG] = {};
                int32_t n_uniq = 0;
                auto find_u = [&](int32_t tir, bool h2) -> int32_t {
                    for (int32_t i = 0; i < n_uniq; ++i) if (uniq_tir[i] == tir && uniq_2mw[i] == h2) return i;
                    uniq_tir[n_uniq] = tir; uniq_2mw[n_uniq] = h2; return n_uniq++;
                };
                const bool exact_act_clk = (t_sec <= 20);
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    int32_t nz = exact_act_clk ? meta.ag_ex_nz[ag] : meta.ag_nz[ag];
                    const int32_t* ks = exact_act_clk ? meta.ag_ex_k[ag] : meta.ag_k[ag];
                    const double* ws_p = exact_act_clk ? meta.ag_ex_w[ag] : meta.ag_w[ag];
                    for (int32_t j = 0; j < nz; ++j) {
                        int32_t k = ks[j]; double wk = ws_p[j];
                        if (kmap[k].use_ext) { int32_t ui1 = find_u(ti_p1, false); w_ag_u[ui1][ag] += float(wk); w_ext_ag[ag] += float(wk * kmap[k].ext_frac); }
                        else for (int32_t r = 0; r < kmap[k].n; ++r) w_ag_u[find_u(kmap[k].tir[r], kmap[k].hit_2mw)][ag] += float(wk * kmap[k].w[r]);
                    }
                }
                bool ui_needs_run[2 * ACT_CLK_LEN] = {};
                for (int32_t ui = 0; ui < n_uniq; ++ui) ui_needs_run[ui] = (w_ag_u[ui][2] != 0.0f || w_ag_u[ui][3] != 0.0f || w_ag_u[ui][4] != 0.0f);

                const bool use_pen_clk = (t_sec > 300) && (inp->dead_clk_pen_pmf != nullptr);
                int32_t pen_tir_list[DEAD_CLK_LEN], n_pen_tir = 0;
                float pen_tir_w[3][DEAD_CLK_LEN] = {};
                if (use_pen_clk) {
                    for (int32_t pr = 0; pr < 3; ++pr) for (int32_t j = 0; j < meta.pen_nz[pr]; ++j) {
                        int32_t ta = std::max(120, std::min(t_prev_max, t_sec - meta.pen_k[pr][j]));
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            int32_t slot = -1; for (int32_t i = 0; i < n_pen_tir; ++i) if (pen_tir_list[i] == tw.ti[r]) { slot = i; break; }
                            if (slot < 0) { slot = n_pen_tir; pen_tir_list[n_pen_tir++] = tw.ti[r]; }
                            pen_tir_w[pr][slot] += float(meta.pen_w[pr][j] * tw.w[r]);
                        }
                    }
                }

                const bool use_runoff = (cfg->enable_10s_runoff != 0 && t_sec <= 60);
                const int32_t t_bl = (t_sec > 120 && t_sec - 38 <= 120) ? 120 : std::max(0, t_sec - 38);
                const TiInterp tiw_bl = tsec_to_ti_weights(t_bl, dt_mode, ti);
                const bool oto_2mw = (t_sec > 120 && t_sec - off_delay <= 120);
                const int32_t t_oto = oto_2mw ? 120 : std::max(0, t_sec - off_delay);
                const TiInterp tiw_oto = tsec_to_ti_weights(t_oto, dt_mode, ti);
                const bool dto_2mw = (t_sec > 120 && t_sec - def_delay <= 120);
                const int32_t t_dto = dto_2mw ? 120 : std::max(0, t_sec - def_delay);
                const TiInterp tiw_dto = tsec_to_ti_weights(t_dto, dt_mode, ti);

                int32_t dc_tir_list[DEAD_CLK_LEN], n_dc_tir = 0;
                float dc_tir_w[3][DEAD_CLK_LEN] = {};
                constexpr int32_t MAX_RO_K = 64;
                int32_t dc_k_list[MAX_RO_K], n_dc_k = 0, k_ta_arr[MAX_RO_K];
                float dc_wk_map[3][MAX_RO_K] = {};
                bool k_used[MAX_RO_K] = {};
                for (int32_t tm_m = 0; tm_m < 3; ++tm_m) {
                    const double* dpmf = inp->dead_clk_pmf + ((tm_m * 4 + qr) * 5 + cb) * DEAD_CLK_LEN;
                    double dsum = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) dsum += std::max(0.0, dpmf[k]);
                    double inv = (dsum > 0.0) ? (1.0 / dsum) : 1.0;
                    for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                        double wk = std::max(0.0, dpmf[k]) * inv; if (wk <= 1e-12) continue;
                        int32_t ta = (t_sec > 120 && t_sec - k <= 120) ? 120 : std::max(0, t_sec - k);
                        if (!use_runoff) {
                            auto add_ta = [&](int32_t tx, double wx) {
                                if (wx <= 0.0) return;
                                auto tw = tsec_to_ti_weights(tx, dt_mode, ti);
                                for (int32_t r = 0; r < tw.n; ++r) {
                                    int32_t slot = -1; for (int32_t i = 0; i < n_dc_tir; ++i) if (dc_tir_list[i] == tw.ti[r]) { slot = i; break; }
                                    if (slot < 0) { slot = n_dc_tir; dc_tir_list[n_dc_tir++] = tw.ti[r]; }
                                    dc_tir_w[tm_m][slot] += float(wx * tw.w[r]);
                                }
                            };
                            if (ta > 120) {
                                int32_t ta_lo = 120 + ((ta - 120) & ~7), ta_hi = std::min(t_prev_max, ta_lo + 8);
                                if (ta_hi > 360) ta_hi = 360;
                                double frac = (ta_hi > ta_lo) ? (double(ta - ta_lo) / double(ta_hi - ta_lo)) : 0.0;
                                if (t_sec > 120 && ta_lo < 120) ta_lo = 120;
                                add_ta(ta_lo, wk * (1.0 - frac)); add_ta(ta_hi, wk * frac);
                            } else add_ta(ta, wk);
                        } else {
                            int32_t ke = t_sec - ta; if (ke >= 0 && ke < MAX_RO_K) { dc_wk_map[tm_m][ke] += float(wk); k_used[ke] = true; }
                        }
                    }
                }
                if (use_runoff) for (int k = 0; k < MAX_RO_K; ++k) if (k_used[k]) { dc_k_list[n_dc_k++] = k; k_ta_arr[k] = std::max(0, t_sec - k); }

                int32_t sp_u_tir[DEAD_CLK_LEN], sp_u_flag[DEAD_CLK_LEN], n_sp_u = 0; float sp_u_w[DEAD_CLK_LEN] = {};
                for (int32_t j = 0; j < meta.sp_nz; ++j) {
                    int32_t k = meta.sp_k[j]; bool h2 = (t_sec > 120 && t_sec - k <= 120);
                    int32_t ta = h2 ? 120 : std::max(0, t_sec - k), flg = (h2 || ta == 0) ? 0 : 1;
                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti);
                    for (int32_t r = 0; r < tw.n; ++r) {
                        int32_t slot = -1; for (int32_t i = 0; i < n_sp_u; ++i) if (sp_u_tir[i] == tw.ti[r] && sp_u_flag[i] == flg) { slot = i; break; }
                        if (slot < 0) { slot = n_sp_u; sp_u_tir[n_sp_u] = tw.ti[r]; sp_u_flag[n_sp_u] = flg; ++n_sp_u; }
                        sp_u_w[slot] += float(meta.sp_w[j] * tw.w[r]);
                    }
                }

                Vec5BF* C_s = sc.C_stop.data(); Vec5BF* C_r = sc.C_run.data();
                Vec5BF* c10_ags = sc.C10_ag_stop.data(); Vec5BF* c10_agr = sc.C10_ag_run.data();
                float* c10_agf = sc.C10_ag_stop_f.data(); float* c10_fo = sc.C10_stop_f.data();
                std::memset(c10_agf, 0, size_t(N_AG) * N_YDL * sizeof(float));
                std::memset(c10_fo, 0, size_t(N_CLK_GRP) * N_YDL * sizeof(float));
                for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                    float* dst = c10_fo + g * N_YDL;
                    for (int32_t j = 0; j < meta.clk_nz[g]; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[g][j] <= 120) ? 120 : std::max(0, t_sec - meta.clk_k[g][j]);
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            const double* row = ft->v_opp_1st10 + (size_t(tw.ti[r]) * N_TO + to_idx) * N_YDL;
                            float w = float(meta.clk_w[g][j] * tw.w[r]);
                            for (int32_t iy = 0; iy < N_YDL; ++iy) dst[iy] += w * float(row[iy]);
                        }
                    }
                }
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    float* dst = c10_agf + ag * N_YDL;
                    int32_t nz = exact_act_clk ? meta.ag_ex_nz[ag] : meta.ag_nz[ag];
                    const int32_t* ks = exact_act_clk ? meta.ag_ex_k[ag] : meta.ag_k[ag];
                    const double* ws_p = exact_act_clk ? meta.ag_ex_w[ag] : meta.ag_w[ag];
                    for (int32_t j = 0; j < nz; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - ks[j] <= 120) ? 120 : std::max(0, t_sec - ks[j]);
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            const double* row = ft->v_opp_1st10 + (size_t(tw.ti[r]) * N_TO + to_idx) * N_YDL;
                            float w = float(ws_p[j] * tw.w[r]);
                            for (int32_t iy = 0; iy < N_YDL; ++iy) dst[iy] += w * float(row[iy]);
                        }
                    }
                }
                Vec5 ctd_v[N_CLK_GRP], cfg_v[N_CLK_GRP], ctd_ag[N_AG];
                float csf_v[N_CLK_GRP] = {}, cp6_v[N_CLK_GRP] = {}, csf_ag[N_AG] = {};
                for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                    v5_zero(ctd_v[g]); v5_zero(cfg_v[g]);
                    for (int32_t j = 0; j < meta.clk_nz[g]; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[g][j] <= 120) ? 120 : std::max(0, t_sec - meta.clk_k[g][j]);
                        double wk = meta.clk_w[g][j];
                        v5_axpy(ctd_v[g], eval_ft_td(ta, to_idx), wk);
                        v5_axpy(cfg_v[g], eval_ft_fg(ta, to_idx), wk);
                        csf_v[g] += float(wk * eval_ft_saf(ta, to_idx));
                        cp6_v[g] += float(wk * eval_ft_p6(ta, to_idx));
                    }
                }
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    v5_zero(ctd_ag[ag]);
                    int32_t nz = exact_act_clk ? meta.ag_ex_nz[ag] : meta.ag_nz[ag];
                    const int32_t* ks = exact_act_clk ? meta.ag_ex_k[ag] : meta.ag_k[ag];
                    const double* ws_p = exact_act_clk ? meta.ag_ex_w[ag] : meta.ag_w[ag];
                    for (int32_t j = 0; j < nz; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - ks[j] <= 120) ? 120 : std::max(0, t_sec - ks[j]);
                        double wk = ws_p[j];
                        v5_axpy(ctd_ag[ag], eval_ft_td(ta, to_idx), wk);
                        csf_ag[ag] += float(wk * eval_ft_saf(ta, to_idx));
                    }
                }
                auto int_tb_m1 = fm.sm.map_1st10(80);
                float e_int_tb = 0.0f;
                for (int k = 0; k < int_tb_m1.n; ++k) e_int_tb += float(int_tb_m1.w[k]) * c10_fo[(CG_PAS_BASE + 7) * N_YDL + int_tb_m1.iy[k]];

                const bool kn_2mw = (t_sec > 120 && t_sec - 2 <= 120);
                const int32_t ti_kn = kn_2mw ? 120 : ((t_sec <= 120) ? std::max(0, ti - 2) : ti_p1);
                const Vec5BF* kn_stp = get_vs(ti_kn);
                const Vec5BF* kn_run = kn_2mw ? kn_stp : get_vr(ti_kn);
                Vec5BF* vs_out = get_vs(ti);
                Vec5BF* vr_out = get_vr(ti);

                #pragma omp parallel
                {
                    #pragma omp for schedule(static)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        Vec5BF as[N_AG], ar[N_AG_RUN];
                        for (int ag = 0; ag < N_AG; ++ag) v5bf_zero(as[ag]);
                        for (int rg = 0; rg < N_AG_RUN; ++rg) v5bf_zero(ar[rg]);
                        for (int32_t ui = 0; ui < n_uniq; ++ui) {
                            const Vec5BF& ss = get_vs(uniq_tir[ui])[st];
                            const Vec5BF& sr = uniq_2mw[ui] ? ss : get_vr(uniq_tir[ui])[st];
                            if (w_ag_u[ui][0] != 0.0f) v5bf_axpy(as[0], ss, w_ag_u[ui][0]);
                            if (w_ag_u[ui][1] != 0.0f) v5bf_axpy(as[1], ss, w_ag_u[ui][1]);
                            if (ui_needs_run[ui]) {
                                if (w_ag_u[ui][2] != 0.0f) { v5bf_axpy(as[2], ss, w_ag_u[ui][2]); v5bf_axpy(ar[0], sr, w_ag_u[ui][2]); }
                                if (w_ag_u[ui][3] != 0.0f) { v5bf_axpy(as[3], ss, w_ag_u[ui][3]); v5bf_axpy(ar[1], sr, w_ag_u[ui][3]); }
                                if (w_ag_u[ui][4] != 0.0f) { v5bf_axpy(as[4], ss, w_ag_u[ui][4]); v5bf_axpy(ar[2], sr, w_ag_u[ui][4]); }
                            }
                        }
                        if (ext_dt) {
                            const Vec5BF& p1s = get_vs(ti_p1)[st]; const Vec5BF& p2s = get_vs(ti_p2)[st];
                            const Vec5BF& p1r = get_vr(ti_p1)[st]; const Vec5BF& p2r = get_vr(ti_p2)[st];
                            for (int32_t ag = 0; ag < N_AG; ++ag) {
                                const float we = w_ext_ag[ag]; if (we == 0.0f) continue;
                                v5bf_axpy_sub(as[ag], p1s, p2s, we);
                                int32_t rg = ag_to_run_idx(ag); if (rg >= 0) v5bf_axpy_sub(ar[rg], p1r, p2r, we);
                            }
                        }
                        for (int ag = 0; ag < N_AG; ++ag) C_s[ag * N_ST + st] = as[ag];
                        for (int rg = 0; rg < N_AG_RUN; ++rg) C_r[rg * N_ST + st] = ar[rg];
                        if (use_pen_clk) {
                            Vec5BF ppo, ppd, pac; v5bf_zero(ppo); v5bf_zero(ppd); v5bf_zero(pac);
                            for (int32_t pi = 0; pi < n_pen_tir; ++pi) {
                                const Vec5BF& sp = get_vs(pen_tir_list[pi])[st];
                                if (pen_tir_w[0][pi] > 0.0f) v5bf_axpy(ppo, sp, pen_tir_w[0][pi]);
                                if (pen_tir_w[1][pi] > 0.0f) v5bf_axpy(ppd, sp, pen_tir_w[1][pi]);
                                if (pen_tir_w[2][pi] > 0.0f) v5bf_axpy(pac, sp, pen_tir_w[2][pi]);
                            }
                            sc.C_pen_po[st] = ppo; sc.C_pen_pd[st] = ppd; sc.C_pen_acc[st] = pac;
                        }
                    }

                    #pragma omp for schedule(static)
                    for (int32_t iy = 0; iy < N_YDL; ++iy) {
                        const int32_t st10 = fm.sm.st_1st10[iy];
                        for (int32_t ag = 0; ag < N_AG; ++ag) {
                            c10_ags[ag * N_YDL + iy] = C_s[ag * N_ST + st10];
                            int32_t rg = ag_to_run_idx(ag); if (rg >= 0) c10_agr[rg * N_YDL + iy] = C_r[rg * N_ST + st10];
                        }
                        Vec5BF dpi_acc; v5bf_zero(dpi_acc);
                        for (int32_t i = fm.dpi_iy_csr.offset[iy]; i < fm.dpi_iy_csr.offset[iy + 1]; ++i) {
                            const auto& e = fm.dpi_iy_csr.data[i]; if (e.kind != 1) continue;
                            const int32_t s10 = fm.sm.st_1st10[e.dst]; const int32_t cg = CG_PAS_BASE + 1;
                            for (int32_t j = 0; j < meta.clk_nz[cg]; ++j) {
                                int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[cg][j] <= 120) ? 120 : std::max(0, std::min(t_prev_max, t_sec - meta.clk_k[cg][j]));
                                auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                for (int32_t r = 0; r < tw.n; ++r) v5bf_axpy(dpi_acc, get_vs(tw.ti[r])[s10], float(e.prob * meta.clk_w[cg][j] * tw.w[r]));
                            }
                        }
                        sc.E_dpi[iy] = dpi_acc;
                        auto ew_f = [&](const CompactCSR& csr, int32_t cg, float p6w) -> float {
                            float acc = 0.0f;
                            for (int32_t i = csr.offset[iy]; i < csr.offset[iy + 1]; ++i) {
                                const auto& e = csr.data[i];
                                if (e.kind == 3) acc += float(e.prob) * c10_fo[cg * N_YDL + e.dst];
                                else if (e.kind == 10) acc += float(e.prob) * p6w;
                            }
                            return acc;
                        };
                        sc.E_int[iy] = ew_f(fm.int_iy_csr, CG_PAS_BASE + 8, 0.0f);
                        sc.E_fum[0][iy] = ew_f(fm.fum_iy_csr[0], CG_RUN_BASE + 3, cp6_v[CG_RUN_BASE + 3]);
                        sc.E_fum[1][iy] = ew_f(fm.fum_iy_csr[1], CG_PAS_BASE + 9, cp6_v[CG_PAS_BASE + 9]);
                        sc.E_fg_blk[iy] = ew_f(fm.fg_blk_iy_csr, CG_FG, cp6_v[CG_FG]);
                        Vec5BF pt_acc; v5bf_zero(pt_acc);
                        for (int32_t i = fm.punt_iy_csr.offset[iy]; i < fm.punt_iy_csr.offset[iy + 1]; ++i) {
                            const auto& e = fm.punt_iy_csr.data[i]; const int32_t cg = CG_PUNT;
                            if (e.kind == 3) v5bf_add_w_scalar(pt_acc, c10_fo[cg * N_YDL + e.dst], float(e.prob));
                            else if (e.kind == 9) v5bf_add_w_scalar(pt_acc, csf_v[cg], float(e.prob));
                            else if (e.kind == 10) v5bf_add_w_scalar(pt_acc, cp6_v[cg], float(e.prob));
                            else if (e.kind == 1) {
                                const int32_t s10 = fm.sm.st_1st10[e.dst];
                                for (int32_t j = 0; j < meta.clk_nz[cg]; ++j) {
                                    int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[cg][j] <= 120) ? 120 : std::max(0, std::min(t_prev_max, t_sec - meta.clk_k[cg][j]));
                                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                    for (int32_t r = 0; r < tw.n; ++r) v5bf_axpy(pt_acc, get_vs(tw.ti[r])[s10], float(e.prob * meta.clk_w[cg][j] * tw.w[r]));
                                }
                            }
                        }
                        sc.E_punt_live[iy] = pt_acc;
                    }

                    #pragma omp for schedule(static)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        const int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                        const bool en_sl = use_slide && ydl >= 2 && ydl <= 15;
                        const bool en_d1 = use_slide && ydl == 1;
                        const bool has_stop1 = en_sl || en_d1;
                        const int32_t stop1_act = en_d1 ? 6 : 5;
                        const bool en_fg = (ydl <= 60);
                        const bool en_kn = (ydl <= 95);

                        auto eval_m_bf = [&](const MergedActionCSR& csr, Vec5BF& out) {
                            eval_merged_v5bf(csr.data_f.data(), csr.offset[st], csr.offset[st + 1],
                                             oob_all_stop, p_oob_stop, p_oob_run,
                                             C_s, C_r, c10_ags, c10_agr, c10_agf, out);
                            const auto& s = csr.scalars[st];
                            if (s.w_rtd != 0.0) v5bf_axpy_scalar_v5(out, ctd_v[(ydl <= 9) ? (CG_RUN_BASE + 2) : CG_RUN_TD_L], float(s.w_rtd));
                            if (s.w_ptd != 0.0) v5bf_axpy_scalar_v5(out, ctd_v[(ydl <= 9) ? (CG_PAS_BASE + 2) : CG_PAS_TD_L], float(s.w_ptd));
                            for (int32_t g = 0; g < N_AG; ++g) {
                                if (s.w_td_ag[g] != 0.0) v5bf_axpy_scalar_v5(out, ctd_ag[g], float(s.w_td_ag[g]));
                                if (s.w_saf_ag[g] != 0.0) v5bf_add_w_scalar(out, csf_ag[g], float(s.w_saf_ag[g]));
                            }
                            if (s.w_pp6 != 0.0) v5bf_add_w_scalar(out, cp6_v[CG_PAS_BASE + 6], float(s.w_pp6));
                            if (s.w_int_tb != 0.0) v5bf_add_w_scalar(out, e_int_tb, float(s.w_int_tb));
                            if (s.w_int_fld != 0.0) v5bf_add_w_scalar(out, sc.E_int[iy], float(s.w_int_fld));
                            if (s.w_rfum != 0.0) v5bf_add_w_scalar(out, sc.E_fum[0][iy], float(s.w_rfum));
                            if (s.w_pfum != 0.0) v5bf_add_w_scalar(out, sc.E_fum[1][iy], float(s.w_pfum));
                            if (s.w_dpi != 0.0) v5bf_axpy(out, sc.E_dpi[iy], float(s.w_dpi));
                        };

                        Vec5BF e_po, e_pd; v5bf_zero(e_po); v5bf_zero(e_pd);
                        for (int k = 0; k < meta.pen_o_n[st]; ++k) v5bf_axpy(e_po, C_s[AG_ZERO * N_ST + meta.pen_o_st[st][k]], float(meta.pen_o_w[st][k]));
                        if (meta.pen_d_10[st]) for (int k = 0; k < meta.pen_d_n[st]; ++k) v5bf_axpy(e_pd, c10_ags[AG_ZERO * N_YDL + meta.pen_d_st[st][k]], float(meta.pen_d_w[st][k]));
                        else for (int k = 0; k < meta.pen_d_n[st]; ++k) v5bf_axpy(e_pd, C_s[AG_ZERO * N_ST + meta.pen_d_st[st][k]], float(meta.pen_d_w[st][k]));

                        Vec5BF q_fg, q_pt, q_kn;
                        v5bf_zero(q_pt);
                        if (en_fg) {
                            v5bf_zero(q_fg);
                            const float p_po = float(inp->fg_pen_rates[0]), p_pd = float(inp->fg_pen_rates[1]), p_lv = std::max(0.0f, 1.0f - p_po - p_pd);
                            const double mk = fm.fg_make_adj[0][iy], ms = 1.0 - mk, bk = std::clamp(inp->fg_blk_rate[iy], 0.0, 1.0) * ms, nb = ms - bk;
                            float e_nb = 0.0f; for (int k = 0; k < meta.fg_miss_n[iy]; ++k) e_nb += float(meta.fg_miss_w[iy][k]) * c10_fo[CG_FG * N_YDL + meta.fg_miss_iy[iy][k]];
                            v5bf_axpy(q_fg, e_po, p_po); v5bf_axpy(q_fg, e_pd, p_pd);
                            v5bf_axpy_scalar_v5(q_fg, cfg_v[CG_FG], p_lv * float(mk));
                            v5bf_add_w_scalar(q_fg, e_nb, p_lv * float(nb));
                            v5bf_add_w_scalar(q_fg, sc.E_fg_blk[iy], p_lv * float(bk));
                        }
                        {
                            const float po_d = float(std::clamp(inp->punt_p_pen_off[iy], 0.0, 0.25)), pd_d = float(std::clamp(inp->punt_p_pen_def[iy], 0.0, 0.25));
                            v5bf_axpy(q_pt, e_po, po_d); v5bf_axpy(q_pt, e_pd, pd_d); v5bf_axpy(q_pt, sc.E_punt_live[iy], std::max(0.0f, 1.0f - po_d - pd_d));
                        }
                        if (en_kn) {
                            v5bf_zero(q_kn);
                            for (int32_t i = fm.kneel_csr.offset[st]; i < fm.kneel_csr.offset[st + 1]; ++i) {
                                const auto& e = fm.kneel_csr.data[i];
                                if (e.kind == 4) v5bf_axpy(q_kn, kn_run[e.dst], float(e.prob));
                                else if (e.kind == 5) v5bf_axpy(q_kn, kn_run[fm.sm.st_1st10[e.dst]], float(e.prob));
                                else if (e.kind == 3) v5bf_add_w_scalar(q_kn, kn_2mw ? c10_agf[AG_SHORT * N_YDL + e.dst] : c10_fo[CG_KNEEL * N_YDL + e.dst], float(e.prob));
                                else if (e.kind == 0) v5bf_axpy(q_kn, kn_stp[e.dst], float(e.prob));
                            }
                        }

                        Vec5BF rtd_b;
                        Vec5BF sl_sp_b;
                        if (has_stop1 || (is_nash && use_concede)) {
                            v5bf_set_scalar_all(rtd_b, ctd_v[(ydl <= 9) ? (CG_RUN_BASE + 2) : CG_RUN_TD_L]);
                        }
                        if (en_d1) {
                            if (meta.sl_flp[st]) v5bf_set_scalar_all(sl_sp_b, Vec5::w_only(c10_agf[AG_SHORT * N_YDL + meta.sl_dst_iy[st]]));
                            else sl_sp_b = C_r[ag_to_run_idx(AG_SHORT) * N_ST + meta.sl_dst_st[st]];
                        } else if (en_sl) {
                            if (meta.sl_flp[st]) v5bf_set_scalar_all(sl_sp_b, Vec5::w_only(c10_agf[AG_SHORT * N_YDL + meta.sl_dst_iy[st]]));
                            else sl_sp_b = C_r[ag_to_run_idx(AG_SHORT) * N_ST + meta.sl_dst_st[st]];
                        }

                        // Exact post-penalty-state clock-restart delta matching MergedActionCSR (AG_ZERO / AG_EXT / AG_SHORT)
                        auto pen_delta_bf = [&](const CompactCSR& csr, int32_t ag_orig, const Vec5BF* C_pen, float wt, Vec5BF& out) {
                            if (wt <= 0.0f) return;
                            for (int32_t i = csr.offset[st]; i < csr.offset[st + 1]; ++i) {
                                const auto& e = csr.data[i];
                                int32_t dst_st = -1;
                                if (e.kind == 0) dst_st = e.dst;
                                else if (e.kind == 1) dst_st = fm.sm.st_1st10[e.dst];
                                else continue;
                                v5bf_axpy_sub(out, C_pen[dst_st], C_s[ag_orig * N_ST + dst_st], wt * float(e.prob));
                            }
                        };

                        // Precompute exact 10s-runoff delta for scrimmage actions ONLY (run, pass, slide, dive1) at t_sec <= 60
                        // Uses exact ta_zero = t_prev_max matching AG_ZERO (kmap[0]) so p_ro * V_stop(ta_zero, fst) cancels identically!
                        Vec5BF dp_ro;
                        bool has_dp_ro = false;
                        Vec5BF* vro_out = (t_sec <= 60) ? (sc.v_stop_ro.data() + size_t(ti) * N_ST) : nullptr;
                        if (use_runoff && t_prev_max > 0) {
                            const float p_ro = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 1]);
                            const int32_t ta_ro = std::max(0, t_sec - 10);
                            if (p_ro > 0.0f && ta_ro != t_prev_max) {
                                v5bf_zero(dp_ro);
                                Vec5BF vat, var, vsp; v5bf_zero(vat); v5bf_zero(var); v5bf_zero(vsp);
                                for (int m = 0; m < meta.st_fs_n[st]; ++m) {
                                    int32_t fst = meta.st_fs_st[st][m]; float fw = float(meta.st_fs_w[st][m]);
                                    v5bf_axpy(vat, get_vs(t_prev_max)[fst], fw);
                                    v5bf_axpy(var, get_vs(ta_ro)[fst], fw);
                                    if (ot > 0) v5bf_axpy(vsp, vs_om1[size_t(t_prev_max) * N_ST + fst], fw);
                                }
                                for (int b = 0; b < n_active; ++b) {
                                    const float lam_b = eff_lams[b];
                                    float j_ro = var.d[4][b] + lam_b * (var.d[0][b] + (fg_viab ? var.d[1][b] : 0.0f));
                                    float j_sp = (ot > 0) ? (vsp.d[4][b] + lam_b * (vsp.d[0][b] + (fg_viab ? vsp.d[1][b] : 0.0f))) : -1e18f;
                                    const Vec5BF& va_r = (ot > 0 && j_sp > j_ro) ? vsp : var;
                                    const Vec5BF& vp_r = (vat.d[4][b] < va_r.d[4][b]) ? vat : va_r;
                                    for (int ch = 0; ch < 5; ++ch) dp_ro.d[ch][b] = p_ro * (vp_r.d[ch][b] - vat.d[ch][b]);
                                }
                                for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) dp_ro.d[ch][b] = dp_ro.d[ch][0];
                                has_dp_ro = true;
                            }
                        }

                        if (!is_nash) {
                            Vec5BF q_run, q_pas, q_sl;
                            eval_m_bf(fm.m0_run_csr[0][qr], q_run);
                            eval_m_bf(fm.m0_pas_csr[0][qr], q_pas);
                            if (use_pen_clk) {
                                const float pc = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 0]);
                                const float po = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 1]);
                                const float pd = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 2]);
                                const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_RUN_BR;
                                const double* pb = fm.p_pas_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_PAS_BR;
                                const double p_dpi = inp->pen_dpi_pass_grid[iy];
                                Vec5BF dp_pre, dp_r, dp_p; v5bf_zero(dp_pre); v5bf_zero(dp_r); v5bf_zero(dp_p);
                                pen_delta_bf(fm.pen_off_csr[0], AG_ZERO, sc.C_pen_po.data(), po, dp_pre);
                                pen_delta_bf(fm.pen_def_csr[0], AG_ZERO, sc.C_pen_pd.data(), pd, dp_pre);
                                pen_delta_bf(fm.pen_off_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc * float(rb[0]), dp_r);
                                pen_delta_bf(fm.pen_def_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc * float(rb[1]), dp_r);
                                pen_delta_bf(fm.pen_off_csr[2], AG_EXT,  sc.C_pen_acc.data(), pc * float(pb[0]), dp_p);
                                pen_delta_bf(fm.pen_def_csr[2], AG_SHORT, sc.C_pen_acc.data(), pc * float(pb[1] * (1.0 - p_dpi)), dp_p);
                                v5bf_axpy(q_run, dp_pre, 1.0f); v5bf_axpy(q_run, dp_r, 1.0f);
                                v5bf_axpy(q_pas, dp_pre, 1.0f); v5bf_axpy(q_pas, dp_p, 1.0f);
                            }
                            if (has_stop1) {
                                if (fm.has_sl_decel) {
                                    const auto& sl_csr = fm.m0_sl_csr[0][qr];
                                    eval_m_bf(sl_csr, q_sl);
                                    if (use_pen_clk) {
                                        const float pc = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 0]);
                                        const float po = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 1]);
                                        const float pd = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 2]);
                                        const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_RUN_BR;
                                        Vec5BF dp_pre, dp_r; v5bf_zero(dp_pre); v5bf_zero(dp_r);
                                        pen_delta_bf(fm.pen_off_csr[0], AG_ZERO, sc.C_pen_po.data(), po, dp_pre);
                                        pen_delta_bf(fm.pen_def_csr[0], AG_ZERO, sc.C_pen_pd.data(), pd, dp_pre);
                                        pen_delta_bf(fm.pen_off_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc * float(rb[0]), dp_r);
                                        pen_delta_bf(fm.pen_def_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc * float(rb[1]), dp_r);
                                        v5bf_axpy(q_sl, dp_pre, 1.0f); v5bf_axpy(q_sl, dp_r, 1.0f);
                                    }
                                    v5bf_axpy_sub(q_sl, sl_sp_b, rtd_b, p_slide_stop * float(sl_csr.scalars[st].w_rtd));
                                } else {
                                    q_sl = q_run;
                                    v5bf_axpy_sub(q_sl, sl_sp_b, rtd_b, p_slide_stop * float(fm.m0_run_csr[0][qr].scalars[st].w_rtd));
                                }
                            }

                            Vec5BF bdb_cand[4];
                            bool bdb_run_wins[BATCH_LF] = {};
                            const bool do_bdb = (use_bdb && ydl >= 25 && ydl <= bdb_ydl_max);
                            Vec5BF bdb_dm[4][3];
                            if (do_bdb) {
                                auto eval_bdb_bf = [&](int32_t gain, int32_t k_clk, bool want_stop) -> Vec5BF {
                                    const bool h2 = (t_sec > 120 && t_sec - k_clk <= 120);
                                    const int32_t ta = h2 ? 120 : std::max(0, t_sec - k_clk);
                                    const int32_t yn = ydl - gain;
                                    Vec5BF acc; v5bf_zero(acc);
                                    if (yn <= 0) { v5bf_set_scalar_all(acc, eval_ft_td(ta, to_idx)); return acc; }
                                    if (yn >= 100) { v5bf_set_scalar_all(acc, Vec5::w_only(eval_ft_saf(ta, to_idx))); return acc; }
                                    if (gain >= tg) {
                                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                        auto mr = fm.sm.map(yn, 1, std::min(yn, 10));
                                        const bool stp = (want_stop || h2 || ta == 0);
                                        for (int32_t r = 0; r < tw.n; ++r) {
                                            const Vec5BF* src = stp ? get_vs(tw.ti[r]) : get_vr(tw.ti[r]);
                                            for (int k = 0; k < mr.n; ++k) v5bf_axpy(acc, src[mr.st[k]], float(tw.w[r] * mr.w[k]));
                                        }
                                        return acc;
                                    }
                                    if (dn >= 4) { v5bf_set_scalar_all(acc, Vec5::w_only(eval_ft_opp10(ta, to_idx, 100 - yn))); return acc; }
                                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                    auto mr = fm.sm.map(yn, dn + 1, std::min(yn, tg - gain));
                                    const bool stp = (want_stop || h2 || ta == 0);
                                    for (int32_t r = 0; r < tw.n; ++r) {
                                        const Vec5BF* src = stp ? get_vs(tw.ti[r]) : get_vr(tw.ti[r]);
                                        for (int k = 0; k < mr.n; ++k) v5bf_axpy(acc, src[mr.st[k]], float(tw.w[r] * mr.w[k]));
                                    }
                                    return acc;
                                };
                                for (int32_t oi = 0; oi < 3; ++oi) {
                                    for (int32_t di = 0; di < 3; ++di) {
                                        v5bf_zero(bdb_dm[oi][di]);
                                        if (oi == 0) {
                                            double pc = std::clamp(b_comp + (di == 1 ? 0.06 : (di == 0 ? -0.08 : -0.04)), 0.05, 0.88);
                                            double po = std::clamp(b_oob - (di == 0 ? d_oob : 0.0), 0.02, 0.95);
                                            int32_t gain = (di == 1) ? 7 : ((di == 0) ? 5 : 8);
                                            Vec5BF g5 = eval_bdb_bf(gain, 5, true), g6 = eval_bdb_bf(gain, 6, false), vi = eval_bdb_bf(0, 5, true);
                                            v5bf_axpy(bdb_dm[oi][di], g5, float(pc * po)); v5bf_axpy(bdb_dm[oi][di], g6, float(pc * (1.0 - po))); v5bf_axpy(bdb_dm[oi][di], vi, float(1.0 - pc));
                                        } else if (oi == 1) {
                                            double pc = std::clamp(b_comp + (di == 0 ? d_sh : (di == 1 ? 0.05 : -0.07)), 0.05, 0.82);
                                            int32_t gain = 12 + ((di == 0) ? 3 : ((di == 1) ? -2 : 2));
                                            Vec5BF gc = eval_bdb_bf(gain, 6, false), vi = eval_bdb_bf(0, 5, true);
                                            v5bf_axpy(bdb_dm[oi][di], gc, float(pc)); v5bf_axpy(bdb_dm[oi][di], vi, float(1.0 - pc));
                                        } else {
                                            double pe = std::clamp(b_exp + (di == 2 ? (b_exp1 - b_exp) : (di == 0 ? 0.04 : -d_exp)), 0.05, 0.55);
                                            double ptd = 0.25 * pe, pint = (di == 2) ? b_int1 : b_int2, pinc = std::max(0.0, 1.0 - pe - pint);
                                            double ptot = pe + pint + pinc; if (ptot > 1.0) { double inv = 1.0 / ptot; ptd *= inv; pe *= inv; pint *= inv; pinc *= inv; }
                                            int32_t ta7 = (t_sec > 120 && t_sec - 7 <= 120) ? 120 : std::max(0, t_sec - 7);
                                            v5bf_axpy_scalar_v5(bdb_dm[oi][di], eval_ft_td(ta7, to_idx), float(ptd));
                                            v5bf_axpy(bdb_dm[oi][di], eval_bdb_bf(26, 7, false), float(pe - ptd));
                                            v5bf_add_w_scalar(bdb_dm[oi][di], float(eval_ft_opp10(ta7, to_idx, 100 - std::max(1, ydl - 26))), float(pint));
                                            v5bf_axpy(bdb_dm[oi][di], eval_bdb_bf(0, 6, true), float(pinc));
                                        }
                                    }
                                }
                                for (int32_t di = 0; di < 3; ++di) bdb_dm[3][di] = q_run;
                                for (int b = 0; b < n_active; ++b) {
                                    double M_bdb[12];
                                    for (int oi = 0; oi < 4; ++oi)
                                        for (int di = 0; di < 3; ++di)
                                            M_bdb[oi * 3 + di] = double(bdb_dm[oi][di].d[4][b]);
                                    double veq_bdb = 0.0, peq_bdb[4] = {}, qeq_bdb[3] = {}, gap_bdb = 0.0;
                                    solve_kl_zero_sum(M_bdb, 4, 3, nullptr, 0.0, 0, nullptr, veq_bdb, peq_bdb, qeq_bdb, gap_bdb);
                                    for (int oi = 0; oi < 4; ++oi) {
                                        for (int ch = 0; ch < 5; ++ch) {
                                            bdb_cand[oi].d[ch][b] = float(
                                                qeq_bdb[0] * double(bdb_dm[oi][0].d[ch][b]) +
                                                qeq_bdb[1] * double(bdb_dm[oi][1].d[ch][b]) +
                                                qeq_bdb[2] * double(bdb_dm[oi][2].d[ch][b])
                                            );
                                        }
                                    }
                                    if (std::abs(eff_lams[b]) < 1e-12f) {
                                        float nm[5] = {};
                                        for (int oi = 0; oi < 4; ++oi)
                                            for (int ch = 0; ch < 5; ++ch)
                                                nm[ch] += float(peq_bdb[oi]) * bdb_cand[oi].d[ch][b];
                                        for (int oi = 0; oi < 4; ++oi)
                                            for (int ch = 0; ch < 5; ++ch)
                                                bdb_cand[oi].d[ch][b] = nm[ch];
                                        bdb_run_wins[b] = (peq_bdb[3] >= std::max({peq_bdb[0], peq_bdb[1], peq_bdb[2]}));
                                    }
                                }
                            }

                            Vec5BF& dst = vs_out[st];
                            int32_t best_a_lane[BATCH_LF];
                            for (int b = 0; b < n_active; ++b) {
                                const float lam_b = eff_lams[b];
                                auto j_of = [&](const Vec5BF& v) -> float { return v.d[4][b] + lam_b * (v.d[0][b] + (fg_viab ? v.d[1][b] : 0.0f)); };
                                const Vec5BF* best_p = &q_run; float bj = -1e30f; int32_t ba = 0;
                                if (do_bdb) {
                                    if (std::abs(lam_b) < 1e-12f) {
                                        best_p = &bdb_cand[0];
                                        bj = j_of(bdb_cand[0]);
                                        ba = bdb_run_wins[b] ? 0 : 1;
                                    } else {
                                        for (int oi = 0; oi < 4; ++oi) {
                                            float j = j_of(bdb_cand[oi]);
                                            if (j > bj) { bj = j; best_p = &bdb_cand[oi]; ba = (oi == 3) ? 0 : 1; }
                                        }
                                    }
                                } else {
                                    best_p = &q_run; bj = j_of(q_run); ba = 0;
                                    float j = j_of(q_pas); if (j > bj) { bj = j; best_p = &q_pas; ba = 1; }
                                }
                                if (en_fg) { float j = j_of(q_fg); if (j > bj) { bj = j; best_p = &q_fg; ba = 2; } }
                                { float j = j_of(q_pt); if (j > bj) { bj = j; best_p = &q_pt; ba = 3; } }
                                if (en_kn) { float j = j_of(q_kn); if (j > bj) { bj = j; best_p = &q_kn; ba = 4; } }
                                if (has_stop1) { float j = j_of(q_sl); if (j > bj) { bj = j; best_p = &q_sl; ba = stop1_act; } }
                                for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = best_p->d[ch][b];
                                best_a_lane[b] = ba;
                            }
                            for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = dst.d[ch][0];
                            if (vro_out) {
                                Vec5BF& rdst = vro_out[st];
                                if (!has_dp_ro) {
                                    rdst = dst;
                                } else {
                                    Vec5BF qr_ro = q_run, qp_ro = q_pas, qs_ro = q_sl;
                                    v5bf_axpy(qr_ro, dp_ro, 1.0f);
                                    v5bf_axpy(qp_ro, dp_ro, 1.0f);
                                    if (has_stop1) v5bf_axpy(qs_ro, dp_ro, 1.0f);
                                    Vec5BF bdb_ro[4];
                                    if (do_bdb) {
                                        for (int oi = 0; oi < 4; ++oi) bdb_ro[oi] = bdb_cand[oi];
                                        for (int b = 0; b < n_active; ++b) {
                                            if (std::abs(eff_lams[b]) < 1e-12f) {
                                                if (bdb_run_wins[b]) for (int ch = 0; ch < 5; ++ch) bdb_ro[0].d[ch][b] += dp_ro.d[ch][b];
                                            } else {
                                                for (int ch = 0; ch < 5; ++ch) bdb_ro[3].d[ch][b] += dp_ro.d[ch][b];
                                            }
                                        }
                                    }
                                    for (int b = 0; b < n_active; ++b) {
                                        const float lam_b = eff_lams[b];
                                        auto j_of = [&](const Vec5BF& v) -> float { return v.d[4][b] + lam_b * (v.d[0][b] + (fg_viab ? v.d[1][b] : 0.0f)); };
                                        const Vec5BF* bp = &qr_ro; float bj = -1e30f;
                                        if (do_bdb) {
                                            if (std::abs(lam_b) < 1e-12f) { bp = &bdb_ro[0]; bj = j_of(bdb_ro[0]); }
                                            else { for (int oi = 0; oi < 4; ++oi) { float j = j_of(bdb_ro[oi]); if (j > bj) { bj = j; bp = &bdb_ro[oi]; } } }
                                        } else {
                                            bp = &qr_ro; bj = j_of(qr_ro);
                                            { float j = j_of(qp_ro); if (j > bj) { bj = j; bp = &qp_ro; } }
                                        }
                                        if (en_fg) { float j = j_of(q_fg); if (j > bj) { bj = j; bp = &q_fg; } }
                                        { float j = j_of(q_pt); if (j > bj) { bj = j; bp = &q_pt; } }
                                        if (en_kn) { float j = j_of(q_kn); if (j > bj) { bj = j; bp = &q_kn; } }
                                        if (has_stop1) { float j = j_of(qs_ro); if (j > bj) { bj = j; bp = &qs_ro; } }
                                        for (int ch = 0; ch < 5; ++ch) rdst.d[ch][b] = bp->d[ch][b];
                                    }
                                    for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) rdst.d[ch][b] = rdst.d[ch][0];
                                }
                            }
                            if (!qb_here.empty()) {
                                for (const auto& qi : qb_here) if (queries[qi.qi].st == st) {
                                    #pragma omp critical
                                    {
                                        v5bf_axpy(q_acc[qi.qi], dst, float(qi.w));
                                        if (qi.w > q_wmax[qi.qi]) {
                                            q_wmax[qi.qi] = qi.w;
                                            for (int b = 0; b < n_active; ++b) q_act[size_t(b) * n_queries + qi.qi] = best_a_lane[b];
                                        }
                                    }
                                }
                            }
                        } else {
                            // Regime 1: Nash box/concede (locked d*(0) OR Stackelberg d_BR minimizing TRUE W_total!)
                            Vec5BF qr_b[3], qp_b[3], qsl_b[3];
                            const float pc_pre = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 0]);
                            const float po_pre = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 1]);
                            const float pd_pre = float(inp->p_pre_grid[(qr * N_ST + st) * 3 + 2]);
                            const double p_dpi = inp->pen_dpi_pass_grid[iy];
                            Vec5BF dp_pre; v5bf_zero(dp_pre);
                            if (use_pen_clk) {
                                pen_delta_bf(fm.pen_off_csr[0], AG_ZERO, sc.C_pen_po.data(), po_pre, dp_pre);
                                pen_delta_bf(fm.pen_def_csr[0], AG_ZERO, sc.C_pen_pd.data(), pd_pre, dp_pre);
                            }
                            for (int32_t bt = 0; bt < 3; ++bt) {
                                eval_m_bf(fm.m1_run_csr[0][qr][bt], qr_b[bt]);
                                eval_m_bf(fm.m1_pas_csr[0][qr][bt], qp_b[bt]);
                                Vec5BF dp_r, dp_p; v5bf_zero(dp_r); v5bf_zero(dp_p);
                                if (use_pen_clk) {
                                    const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + bt) * N_ST + st) * N_RUN_BR;
                                    const double* pb = fm.p_pas_adj[0].data() + ((qr * N_BT + bt) * N_ST + st) * N_PAS_BR;
                                    pen_delta_bf(fm.pen_off_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc_pre * float(rb[0]), dp_r);
                                    pen_delta_bf(fm.pen_def_csr[1], AG_EXT,  sc.C_pen_acc.data(), pc_pre * float(rb[1]), dp_r);
                                    pen_delta_bf(fm.pen_off_csr[2], AG_EXT,  sc.C_pen_acc.data(), pc_pre * float(pb[0]), dp_p);
                                    pen_delta_bf(fm.pen_def_csr[2], AG_SHORT, sc.C_pen_acc.data(), pc_pre * float(pb[1] * (1.0 - p_dpi)), dp_p);
                                    v5bf_axpy(qr_b[bt], dp_pre, 1.0f); v5bf_axpy(qr_b[bt], dp_r, 1.0f);
                                    v5bf_axpy(qp_b[bt], dp_pre, 1.0f); v5bf_axpy(qp_b[bt], dp_p, 1.0f);
                                }
                                if (has_stop1) {
                                    if (fm.has_sl_decel) {
                                        const auto& sl_csr = fm.m1_sl_csr[0][qr][bt];
                                        eval_m_bf(sl_csr, qsl_b[bt]);
                                        if (use_pen_clk) {
                                            v5bf_axpy(qsl_b[bt], dp_pre, 1.0f); v5bf_axpy(qsl_b[bt], dp_r, 1.0f);
                                        }
                                        v5bf_axpy_sub(qsl_b[bt], sl_sp_b, rtd_b, p_slide_stop * float(sl_csr.scalars[st].w_rtd));
                                    } else {
                                        qsl_b[bt] = qr_b[bt];
                                        v5bf_axpy_sub(qsl_b[bt], sl_sp_b, rtd_b, p_slide_stop * float(fm.m1_run_csr[0][qr][bt].scalars[st].w_rtd));
                                    }
                                }
                            }
                            Vec5BF q_rc, q_pc, q_sc;
                            if (use_concede) {
                                v5bf_zero(q_rc); v5bf_zero(q_pc);
                                const float ptc = float(cfg->p_td_concede), pnc = 1.0f - ptc;
                                v5bf_axpy(q_rc, rtd_b, ptc); v5bf_axpy(q_rc, qr_b[1], pnc);
                                v5bf_axpy(q_pc, rtd_b, ptc); v5bf_axpy(q_pc, qp_b[1], pnc);
                                if (has_stop1) {
                                    v5bf_zero(q_sc);
                                    v5bf_axpy(q_sc, sl_sp_b, ptc * p_slide_stop);
                                    v5bf_axpy(q_sc, rtd_b, ptc * (1.0f - p_slide_stop));
                                    v5bf_axpy(q_sc, qsl_b[1], pnc);
                                }
                            }
                            Vec5BF vr_e, vp_e, vsl_e;
                            if (use_locked_d0) {
                                size_t sl = lock_in->slot(ot, dt, ti, st);
                                const float q0 = lock_in->pi_def[sl * 4 + 0], q1 = lock_in->pi_def[sl * 4 + 1];
                                const float q2 = lock_in->pi_def[sl * 4 + 2], q3 = lock_in->pi_def[sl * 4 + 3];
                                v5bf_zero(vr_e); v5bf_axpy(vr_e, qr_b[0], q0); v5bf_axpy(vr_e, qr_b[1], q1); v5bf_axpy(vr_e, qr_b[2], q2); if (q3 > 0.0f) v5bf_axpy(vr_e, q_rc, q3);
                                v5bf_zero(vp_e); v5bf_axpy(vp_e, qp_b[0], q0); v5bf_axpy(vp_e, qp_b[1], q1); v5bf_axpy(vp_e, qp_b[2], q2); if (q3 > 0.0f) v5bf_axpy(vp_e, q_pc, q3);
                                if (has_stop1) { v5bf_zero(vsl_e); v5bf_axpy(vsl_e, qsl_b[0], q0); v5bf_axpy(vsl_e, qsl_b[1], q1); v5bf_axpy(vsl_e, qsl_b[2], q2); if (q3 > 0.0f) v5bf_axpy(vsl_e, q_sc, q3); }
                            } else {
                                const double* q_emp = inp->p_box_grid + (qr * N_ST + st) * 3;
                                for (int b = 0; b < n_active; ++b) {
                                    Vec5 qr1[3] = {v5bf_extract(qr_b[0], b), v5bf_extract(qr_b[1], b), v5bf_extract(qr_b[2], b)};
                                    Vec5 qp1[3] = {v5bf_extract(qp_b[0], b), v5bf_extract(qp_b[1], b), v5bf_extract(qp_b[2], b)};
                                    v5bf_insert(vr_e, b, eval_def_kl_br(qr1, use_concede, v5bf_extract(q_rc, b), q_emp, cfg->lambda_kl, nullptr));
                                    v5bf_insert(vp_e, b, eval_def_kl_br(qp1, use_concede, v5bf_extract(q_pc, b), q_emp, cfg->lambda_kl, nullptr));
                                    if (has_stop1) {
                                        Vec5 qs1[3] = {v5bf_extract(qsl_b[0], b), v5bf_extract(qsl_b[1], b), v5bf_extract(qsl_b[2], b)};
                                        v5bf_insert(vsl_e, b, eval_def_kl_br(qs1, use_concede, v5bf_extract(q_sc, b), q_emp, cfg->lambda_kl, nullptr));
                                    }
                                }
                            }
                            Vec5BF& dst = vs_out[st];
                            int32_t best_a_lane[BATCH_LF];
                            for (int b = 0; b < n_active; ++b) {
                                const float lam_b = eff_lams[b];
                                auto j_of = [&](const Vec5BF& v) -> float { return v.d[4][b] + lam_b * (v.d[0][b] + (fg_viab ? v.d[1][b] : 0.0f)); };
                                const Vec5BF* best_p = &vr_e; float bj = j_of(vr_e); int32_t ba = 0;
                                { float j = j_of(vp_e); if (j > bj) { bj = j; best_p = &vp_e; ba = 1; } }
                                if (en_fg) { float j = j_of(q_fg); if (j > bj) { bj = j; best_p = &q_fg; ba = 2; } }
                                { float j = j_of(q_pt); if (j > bj) { bj = j; best_p = &q_pt; ba = 3; } }
                                if (en_kn) { float j = j_of(q_kn); if (j > bj) { bj = j; best_p = &q_kn; ba = 4; } }
                                if (has_stop1) { float j = j_of(vsl_e); if (j > bj) { bj = j; best_p = &vsl_e; ba = stop1_act; } }
                                for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = best_p->d[ch][b];
                                best_a_lane[b] = ba;
                            }
                            for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = dst.d[ch][0];
                            if (vro_out) {
                                Vec5BF& rdst = vro_out[st];
                                if (!has_dp_ro) {
                                    rdst = dst;
                                } else {
                                    Vec5BF vr_ro = vr_e, vp_ro = vp_e, vsl_ro = vsl_e;
                                    if (use_locked_d0) {
                                        size_t sl = lock_in->slot(ot, dt, ti, st);
                                        const float q3 = lock_in->pi_def[sl * 4 + 3];
                                        const float ro_wt = 1.0f - (use_concede ? q3 * float(cfg->p_td_concede) : 0.0f);
                                        v5bf_axpy(vr_ro, dp_ro, ro_wt);
                                        v5bf_axpy(vp_ro, dp_ro, ro_wt);
                                        if (has_stop1) v5bf_axpy(vsl_ro, dp_ro, ro_wt);
                                    } else {
                                        const double* q_emp = inp->p_box_grid + (qr * N_ST + st) * 3;
                                        for (int b = 0; b < n_active; ++b) {
                                            Vec5 qr1[3], qp1[3], qs1[3];
                                            Vec5 dro = v5bf_extract(dp_ro, b);
                                            for (int bt = 0; bt < 3; ++bt) {
                                                qr1[bt] = v5bf_extract(qr_b[bt], b); for (int ch = 0; ch < 5; ++ch) qr1[bt].d[ch] += dro.d[ch];
                                                qp1[bt] = v5bf_extract(qp_b[bt], b); for (int ch = 0; ch < 5; ++ch) qp1[bt].d[ch] += dro.d[ch];
                                                if (has_stop1) { qs1[bt] = v5bf_extract(qsl_b[bt], b); for (int ch = 0; ch < 5; ++ch) qs1[bt].d[ch] += dro.d[ch]; }
                                            }
                                            Vec5 rtd1 = v5bf_extract(rtd_b, b);
                                            Vec5 qrc1 = v5_lin2(rtd1, cfg->p_td_concede, qr1[1], 1.0 - cfg->p_td_concede);
                                            Vec5 qpc1 = v5_lin2(rtd1, cfg->p_td_concede, qp1[1], 1.0 - cfg->p_td_concede);
                                            v5bf_insert(vr_ro, b, eval_def_kl_br(qr1, use_concede, qrc1, q_emp, cfg->lambda_kl, nullptr));
                                            v5bf_insert(vp_ro, b, eval_def_kl_br(qp1, use_concede, qpc1, q_emp, cfg->lambda_kl, nullptr));
                                            if (has_stop1) {
                                                Vec5 sls1 = v5bf_extract(sl_sp_b, b);
                                                Vec5 qsc1 = v5_lin2(v5_lin2(sls1, double(p_slide_stop), rtd1, 1.0 - double(p_slide_stop)), cfg->p_td_concede, qs1[1], 1.0 - cfg->p_td_concede);
                                                v5bf_insert(vsl_ro, b, eval_def_kl_br(qs1, use_concede, qsc1, q_emp, cfg->lambda_kl, nullptr));
                                            }
                                        }
                                    }
                                    for (int b = 0; b < n_active; ++b) {
                                        const float lam_b = eff_lams[b];
                                        auto j_of = [&](const Vec5BF& v) -> float { return v.d[4][b] + lam_b * (v.d[0][b] + (fg_viab ? v.d[1][b] : 0.0f)); };
                                        const Vec5BF* bp = &vr_ro; float bj = j_of(vr_ro);
                                        { float j = j_of(vp_ro); if (j > bj) { bj = j; bp = &vp_ro; } }
                                        if (en_fg) { float j = j_of(q_fg); if (j > bj) { bj = j; bp = &q_fg; } }
                                        { float j = j_of(q_pt); if (j > bj) { bj = j; bp = &q_pt; } }
                                        if (en_kn) { float j = j_of(q_kn); if (j > bj) { bj = j; bp = &q_kn; } }
                                        if (has_stop1) { float j = j_of(vsl_ro); if (j > bj) { bj = j; bp = &vsl_ro; } }
                                        for (int ch = 0; ch < 5; ++ch) rdst.d[ch][b] = bp->d[ch][b];
                                    }
                                    for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) rdst.d[ch][b] = rdst.d[ch][0];
                                }
                            }
                            if (!qb_here.empty()) {
                                for (const auto& qi : qb_here) if (queries[qi.qi].st == st) {
                                    #pragma omp critical
                                    {
                                        v5bf_axpy(q_acc[qi.qi], dst, float(qi.w));
                                        if (qi.w > q_wmax[qi.qi]) {
                                            q_wmax[qi.qi] = qi.w;
                                            for (int b = 0; b < n_active; ++b) q_act[size_t(b) * n_queries + qi.qi] = best_a_lane[b];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    #pragma omp for schedule(static)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        Vec5BF vt[3]; v5bf_zero(vt[0]); v5bf_zero(vt[1]); v5bf_zero(vt[2]);
                        if (!use_runoff) {
                            for (int32_t di = 0; di < n_dc_tir; ++di) {
                                const Vec5BF& src = get_vs(dc_tir_list[di])[st];
                                if (dc_tir_w[0][di] > 0.0f) v5bf_axpy(vt[0], src, dc_tir_w[0][di]);
                                if (dc_tir_w[1][di] > 0.0f) v5bf_axpy(vt[1], src, dc_tir_w[1][di]);
                                if (dc_tir_w[2][di] > 0.0f) v5bf_axpy(vt[2], src, dc_tir_w[2][di]);
                            }
                        } else {
                            for (int32_t ki = 0; ki < n_dc_k; ++ki) {
                                const int32_t k = dc_k_list[ki], ta = k_ta_arr[k];
                                const Vec5BF& ve = sc.v_stop_ro[size_t(ta) * N_ST + st];
                                if (dc_wk_map[0][k] > 0.0f) v5bf_axpy(vt[0], ve, dc_wk_map[0][k]);
                                if (dc_wk_map[1][k] > 0.0f) v5bf_axpy(vt[1], ve, dc_wk_map[1][k]);
                                if (dc_wk_map[2][k] > 0.0f) v5bf_axpy(vt[2], ve, dc_wk_map[2][k]);
                            }
                        }
                        Vec5BF v_bl; v5bf_zero(v_bl);
                        for (int32_t r = 0; r < tiw_bl.n; ++r) v5bf_axpy(v_bl, get_vs(tiw_bl.ti[r])[st], float(tiw_bl.w[r]));
                        Vec5BF v_oto; v5bf_zero(v_oto);
                        const bool has_oto = (ot > 0);
                        if (has_oto) {
                            const Vec5BF* src_oto = oto_2mw ? vs_cur : vs_om1;
                            for (int32_t r = 0; r < tiw_oto.n; ++r) v5bf_axpy(v_oto, src_oto[size_t(tiw_oto.ti[r]) * N_ST + st], float(tiw_oto.w[r]));
                        }
                        Vec5BF v_sp; v5bf_zero(v_sp);
                        const int32_t dn = inp->state_down[st], st_sp = meta.st_after_spike[st];
                        const bool has_sp = (dn <= 3);
                        if (has_sp) for (int32_t si = 0; si < n_sp_u; ++si) v5bf_axpy(v_sp, get_vs(sp_u_tir[si])[sp_u_flag[si] ? st_sp : st], sp_u_w[si]);
                        Vec5BF v_dto; v5bf_zero(v_dto);
                        if (dt > 0) {
                            const Vec5BF* src_dto = dto_2mw ? vs_cur : vs_dm1;
                            for (int32_t r = 0; r < tiw_dto.n; ++r) v5bf_axpy(v_dto, src_dto[size_t(tiw_dto.ti[r]) * N_ST + st], float(tiw_dto.w[r]));
                        }
                        Vec5BF& dst = vr_out[st];
                        int32_t bt_lane[BATCH_LF], dto_lane[BATCH_LF];
                        for (int b = 0; b < n_active; ++b) {
                            const float lam_b = eff_lams[b];
                            auto j_of = [&](const Vec5BF& v) -> float { return v.d[4][b] + lam_b * (v.d[0][b] + (fg_viab ? v.d[1][b] : 0.0f)); };
                            const Vec5BF* bh_p = &vt[0]; float bh_j = -1e18f; int32_t bt = 0;
                            auto try_r = [&](const Vec5BF& c, int32_t id) { float j = j_of(c); if (j > bh_j) { bh_j = j; bh_p = &c; bt = id; } };
                            if (forced_tempo < 0 || forced_tempo == 0) try_r(vt[0], 0);
                            if (forced_tempo < 0 || forced_tempo == 1) try_r(vt[1], 1);
                            if (forced_tempo < 0 || forced_tempo == 2) { try_r(vt[2], 2); try_r(v_bl, 2); }
                            if (has_oto) try_r(v_oto, 3);
                            if (has_sp) try_r(v_sp, 4);
                            const Vec5BF* fin_p = bh_p; int32_t ud = 0;
                            if (dt > 0) {
                                const bool pick_oto_on_def = has_oto && (j_of(v_oto) > j_of(v_dto));
                                const Vec5BF* dopt_p = pick_oto_on_def ? &v_oto : &v_dto;
                                if (use_locked_d0) {
                                    if (lock_in->def_to[lock_in->slot(ot, dt, ti, st)]) { fin_p = dopt_p; ud = 1; }
                                } else if (dopt_p->d[4][b] < bh_p->d[4][b]) {
                                    fin_p = dopt_p; ud = pick_oto_on_def ? 0 : 1;
                                }
                            }
                            for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = fin_p->d[ch][b];
                            bt_lane[b] = bt; dto_lane[b] = ud;
                        }
                        for (int b = n_active; b < BATCH_LF; ++b) for (int ch = 0; ch < 5; ++ch) dst.d[ch][b] = dst.d[ch][0];
                        if (!qb_here.empty()) {
                            for (const auto& qi : qb_here) if (queries[qi.qi].st == st && qi.w >= q_wmax[qi.qi] - 1e-12) {
                                #pragma omp critical
                                for (int b = 0; b < n_active; ++b) {
                                    q_run[size_t(b) * n_queries + qi.qi] = bt_lane[b];
                                    q_dto[size_t(b) * n_queries + qi.qi] = dto_lane[b];
                                }
                            }
                        }
                    }
                } // end omp parallel
            } // end ti
        } // end dt
    } // end ot

    for (int b = 0; b < n_active; ++b) {
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            for (int ch = 0; ch < 5; ++ch)
                out_v5_batch[(size_t(b) * n_queries + qi) * 5 + ch] = double(q_acc[qi].d[ch][b]);
            if (out_act_batch) out_act_batch[size_t(b) * n_queries + qi] = q_act[size_t(b) * n_queries + qi];
            if (out_run_batch) out_run_batch[size_t(b) * n_queries + qi] = q_run[size_t(b) * n_queries + qi];
            if (out_dto_batch) out_dto_batch[size_t(b) * n_queries + qi] = q_dto[size_t(b) * n_queries + qi];
        }
    }
}

} // namespace
