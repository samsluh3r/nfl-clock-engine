#include "clock_solver_core.hpp"

namespace {
using namespace clock_core;

// ============================================================================
// Templated Tile-Outer Backward Dynamic Programming Engine (float OR double!)
// ============================================================================

struct SolverWorkspace {
    FactoredModel fm;
    AlignedBufBytes ring;
    AlignedBufBytes w_post_buf, td_val_buf, fg_val_buf, saf_val_buf;
    AlignedBufBytes p6_val_buf, xp_wp_buf, tpt_wp_buf, onside_wp_buf;
    AlignedBufBytes C_stop_tile, C_run_tile;
    AlignedBufBytes C_pen_acc_tile, C_pen_po_tile, C_pen_pd_tile;
    AlignedBufBytes C10_ag_stop, C10_ag_run, C10_ag_stop_f, C10_stop, C10_stop_f;
    AlignedBufBytes C_td_v, C_fg_v, C_sf_v, C_p6_v, C_td_ag, C_sf_ag;
    AlignedBufBytes E_dpi, E_int, E_fum, E_fg_blk, E_punt_live;
    AlignedBufBytes tmp_s_buf, tmp_as_buf, tmp_ar_buf;
    struct QSlot { int32_t qi; int32_t r; };
    std::vector<std::vector<QSlot>> q_by_ti;
};

template <typename Real>
struct BufView {
    Real* ptr = nullptr;
    size_t n = 0;
    Real* data() { return ptr; }
    const Real* data() const { return ptr; }
};

struct McCapture {
    int32_t ti_max = 0;
    std::vector<uint8_t> pi_stop;       // [n_t * N_ST * N_SDTO] (0..5)
    std::vector<uint8_t> pi_run;        // [n_t * N_ST * N_SDTO] bits 0..2=off_tempo(0..4), bit3=bleed38, bit4=def_to
    std::vector<uint8_t> onside_choice; // [n_t * N_SDTO] (0/1)
    std::vector<uint8_t> pat_choice;    // [n_t * N_SDTO] (0=XP, 1=2PT)
};

struct FrozenTerminalsOut {
    int32_t sd_count;
    const int32_t* sd_list;      // [sd_count] values in [-SD_MAX, SD_MAX]
    double* w_post_td;           // [sd_count * n_t * N_TO]
    double* w_post_fg;           // [sd_count * n_t * N_TO]
    double* w_post_saf;          // [sd_count * n_t * N_TO]
    double* v_opp_td;            // [sd_count * n_t * N_TO]
    double* v_opp_1st10;         // [sd_count * n_t * N_TO * N_YDL]
};

template <typename Real>
static int32_t run_solver_impl(
    SolverWorkspace* ws,
    const SolverInputs* inp, const SolverConfig* cfg,
    const QueryRow* queries, int32_t n_queries, QueryOut* q_out,
    double* w_post_out, double* conservation_max_err_out,
    double* max_exploit_out, double* stats_out,
    McCapture* mc_cap = nullptr,
    FrozenTerminalsOut* ft_out = nullptr
) {
    if (cfg->n_threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(cfg->n_threads);
#endif
    }
    const int32_t dt_mode = cfg->dt_mode;
    const int32_t ti_max = tsec_to_ti_max(cfg->t_max_sec, dt_mode);
    const int32_t n_t = ti_max + 1;
    const bool is_nash = (cfg->solver_mode == 1);
    const bool use_slide = (cfg->enable_slide != 0);
    const double p_slide_stop = std::clamp(inp->p_slide_stop_at_1, 0.0, 1.0);
    const bool use_concede = (is_nash && cfg->enable_concede_td != 0);
    constexpr bool IS_F32 = (sizeof(Real) == 4);

    const bool do_prof = (std::getenv("CLOCK_SOLVER_PROFILE") != nullptr);
    double tp_build = 0, tp_A = 0, tp_B = 0, tp_4A = 0, tp_4B = 0, tp_4C = 0;
    auto clk_now = []() { return std::chrono::steady_clock::now(); };
    auto clk_ms = [](auto t0, auto t1) { return std::chrono::duration<double, std::milli>(t1 - t0).count(); };

    auto _t0 = clk_now();
    FactoredModel& fm = ws->fm;
    fm.build(inp, cfg, IS_F32);
    tp_build = clk_ms(_t0, clk_now());
    if (conservation_max_err_out) *conservation_max_err_out = fm.max_cons_err;

    const bool is_sym = fm.is_sym;
    const int32_t n_tm_loop = is_sym ? 1 : 2;

    double ot_wp0 = 0.5, ot_w = 0.5, ot_l = 0.5, ot_t = 0.0;
    solve_ot_markov(cfg->pregame_wp, cfg->total_line, cfg->is_postseason, cfg->reg_ot_both_poss,
                    ot_wp0, ot_w, ot_l, ot_t);
    double ot_wp[2] = {ot_wp0, 1.0 - ot_wp0};

    // TILE-OUTER rolling ring buffer: [ti][tm][is_run][tile][st][j]
    // Each (ti, tm, is_run, tile) is a 100% CONTIGUOUS array, kept persistent in ws!
    const size_t tile_stride = size_t(N_ST) * BLOCK_U;
    const size_t slice_stride = size_t(N_TILES) * tile_stride;
    const size_t ring_tm_stride = size_t(2) * slice_stride;
    const size_t ring_ti_stride = size_t(2) * ring_tm_stride;
    const size_t ring_n = size_t(RING_LEN) * ring_ti_stride;
    BufView<Real> ring{ws->ring.acquire<Real>(ring_n, false), ring_n};
    auto get_tile = [&](int32_t ti, int32_t tm, int32_t is_run, int32_t tile) -> Real* {
        return ring.data() + size_t(ti & (RING_LEN - 1)) * ring_ti_stride
             + size_t(tm) * ring_tm_stride + size_t(is_run) * slice_stride
             + size_t(tile) * tile_stride;
    };
    auto read_v_pt = [&](int32_t ti, int32_t tm, int32_t is_run, int32_t st, int32_t u) -> Real {
        int32_t tile = u / BLOCK_U, j = u - tile * BLOCK_U;
        return get_tile(ti, tm, is_run, tile)[size_t(st) * BLOCK_U + j];
    };
    auto read_v_interp = [&](int32_t tm, int32_t is_run, int32_t t_sec, int32_t st, int32_t u) -> double {
        auto tiw = tsec_to_ti_weights(t_sec, dt_mode, ti_max);
        double val = 0.0;
        for (int32_t r = 0; r < tiw.n; ++r)
            val += tiw.w[r] * double(read_v_pt(tiw.ti[r], tm, is_run, st, u));
        return val;
    };

    // Per-ti scoring buffers ([tm][ti][s][to], standard u layout), persistent in ws
    const size_t n_wp = size_t(2) * n_t * N_SDTO;
    BufView<Real> w_post_buf{ws->w_post_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> td_val_buf{ws->td_val_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> fg_val_buf{ws->fg_val_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> saf_val_buf{ws->saf_val_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> p6_val_buf{ws->p6_val_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> xp_wp_buf{ws->xp_wp_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> tpt_wp_buf{ws->tpt_wp_buf.acquire<Real>(n_wp, true), n_wp};
    BufView<Real> onside_wp_buf{ws->onside_wp_buf.acquire<Real>(n_wp, true), n_wp};
    auto wp_idx = [&](int32_t tm, int32_t ti) -> size_t { return (size_t(tm) * n_t + size_t(ti)) * N_SDTO; };

    // SINGLE-TILE L3-RESIDENT scratch, persistent in ws
    const size_t cs_n = size_t(N_AG) * tile_stride;
    const size_t cr_n = size_t(N_AG_RUN) * tile_stride;
    BufView<Real> C_stop_tile{ws->C_stop_tile.acquire<Real>(cs_n, false), cs_n};
    BufView<Real> C_run_tile{ws->C_run_tile.acquire<Real>(cr_n, false), cr_n};
    BufView<Real> C_pen_acc_tile{ws->C_pen_acc_tile.acquire<Real>(tile_stride, false), tile_stride};
    BufView<Real> C_pen_po_tile{ws->C_pen_po_tile.acquire<Real>(tile_stride, false), tile_stride};
    BufView<Real> C_pen_pd_tile{ws->C_pen_pd_tile.acquire<Real>(tile_stride, false), tile_stride};

    // Tiny 72-row C10 buffers (laid out [tm][tile][grp][iy][j]), persistent in ws
    const size_t y10_tile_stride = size_t(N_YDL) * BLOCK_U;
    const size_t c10_ag_s_n = size_t(2) * N_TILES * N_AG * y10_tile_stride;
    const size_t c10_ag_r_n = size_t(2) * N_TILES * N_AG_RUN * y10_tile_stride;
    const size_t c10_s_n = size_t(2) * N_TILES * N_CLK_GRP * y10_tile_stride;
    const size_t c_grp_v_n = size_t(2) * N_CLK_GRP * N_SDTO;
    const size_t c_ag_v_n = size_t(2) * N_AG * N_SDTO;
    BufView<Real> C10_ag_stop{ws->C10_ag_stop.acquire<Real>(c10_ag_s_n, false), c10_ag_s_n};
    BufView<Real> C10_ag_run{ws->C10_ag_run.acquire<Real>(c10_ag_r_n, false), c10_ag_r_n};
    BufView<Real> C10_ag_stop_f{ws->C10_ag_stop_f.acquire<Real>(c10_ag_s_n, false), c10_ag_s_n};
    BufView<Real> C10_stop{ws->C10_stop.acquire<Real>(c10_s_n, false), c10_s_n};
    BufView<Real> C10_stop_f{ws->C10_stop_f.acquire<Real>(c10_s_n, false), c10_s_n};
    BufView<Real> C_td_v{ws->C_td_v.acquire<Real>(c_grp_v_n, false), c_grp_v_n};
    BufView<Real> C_fg_v{ws->C_fg_v.acquire<Real>(c_grp_v_n, false), c_grp_v_n};
    BufView<Real> C_sf_v{ws->C_sf_v.acquire<Real>(c_grp_v_n, false), c_grp_v_n};
    BufView<Real> C_p6_v{ws->C_p6_v.acquire<Real>(c_grp_v_n, false), c_grp_v_n};
    BufView<Real> C_td_ag{ws->C_td_ag.acquire<Real>(c_ag_v_n, false), c_ag_v_n};
    BufView<Real> C_sf_ag{ws->C_sf_ag.acquire<Real>(c_ag_v_n, false), c_ag_v_n};

    // Step B expected value buffers (laid out [tm][tile][iy][j]), persistent in ws
    const size_t e_n = size_t(2) * N_TILES * y10_tile_stride;
    BufView<Real> E_dpi{ws->E_dpi.acquire<Real>(e_n, false), e_n};
    BufView<Real> E_int{ws->E_int.acquire<Real>(e_n, false), e_n};
    BufView<Real> E_fum{ws->E_fum.acquire<Real>(2 * e_n, false), 2 * e_n};
    BufView<Real> E_fg_blk{ws->E_fg_blk.acquire<Real>(e_n, false), e_n};
    BufView<Real> E_punt_live{ws->E_punt_live.acquire<Real>(e_n, false), e_n};

    // Pre-acquire temporary Step A 72-row buffers from ws
    const size_t tmp_s_n = size_t(N_CLK_GRP) * N_YDL * N_SDTO;
    const size_t tmp_as_n = size_t(N_AG) * N_YDL * N_SDTO;
    const size_t tmp_ar_n = size_t(N_AG_RUN) * N_YDL * N_SDTO;
    BufView<Real> tmp_s_buf{ws->tmp_s_buf.acquire<Real>(tmp_s_n, false), tmp_s_n};
    BufView<Real> tmp_as_buf{ws->tmp_as_buf.acquire<Real>(tmp_as_n, false), tmp_as_n};
    BufView<Real> tmp_ar_buf{ws->tmp_ar_buf.acquire<Real>(tmp_ar_n, false), tmp_ar_n};

    // Exact runoff-adjusted stopped-clock values for t_sec in [0..60] (scrimmage actions only; exact ta_zero = t_prev_max!)
    const int32_t n_ro_tm = is_sym ? 1 : 2;
    const bool alloc_vro = (cfg->enable_10s_runoff != 0);
    std::vector<Real> v_stop_ro_buf(alloc_vro ? (size_t(n_ro_tm) * 61 * N_TILES * N_ST * BLOCK_U) : 0, Real(0));
    auto get_vro_row = [&](int32_t ti_r, int32_t tm_r, int32_t st_r, int32_t tile_r) -> Real* {
        int32_t tmb = is_sym ? 0 : tm_r;
        return v_stop_ro_buf.data() + (((size_t(tmb) * 61 + size_t(ti_r)) * N_TILES + size_t(tile_r)) * N_ST + size_t(st_r)) * BLOCK_U;
    };
    auto read_vro_pt = [&](int32_t ti_r, int32_t tm_r, int32_t st_r, int32_t u_r) -> Real {
        int32_t tile_r = u_r / BLOCK_U, j_r = u_r % BLOCK_U;
        return get_vro_row(ti_r, tm_r, st_r, tile_r)[j_r];
    };

    // Kickoff & clock helpers
    struct KoEntry { int32_t k; int32_t iy; double w; };
    std::vector<KoEntry> ko_entries;
    for (int32_t k = 0; k <= MAX_KO_SEC; ++k) {
        for (int32_t yi = 0; yi < 99; ++yi) {
            double p = inp->ko_p_aim_sec_ydl[k * 99 + yi]; if (p <= 1e-12) continue;
            auto m1 = fm.sm.map_1st10(yi + 1);
            for (int32_t r = 0; r < m1.n; ++r) ko_entries.push_back({k, m1.iy[r], p * m1.w[r]});
        }
    }
    auto saf_fk_m1 = fm.sm.map_1st10(65);
    auto ons_rec_m1 = fm.sm.map_1st10(inp->onside_rec_ydl);
    auto ons_fail_m1 = fm.sm.map_1st10(inp->onside_fail_opp_ydl);
    auto ko_fum_m1 = fm.sm.map_1st10(std::clamp(100 - inp->ko_fum_rec_ydl, 1, 99));
    auto int_tb_m1 = fm.sm.map_1st10(80);

    double clk_pmf[N_CLK_GRP][ACT_CLK_LEN];
    int32_t clk_nz[N_CLK_GRP], clk_k[N_CLK_GRP][ACT_CLK_LEN]; double clk_w[N_CLK_GRP][ACT_CLK_LEN];
    int32_t ag_nz[N_AG], ag_k[N_AG][ACT_CLK_LEN]; double ag_w[N_AG][ACT_CLK_LEN];
    int32_t ag_ex_nz[N_AG], ag_ex_k[N_AG][ACT_CLK_LEN]; double ag_ex_w[N_AG][ACT_CLK_LEN];
    build_clock_pmf_group(inp, clk_pmf, clk_nz, clk_k, clk_w,
                          ag_nz, ag_k, ag_w, ag_ex_nz, ag_ex_k, ag_ex_w);

    // FULL empirical spike_clk_pmf (all nonzero bins 0..45s; zero 2-point cliff!)
    int32_t sp_nz = 0, sp_k[DEAD_CLK_LEN]; double sp_w[DEAD_CLK_LEN];
    {
        double s = 0.0;
        for (int k = 0; k < DEAD_CLK_LEN; ++k) s += std::max(0.0, inp->spike_clk_pmf[k]);
        if (s > 0.0) {
            double inv = 1.0 / s, ks = 0.0;
            for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                double w = std::max(0.0, inp->spike_clk_pmf[k]) * inv;
                if (w > 1e-12) { sp_k[sp_nz] = k; sp_w[sp_nz] = w; ks += w; ++sp_nz; }
            }
            if (sp_nz > 0 && ks > 0.0) { double inv2 = 1.0 / ks; for (int i = 0; i < sp_nz; ++i) sp_w[i] *= inv2; }
        }
        if (sp_nz == 0) { sp_k[0] = 10; sp_w[0] = 1.0; sp_nz = 1; }
    }

    // Compact 6s-knot penalty dead-ball PMFs from dead_clk_pen_pmf (3 rows: pre_off, pre_def, accepted_live)
    // Wired outside Q4 final 5:00 (t_sec > 300) per NFL Rule 4-3-2!
    int32_t pen_nz[3] = {}, pen_k[3][DEAD_CLK_LEN] = {}; double pen_w[3][DEAD_CLK_LEN] = {};
    if (inp->dead_clk_pen_pmf) {
        for (int32_t pr = 0; pr < 3; ++pr) {
            const double* src = inp->dead_clk_pen_pmf + pr * DEAD_CLK_LEN;
            double s = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) s += std::max(0.0, src[k]);
            double inv = (s > 0.0) ? (1.0 / s) : 1.0;
            double bk[DEAD_CLK_LEN] = {};
            for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                double w = std::max(0.0, src[k]) * inv; if (w <= 1e-12) continue;
                int32_t ke = (pr == 2) ? std::min(DEAD_CLK_LEN - 1, k + 7) : k;
                int32_t lo = (ke / 6) * 6, hi = std::min(DEAD_CLK_LEN - 1, lo + 6);
                if (ke == 0 || hi == lo) bk[ke] += w;
                else {
                    double f = double(ke - lo) / double(hi - lo);
                    bk[lo] += w * (1.0 - f); bk[hi] += w * f;
                }
            }
            for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                if (bk[k] > 1e-12) { pen_k[pr][pen_nz[pr]] = k; pen_w[pr][pen_nz[pr]] = bk[k]; ++pen_nz[pr]; }
            }
            if (pen_nz[pr] == 0) { pen_k[pr][0] = (pr == 2) ? 7 : 0; pen_w[pr][0] = 1.0; pen_nz[pr] = 1; }
        }
    }
    int32_t st_after_spike[N_ST], st_fs_n[N_ST], st_fs_st[N_ST][4]; double st_fs_w[N_ST][4];
    for (int32_t st = 0; st < N_ST; ++st) {
        st_after_spike[st] = (inp->state_down[st] <= 3) ? fm.sm.map(inp->state_ydl[st], inp->state_down[st] + 1, inp->state_togo[st]).st[0] : st;
        int32_t eff = apply_half_the_distance(inp->state_ydl[st], -5);
        int32_t yn = std::clamp(inp->state_ydl[st] - eff, 1, 99);
        auto mr = fm.sm.map(yn, inp->state_down[st], std::min(yn, std::min(20, inp->state_togo[st] + (-eff))));
        st_fs_n[st] = mr.n; for (int k = 0; k < mr.n; ++k) { st_fs_st[st][k] = mr.st[k]; st_fs_w[st][k] = mr.w[k]; }
    }

    // Clamped query metadata with full off-grid linear interpolation between ti[0] and ti[1]
    struct QueryMeta {
        int32_t tm, sd_raw, sd_c, ot, dt, st, t_sec;
        int32_t ti[2], n;
        double w[2];
        bool pre_2mw_straddle;
        QueryOut part[2];
        bool done[2];
    };
    std::vector<QueryMeta> qmeta(n_queries);
    auto& q_by_ti = ws->q_by_ti;
    if (int32_t(q_by_ti.size()) < n_t) q_by_ti.resize(n_t);
    for (int32_t ti = 0; ti < n_t; ++ti) q_by_ti[ti].clear();
    for (int32_t qi = 0; qi < n_queries; ++qi) {
        const auto& qr = queries[qi];
        auto& qm = qmeta[qi];
        std::memset(&qm, 0, sizeof(QueryMeta));
        qm.tm = std::clamp(qr.team, 0, 1);
        qm.sd_raw = qr.sd;
        qm.sd_c = std::clamp(qr.sd, -SD_MAX, SD_MAX);
        qm.ot = std::clamp(qr.o_to, 0, 3);
        qm.dt = std::clamp(qr.d_to, 0, 3);
        qm.st = std::clamp(qr.st, 0, N_ST - 1);
        qm.t_sec = std::max(0, qr.t_sec);
        auto tw = tsec_to_ti_weights(qm.t_sec, dt_mode, ti_max);
        qm.n = tw.n;
        for (int32_t r = 0; r < tw.n; ++r) {
            qm.ti[r] = tw.ti[r];
            qm.w[r] = tw.w[r];
            q_by_ti[tw.ti[r]].push_back({qi, r});
        }
        qm.pre_2mw_straddle = (qm.n == 2 && qm.t_sec > 120 && ti_to_tsec(qm.ti[0], dt_mode) == 120);
        if (q_out) std::memset(&q_out[qi], 0, sizeof(QueryOut));
    }
    auto apply_sd_tail_if_needed = [&](int32_t sd_raw, int32_t t_sec_q, double v) -> double {
        if (std::abs(sd_raw) <= SD_MAX) return v;
        return eval_extreme_sd_tail(sd_raw, t_sec_q, v);
    };
    auto eval_run_fields_at = [&](int32_t t_q, int32_t tm, int32_t st, int32_t sd_c, int32_t ot, int32_t dt,
                                  double& v_run_o, double v_run_off_o[5], double& def_to_o) {
        int32_t s = sd_c + SD_MAX, u = s * N_TO + ot * 4 + dt;
        int32_t qr_q = get_qtr_regime(t_q, sd_c), dn = inp->state_down[st], cb_q = get_clock_bucket(t_q);
        bool ur_q = (cfg->enable_10s_runoff != 0 && t_q <= 60);
        for (int32_t tm_m = 0; tm_m < 3; ++tm_m) {
            const double* dpmf = inp->dead_clk_pmf + ((tm_m * 4 + qr_q) * 5 + cb_q) * DEAD_CLK_LEN;
            double dsum = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) dsum += std::max(0.0, dpmf[k]);
            double inv = (dsum > 0.0) ? (1.0 / dsum) : 1.0, acc = 0.0;
            for (int32_t k = 0; k < DEAD_CLK_LEN; ++k) {
                double wk = std::max(0.0, dpmf[k]) * inv; if (wk <= 1e-12) continue;
                int32_t ta = (t_q > 120 && t_q - k <= 120) ? 120 : std::max(0, t_q - k);
                double vc = read_v_interp(tm, 0, ta, st, u);
                if (!ur_q || ta > 60) acc += wk * vc;
                else acc += wk * double(read_vro_pt(ta, tm, st, u));
            }
            v_run_off_o[tm_m] = acc;
        }
        int32_t t_bl_q = (t_q > 120 && t_q - 38 <= 120) ? 120 : std::max(0, t_q - 38);
        double v_bl = read_v_interp(tm, 0, t_bl_q, st, u);
        if (v_bl > v_run_off_o[2]) v_run_off_o[2] = v_bl;
        bool oto_2 = (t_q > 120 && t_q - std::max(0, cfg->off_to_delay) <= 120);
        int32_t t_oto_q = oto_2 ? 120 : std::max(0, t_q - std::max(0, cfg->off_to_delay));
        v_run_off_o[3] = (ot > 0) ? read_v_interp(tm, 0, t_oto_q, st, s * N_TO + (oto_2 ? ot : ot - 1) * 4 + dt) : -1.0;
        if (dn <= 3) {
            double acc = 0.0;
            for (int32_t j = 0; j < sp_nz; ++j) {
                int32_t k = sp_k[j]; bool h2 = (t_q > 120 && t_q - k <= 120);
                int32_t ta = h2 ? 120 : std::max(0, t_q - k);
                acc += sp_w[j] * read_v_interp(tm, 0, ta, (h2 || ta == 0) ? st : st_after_spike[st], u);
            }
            v_run_off_o[4] = acc;
        } else v_run_off_o[4] = -1.0;
        double bh = std::max({v_run_off_o[0], v_run_off_o[1], v_run_off_o[2], v_run_off_o[3], v_run_off_o[4]});
        if (dt > 0) {
            bool dto_2 = (t_q > 120 && t_q - std::max(0, cfg->def_to_delay) <= 120);
            int32_t t_dto_q = dto_2 ? 120 : std::max(0, t_q - std::max(0, cfg->def_to_delay));
            double vd = read_v_interp(tm, 0, t_dto_q, st, s * N_TO + ot * 4 + (dto_2 ? dt : dt - 1));
            double dopt = std::max(v_run_off_o[3], vd);
            v_run_o = std::min(bh, dopt);
            def_to_o = (dopt < bh) ? 1.0 : 0.0;
        } else {
            v_run_o = bh;
            def_to_o = 0.0;
        }
    };
    auto finalize_query = [&](int32_t qi) {
        if (!q_out) return;
        const auto& qm = qmeta[qi];
        for (int32_t r = 0; r < qm.n; ++r) if (!qm.done[r]) return;
        auto& qo = q_out[qi];
        if (qm.n == 1) {
            qo = qm.part[0];
        } else {
            const auto& p0 = qm.part[0]; const auto& p1 = qm.part[1];
            double w0 = qm.w[0], w1 = qm.w[1];
            qo.v_stop = w0 * p0.v_stop + w1 * p1.v_stop;
            qo.v_run  = w0 * p0.v_run  + w1 * p1.v_run;
            for (int a = 0; a < N_ACT; ++a) {
                qo.q_stop[a] = (p0.q_stop[a] < 0.0 || p1.q_stop[a] < 0.0) ? -1.0 : (w0 * p0.q_stop[a] + w1 * p1.q_stop[a]);
                qo.pi_off[a] = w0 * p0.pi_off[a] + w1 * p1.pi_off[a];
            }
            for (int j = 0; j < 4; ++j) qo.pi_def[j] = w0 * p0.pi_def[j] + w1 * p1.pi_def[j];
            for (int k = 0; k < 5; ++k)
                qo.v_run_off[k] = (p0.v_run_off[k] < 0.0 || p1.v_run_off[k] < 0.0) ? -1.0 : (w0 * p0.v_run_off[k] + w1 * p1.v_run_off[k]);
            qo.def_to_prob = w0 * p0.def_to_prob + w1 * p1.def_to_prob;
            qo.exploit_gap = std::max(p0.exploit_gap, p1.exploit_gap);
            qo.xp_wp = w0 * p0.xp_wp + w1 * p1.xp_wp;
            qo.tpt_wp = w0 * p0.tpt_wp + w1 * p1.tpt_wp;
            qo.pat_choice_wp = std::max(qo.xp_wp, qo.tpt_wp);
            qo.onside_wp = w0 * p0.onside_wp + w1 * p1.onside_wp;
            if (qm.pre_2mw_straddle) {
                // Exact pre-2MW Rule 4-3-2 evaluation (e.g. t_sec = 121 does NOT snap to post-2MW 120s)
                eval_run_fields_at(qm.t_sec, qm.tm, qm.st, qm.sd_c, qm.ot, qm.dt,
                                   qo.v_run, qo.v_run_off, qo.def_to_prob);
            }
        }
        if (std::abs(qm.sd_raw) > SD_MAX) {
            qo.v_stop = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.v_stop);
            qo.v_run  = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.v_run);
            for (int a = 0; a < N_ACT; ++a) if (qo.q_stop[a] >= 0.0) qo.q_stop[a] = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.q_stop[a]);
            for (int k = 0; k < 5; ++k) if (qo.v_run_off[k] >= 0.0) qo.v_run_off[k] = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.v_run_off[k]);
            qo.xp_wp = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.xp_wp);
            qo.tpt_wp = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.tpt_wp);
            qo.pat_choice_wp = std::max(qo.xp_wp, qo.tpt_wp);
            qo.onside_wp = apply_sd_tail_if_needed(qm.sd_raw, qm.t_sec, qo.onside_wp);
        }
    };

    // Helper: accumulate flipped row (1 - src[(34-s), dt, ot]) into standard dst[u]
    auto axpy_flip_from_ring = [&](Real* __restrict__ dst, int32_t tir, int32_t tm_src, int32_t st, Real w) {
        for (int32_t s = 0; s < N_SD; ++s) {
            int32_t s_op = N_SD - 1 - s;
            int32_t tile_op = s_op / SD_PER_TILE, s_in = s_op - tile_op * SD_PER_TILE;
            const Real* sr = get_tile(tir, tm_src, 0, tile_op) + size_t(st) * BLOCK_U + s_in * N_TO;
            Real* dr = dst + s * N_TO;
            for (int32_t ot = 0; ot < 4; ++ot) {
                dr[ot * 4 + 0] += w * (Real(1) - sr[0 * 4 + ot]);
                dr[ot * 4 + 1] += w * (Real(1) - sr[1 * 4 + ot]);
                dr[ot * 4 + 2] += w * (Real(1) - sr[2 * 4 + ot]);
                dr[ot * 4 + 3] += w * (Real(1) - sr[3 * 4 + ot]);
            }
        }
    };
    auto axpy_from_ring = [&](Real* __restrict__ dst, int32_t tir, int32_t tm_src, int32_t st, Real w) {
        for (int32_t tile = 0; tile < N_TILES; ++tile)
            axpy_n(dst + tile * BLOCK_U, get_tile(tir, tm_src, 0, tile) + size_t(st) * BLOCK_U, w, tile_len(tile));
    };

    auto compute_w_post_at = [&](int32_t ti, int32_t t_sec) {
        for (int32_t tm = 0; tm < 2; ++tm) {
            int32_t opp = 1 - tm;
            Real* wp_dst = w_post_buf.data() + wp_idx(tm, ti);
            Real* ons_dst = onside_wp_buf.data() + wp_idx(tm, ti);
            if (ti == 0) {
                for (int32_t s = 0; s < N_SD; ++s) {
                    Real v = Real((s - SD_MAX > 0) ? 1.0 : ((s - SD_MAX < 0) ? 0.0 : ot_wp[tm]));
                    for (int32_t to = 0; to < N_TO; ++to) { wp_dst[s * N_TO + to] = v; ons_dst[s * N_TO + to] = v; }
                }
                continue;
            }
            Real reg_ko[N_SDTO] = {};
            for (const auto& e : ko_entries) {
                auto tiw = tsec_to_ti_weights(std::max(0, t_sec - e.k), dt_mode, ti_max);
                for (int32_t r = 0; r < tiw.n; ++r)
                    axpy_flip_from_ring(reg_ko, tiw.ti[r], opp, fm.sm.st_1st10[e.iy], Real(e.w * tiw.w[r]));
            }
            if (inp->ko_p_ret_td > 0.0) {
                int32_t ta = std::max(0, t_sec - inp->ko_ret_td_sec);
                auto tiw = tsec_to_ti_weights(ta, dt_mode, ti_max);
                for (int32_t s = 0; s < N_SD; ++s) {
                    int32_t sd = s - SD_MAX;
                    for (int32_t ot = 0; ot < 4; ++ot) for (int32_t dt = 0; dt < 4; ++dt) {
                        double v_td = 0.0;
                        for (int32_t r = 0; r < tiw.n; ++r) {
                            const Real* opp_wp = w_post_buf.data() + wp_idx(opp, std::min(tiw.ti[r], ti - 1));
                            int32_t sd_o = -(sd - 7);
                            double vv = (sd_o > SD_MAX) ? eval_extreme_sd_tail(sd_o, ta, double(opp_wp[(N_SD-1)*N_TO + dt*4 + ot]))
                                      : (sd_o < -SD_MAX) ? eval_extreme_sd_tail(sd_o, ta, double(opp_wp[dt*4 + ot]))
                                      : double(opp_wp[(sd_o+SD_MAX)*N_TO + dt*4 + ot]);
                            v_td += tiw.w[r] * (1.0 - vv);
                        }
                        reg_ko[s * N_TO + ot * 4 + dt] += Real(inp->ko_p_ret_td * v_td);
                    }
                }
            }
            if (inp->ko_p_fum_lost > 0.0) {
                auto tiw = tsec_to_ti_weights(std::max(0, t_sec - inp->ko_fum_sec), dt_mode, ti_max);
                for (int32_t r = 0; r < tiw.n; ++r)
                    for (int32_t k = 0; k < ko_fum_m1.n; ++k)
                        axpy_from_ring(reg_ko, tiw.ti[r], tm, fm.sm.st_1st10[ko_fum_m1.iy[k]], Real(inp->ko_p_fum_lost * ko_fum_m1.w[k] * tiw.w[r]));
            }
            Real ons_ko[N_SDTO] = {};
            if (cfg->enable_onside && inp->onside_p_rec > 0.0) {
                auto tiw = tsec_to_ti_weights(std::max(0, t_sec - inp->onside_clock_sec), dt_mode, ti_max);
                for (int32_t r = 0; r < tiw.n; ++r) {
                    for (int32_t k = 0; k < ons_rec_m1.n; ++k)
                        axpy_from_ring(ons_ko, tiw.ti[r], tm, fm.sm.st_1st10[ons_rec_m1.iy[k]], Real(inp->onside_p_rec * ons_rec_m1.w[k] * tiw.w[r]));
                    for (int32_t k = 0; k < ons_fail_m1.n; ++k)
                        axpy_flip_from_ring(ons_ko, tiw.ti[r], opp, fm.sm.st_1st10[ons_fail_m1.iy[k]], Real((1.0 - inp->onside_p_rec) * ons_fail_m1.w[k] * tiw.w[r]));
                }
            }
            for (int32_t s = 0; s < N_SD; ++s) {
                int32_t sd = s - SD_MAX;
                for (int32_t to = 0; to < N_TO; ++to) {
                    int32_t u = s * N_TO + to;
                    ons_dst[u] = cfg->enable_onside ? ons_ko[u] : reg_ko[u];
                    bool use_ons = (cfg->enable_onside && sd < 0 && ons_ko[u] > reg_ko[u]);
                    wp_dst[u] = use_ons ? ons_ko[u] : reg_ko[u];
                    if (mc_cap && tm == 0) mc_cap->onside_choice[size_t(ti) * N_SDTO + u] = use_ons ? 1 : 0;
                }
            }
        }
    };

    auto compute_scoring_vals_at = [&](int32_t ti, int32_t t_sec) {
        for (int32_t tm = 0; tm < 2; ++tm) {
            int32_t opp = 1 - tm;
            const Real* wp_tm = w_post_buf.data() + wp_idx(tm, ti);
            Real* td_dst = td_val_buf.data() + wp_idx(tm, ti);
            Real* fg_dst = fg_val_buf.data() + wp_idx(tm, ti);
            Real* sf_dst = saf_val_buf.data() + wp_idx(tm, ti);
            Real* xp_dst = xp_wp_buf.data() + wp_idx(tm, ti);
            Real* tp_dst = tpt_wp_buf.data() + wp_idx(tm, ti);
            auto eval_wp = [&](int32_t sd_n, int32_t to_idx) -> double {
                if (sd_n > SD_MAX) return eval_extreme_sd_tail(sd_n, t_sec, double(wp_tm[(N_SD-1)*N_TO + to_idx]));
                if (sd_n < -SD_MAX) return eval_extreme_sd_tail(sd_n, t_sec, double(wp_tm[to_idx]));
                return double(wp_tm[(sd_n+SD_MAX)*N_TO + to_idx]);
            };
            Real fk_opp[N_SDTO] = {};
            if (ti == 0) {
                for (int32_t s = 0; s < N_SD; ++s) {
                    Real v = Real((s - SD_MAX > 0) ? 1.0 : ((s - SD_MAX < 0) ? 0.0 : ot_wp[tm]));
                    for (int32_t to = 0; to < N_TO; ++to) fk_opp[s * N_TO + to] = v;
                }
            } else {
                auto tiw = tsec_to_ti_weights(std::max(0, t_sec - 5), dt_mode, ti_max);
                for (int32_t r = 0; r < tiw.n; ++r)
                    for (int32_t k = 0; k < saf_fk_m1.n; ++k)
                        axpy_flip_from_ring(fk_opp, tiw.ti[r], opp, fm.sm.st_1st10[saf_fk_m1.iy[k]], Real(tiw.w[r] * saf_fk_m1.w[k]));
            }
            for (int32_t s = 0; s < N_SD; ++s) {
                int32_t sd = s - SD_MAX, sd_td = sd + 6, sd_sf = sd - 2;
                for (int32_t to = 0; to < N_TO; ++to) {
                    int32_t u = s * N_TO + to;
                    fg_dst[u] = Real(eval_wp(sd + 3, to));
                    sf_dst[u] = Real((ti == 0) ? ((sd_sf > 0) ? 1.0 : ((sd_sf < 0) ? 0.0 : ot_wp[tm]))
                              : (sd_sf > SD_MAX) ? eval_extreme_sd_tail(sd_sf, t_sec, double(fk_opp[(N_SD-1)*N_TO + to]))
                              : (sd_sf < -SD_MAX) ? eval_extreme_sd_tail(sd_sf, t_sec, double(fk_opp[to]))
                              : double(fk_opp[(sd_sf+SD_MAX)*N_TO + to]));
                    if (ti == 0 && (sd_td > 0 || sd_td < -2)) {
                        Real v0 = Real((sd_td > 0) ? 1.0 : 0.0);
                        xp_dst[u] = tp_dst[u] = td_dst[u] = v0;
                    } else {
                        double vx = inp->pat_probs[0]*eval_wp(sd_td+1, to) + inp->pat_probs[1]*eval_wp(sd_td, to) + inp->pat_probs[2]*eval_wp(sd_td-2, to);
                        double vt = inp->tpt_probs[0]*eval_wp(sd_td+2, to) + inp->tpt_probs[1]*eval_wp(sd_td, to) + inp->tpt_probs[2]*eval_wp(sd_td-2, to);
                        xp_dst[u] = Real(vx); tp_dst[u] = Real(vt); td_dst[u] = Real(std::max(vx, vt));
                        if (mc_cap && tm == 0) mc_cap->pat_choice[size_t(ti) * N_SDTO + u] = (vt > vx) ? 1 : 0;
                    }
                }
            }
        }
        for (int32_t tm = 0; tm < 2; ++tm)
            flip_row_sdto(td_val_buf.data() + wp_idx(1 - tm, ti), p6_val_buf.data() + wp_idx(tm, ti));
    };

    double global_max_exploit = 0.0;
    int64_t n_mode1_solved = 0;
    int64_t kl_triv=0, kl_domc=0, kl_domv=0, kl_pure=0, kl_ftrl=0, kl_fw=0;

    // 4. Backward Time Loop
    for (int32_t ti = 0; ti <= ti_max; ++ti) {
        const int32_t t_sec = ti_to_tsec(ti, dt_mode);
        if (ti == 0) {
            for (int32_t tm = 0; tm < 2; ++tm) {
                for (int32_t tile = 0; tile < N_TILES; ++tile) {
                    Real* vs = get_tile(0, tm, 0, tile);
                    Real* vr = get_tile(0, tm, 1, tile);
                    Real init_row[BLOCK_U] = {};
                    int32_t s_cnt = std::min(SD_PER_TILE, N_SD - tile * SD_PER_TILE);
                    for (int32_t si = 0; si < s_cnt; ++si) {
                        int32_t sd = (tile * SD_PER_TILE + si) - SD_MAX;
                        Real v = Real((sd > 0) ? 1.0 : ((sd < 0) ? 0.0 : ot_wp[tm]));
                        for (int32_t to = 0; to < N_TO; ++to) init_row[si * N_TO + to] = v;
                    }
                    for (int32_t st = 0; st < N_ST; ++st) {
                        std::memcpy(vs + size_t(st) * BLOCK_U, init_row, BLOCK_U * sizeof(Real));
                        std::memcpy(vr + size_t(st) * BLOCK_U, init_row, BLOCK_U * sizeof(Real));
                        if (alloc_vro && (is_sym ? (tm == 0) : true))
                            std::memcpy(get_vro_row(0, tm, st, tile), init_row, BLOCK_U * sizeof(Real));
                    }
                }
            }
            compute_w_post_at(0, 0);
            compute_scoring_vals_at(0, 0);
            if (ft_out && ft_out->sd_count > 0) {
                for (int32_t si = 0; si < ft_out->sd_count; ++si) {
                    int32_t sd = std::clamp(ft_out->sd_list[si], -SD_MAX, SD_MAX);
                    int32_t s = sd + SD_MAX;
                    size_t base_to = (size_t(si) * n_t + 0) * N_TO;
                    size_t base_y = base_to * N_YDL;
                    double v0 = (sd > 0) ? 1.0 : ((sd < 0) ? 0.0 : ot_wp[0]);
                    for (int32_t to = 0; to < N_TO; ++to) {
                        int32_t u = s * N_TO + to;
                        if (ft_out->w_post_td)  ft_out->w_post_td[base_to + to]  = double(td_val_buf.data()[wp_idx(0, 0) + u]);
                        if (ft_out->w_post_fg)  ft_out->w_post_fg[base_to + to]  = double(fg_val_buf.data()[wp_idx(0, 0) + u]);
                        if (ft_out->w_post_saf) ft_out->w_post_saf[base_to + to] = double(saf_val_buf.data()[wp_idx(0, 0) + u]);
                        if (ft_out->v_opp_td)   ft_out->v_opp_td[base_to + to]   = double(p6_val_buf.data()[wp_idx(0, 0) + u]);
                        if (ft_out->v_opp_1st10) {
                            for (int32_t iy = 0; iy < N_YDL; ++iy)
                                ft_out->v_opp_1st10[base_y + size_t(to) * N_YDL + iy] = v0;
                        }
                    }
                }
            }
            for (const auto& qs : q_by_ti[0]) {
                int32_t qi = qs.qi; auto& qm = qmeta[qi];
                int32_t u = (qm.sd_c + SD_MAX) * N_TO + qm.ot * 4 + qm.dt;
                double v = double(read_v_pt(0, qm.tm, 0, qm.st, u));
                auto& qo = qm.part[qs.r];
                qo.v_stop = qo.v_run = v; for (int a = 0; a < N_ACT; ++a) qo.q_stop[a] = v;
                qo.xp_wp = double(xp_wp_buf.data()[wp_idx(qm.tm, 0) + u]);
                qo.tpt_wp = double(tpt_wp_buf.data()[wp_idx(qm.tm, 0) + u]);
                qo.pat_choice_wp = std::max(qo.xp_wp, qo.tpt_wp);
                qo.onside_wp = double(onside_wp_buf.data()[wp_idx(qm.tm, 0) + u]);
                qm.done[qs.r] = true;
                finalize_query(qi);
            }
            continue;
        }

        const bool oob_all_stop = (t_sec <= 300);
        const double p_oob_stop_d = oob_all_stop ? 1.0 : inp->oob_stop_rates[1];
        const Real p_oob_stop = Real(p_oob_stop_d), p_oob_run = Real(1.0 - p_oob_stop_d);
        const int32_t cb = get_clock_bucket(t_sec);
        const int32_t t_prev_max = ti_to_tsec(ti - 1, dt_mode);
        const int32_t qr_lo = (t_sec > 360) ? 1 : 2, qr_hi = (t_sec > 360) ? 1 : 3;

        const int32_t ti_p1 = ti - 1, ti_p2 = (ti >= 2) ? (ti - 2) : -1;
        const int32_t dt_cur = t_sec - t_prev_max;
        const int32_t dt_prev = (ti_p2 >= 0) ? (t_prev_max - ti_to_tsec(ti_p2, dt_mode)) : 0;
        const bool ext_dt = (dt_mode != 1 && dt_cur > 1 && ti_p2 >= 0 && dt_prev > 0);

        struct KMap { int32_t n; int32_t tir[2]; double w[2]; bool hit_2mw; bool use_ext; double ext_frac; };
        KMap kmap[ACT_CLK_LEN];
        for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
            if (ext_dt && k < dt_cur) { kmap[k] = {0, {0,0}, {0,0}, false, true, double(dt_cur - k) / double(dt_prev)}; }
            else {
                int32_t ta = std::max(0, std::min(t_prev_max, t_sec - k));
                auto tiw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                kmap[k] = {tiw.n, {tiw.ti[0], tiw.ti[1]}, {tiw.w[0], tiw.w[1]}, (t_sec > 120 && ta <= 120), false, 0.0};
            }
        }
        int32_t uniq_tir[2 * ACT_CLK_LEN]; bool uniq_2mw[2 * ACT_CLK_LEN];
        double w_ag_u[2 * ACT_CLK_LEN][N_AG] = {}, w_all_u[2 * ACT_CLK_LEN][N_CLK_GRP] = {};
        double w_ext_ag[N_AG] = {}, w_ext_all[N_CLK_GRP] = {};
        int32_t n_uniq = 0;
        auto find_u = [&](int32_t tir, bool h2) -> int32_t {
            for (int32_t i = 0; i < n_uniq; ++i) if (uniq_tir[i] == tir && uniq_2mw[i] == h2) return i;
            uniq_tir[n_uniq] = tir; uniq_2mw[n_uniq] = h2; return n_uniq++;
        };
        for (int32_t g = 0; g < N_CLK_GRP; ++g) for (int32_t j = 0; j < clk_nz[g]; ++j) {
            int32_t k = clk_k[g][j]; double wk = clk_w[g][j];
            if (kmap[k].use_ext) { int32_t ui1 = find_u(ti_p1, false); w_all_u[ui1][g] += wk; w_ext_all[g] += wk * kmap[k].ext_frac; }
            else for (int32_t r = 0; r < kmap[k].n; ++r) w_all_u[find_u(kmap[k].tir[r], kmap[k].hit_2mw)][g] += wk * kmap[k].w[r];
        }
        const bool exact_act_clk = (t_sec <= 20);
        for (int32_t ag = 0; ag < N_AG; ++ag) {
            int32_t nz = exact_act_clk ? ag_ex_nz[ag] : ag_nz[ag];
            const int32_t* ks = exact_act_clk ? ag_ex_k[ag] : ag_k[ag];
            const double* ws_p = exact_act_clk ? ag_ex_w[ag] : ag_w[ag];
            for (int32_t j = 0; j < nz; ++j) {
                int32_t k = ks[j]; double wk = ws_p[j];
                if (kmap[k].use_ext) { int32_t ui1 = find_u(ti_p1, false); w_ag_u[ui1][ag] += wk; w_ext_ag[ag] += wk * kmap[k].ext_frac; }
                else for (int32_t r = 0; r < kmap[k].n; ++r) w_ag_u[find_u(kmap[k].tir[r], kmap[k].hit_2mw)][ag] += wk * kmap[k].w[r];
            }
        }
        // Penalty ready-for-play clock restart weights (Rule 4-3-2: only outside Q4 final 5:00 -> t_sec > 300)
        const bool use_pen_clk = (t_sec > 300) && (inp->dead_clk_pen_pmf != nullptr);
        int32_t pen_tir_list[DEAD_CLK_LEN], n_pen_tir = 0;
        double pen_tir_w[3][DEAD_CLK_LEN] = {};
        if (use_pen_clk) {
            for (int32_t pr = 0; pr < 3; ++pr) {
                for (int32_t j = 0; j < pen_nz[pr]; ++j) {
                    int32_t ta = std::max(120, std::min(t_prev_max, t_sec - pen_k[pr][j]));
                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                    for (int32_t r = 0; r < tw.n; ++r) {
                        int32_t slot = -1;
                        for (int32_t i = 0; i < n_pen_tir; ++i) if (pen_tir_list[i] == tw.ti[r]) { slot = i; break; }
                        if (slot < 0) { slot = n_pen_tir; pen_tir_list[n_pen_tir++] = tw.ti[r]; }
                        pen_tir_w[pr][slot] += pen_w[pr][j] * tw.w[r];
                    }
                }
            }
        }
        bool ui_needs_run[2 * ACT_CLK_LEN] = {};
        for (int32_t ui = 0; ui < n_uniq; ++ui) ui_needs_run[ui] = (w_ag_u[ui][2] != 0.0 || w_ag_u[ui][3] != 0.0 || w_ag_u[ui][4] != 0.0);

        const bool kn_2mw = (t_sec > 120 && t_sec - 2 <= 120);
        const int32_t ti_kn = kn_2mw ? 120 : ((t_sec <= 120) ? std::max(0, ti - 2) : ti_p1);

        // Precompute tiny 72-row C10_* + scoring vectors for both teams (persistent ws buffers!)
        auto _ta_sm = clk_now();
        auto tmp_s = [&](int32_t g, int32_t iy) -> Real* { return tmp_s_buf.data() + (size_t(g)*N_YDL+iy)*N_SDTO; };
        auto tmp_as = [&](int32_t g, int32_t iy) -> Real* { return tmp_as_buf.data() + (size_t(g)*N_YDL+iy)*N_SDTO; };
        auto tmp_ar = [&](int32_t g, int32_t iy) -> Real* { return tmp_ar_buf.data() + (size_t(g)*N_YDL+iy)*N_SDTO; };
        for (int32_t tm = 0; tm < n_tm_loop; ++tm) {
            std::memset(tmp_s_buf.data(), 0, tmp_s_buf.n * sizeof(Real));
            std::memset(tmp_as_buf.data(), 0, tmp_as_buf.n * sizeof(Real));
            std::memset(tmp_ar_buf.data(), 0, tmp_ar_buf.n * sizeof(Real));
            #pragma omp parallel for schedule(static)
            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                int32_t st10 = fm.sm.st_1st10[iy];
                for (int32_t ui = 0; ui < n_uniq; ++ui) {
                    int32_t tir = uniq_tir[ui]; bool h2 = uniq_2mw[ui];
                    for (int32_t tile = 0; tile < N_TILES; ++tile) {
                        int32_t u0 = tile * BLOCK_U, tlen = tile_len(tile);
                        const Real* ss = get_tile(tir, tm, 0, tile) + size_t(st10) * BLOCK_U;
                        const Real* sr = h2 ? ss : (get_tile(tir, tm, 1, tile) + size_t(st10) * BLOCK_U);
                        for (int32_t g = 0; g < N_CLK_GRP; ++g) { double wg = w_all_u[ui][g]; if (wg != 0.0) axpy_n(tmp_s(g, iy)+u0, ss, Real(wg), tlen); }
                        for (int32_t ag = 0; ag < N_AG; ++ag) {
                            double wg = w_ag_u[ui][ag]; if (wg == 0.0) continue;
                            axpy_n(tmp_as(ag, iy)+u0, ss, Real(wg), tlen);
                            int32_t rg = ag_to_run_idx(ag); if (rg >= 0) axpy_n(tmp_ar(rg, iy)+u0, sr, Real(wg), tlen);
                        }
                    }
                }
                if (ext_dt) {
                    for (int32_t tile = 0; tile < N_TILES; ++tile) {
                        int32_t u0 = tile * BLOCK_U, tlen = tile_len(tile);
                        const Real* p1s = get_tile(ti_p1, tm, 0, tile) + size_t(st10) * BLOCK_U;
                        const Real* p2s = get_tile(ti_p2, tm, 0, tile) + size_t(st10) * BLOCK_U;
                        const Real* p1r = get_tile(ti_p1, tm, 1, tile) + size_t(st10) * BLOCK_U;
                        const Real* p2r = get_tile(ti_p2, tm, 1, tile) + size_t(st10) * BLOCK_U;
                        for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                            double we = w_ext_all[g]; if (we == 0.0) continue;
                            Real* dst = tmp_s(g, iy) + u0;
                            for (int32_t j = 0; j < tlen; ++j)
                                dst[j] = Real(std::clamp(double(dst[j]) + we*std::clamp(double(p1s[j]-p2s[j]), -0.02, 0.02), 0.0, 1.0));
                        }
                        for (int32_t ag = 0; ag < N_AG; ++ag) {
                            double we = w_ext_ag[ag]; if (we == 0.0) continue;
                            int32_t rg = ag_to_run_idx(ag);
                            Real* das = tmp_as(ag, iy) + u0;
                            Real* dar = (rg >= 0) ? (tmp_ar(rg, iy) + u0) : nullptr;
                            for (int32_t j = 0; j < tlen; ++j) {
                                das[j] = Real(std::clamp(double(das[j]) + we*std::clamp(double(p1s[j]-p2s[j]), -0.02, 0.02), 0.0, 1.0));
                                if (dar) dar[j] = Real(std::clamp(double(dar[j]) + we*std::clamp(double(p1r[j]-p2r[j]), -0.02, 0.02), 0.0, 1.0));
                            }
                        }
                    }
                }
                Real flp[N_SDTO];
                for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                    const Real* src = tmp_s(g, iy);
                    flip_row_sdto(src, flp);
                    for (int32_t tile = 0; tile < N_TILES; ++tile) {
                        int32_t tl = tile_len(tile);
                        std::memcpy(C10_stop.data()   + ((size_t(tm)*N_TILES+tile)*N_CLK_GRP+g)*y10_tile_stride + size_t(iy)*BLOCK_U, src+tile*BLOCK_U, tl*sizeof(Real));
                        std::memcpy(C10_stop_f.data() + ((size_t(tm)*N_TILES+tile)*N_CLK_GRP+g)*y10_tile_stride + size_t(iy)*BLOCK_U, flp+tile*BLOCK_U, tl*sizeof(Real));
                    }
                }
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    const Real* src = tmp_as(ag, iy);
                    flip_row_sdto(src, flp);
                    for (int32_t tile = 0; tile < N_TILES; ++tile) {
                        int32_t tl = tile_len(tile);
                        std::memcpy(C10_ag_stop.data()   + ((size_t(tm)*N_TILES+tile)*N_AG+ag)*y10_tile_stride + size_t(iy)*BLOCK_U, src+tile*BLOCK_U, tl*sizeof(Real));
                        std::memcpy(C10_ag_stop_f.data() + ((size_t(tm)*N_TILES+tile)*N_AG+ag)*y10_tile_stride + size_t(iy)*BLOCK_U, flp+tile*BLOCK_U, tl*sizeof(Real));
                    }
                }
                for (int32_t rg = 0; rg < N_AG_RUN; ++rg) {
                    const Real* src = tmp_ar(rg, iy);
                    for (int32_t tile = 0; tile < N_TILES; ++tile)
                        std::memcpy(C10_ag_run.data() + ((size_t(tm)*N_TILES+tile)*N_AG_RUN+rg)*y10_tile_stride + size_t(iy)*BLOCK_U, src+tile*BLOCK_U, tile_len(tile)*sizeof(Real));
                }
            }
            for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                Real* dtd = C_td_v.data()+(size_t(tm)*N_CLK_GRP+g)*N_SDTO;
                Real* dfg = C_fg_v.data()+(size_t(tm)*N_CLK_GRP+g)*N_SDTO;
                Real* dsf = C_sf_v.data()+(size_t(tm)*N_CLK_GRP+g)*N_SDTO;
                Real* dp6 = C_p6_v.data()+(size_t(tm)*N_CLK_GRP+g)*N_SDTO;
                std::memset(dtd,0,N_SDTO*sizeof(Real)); std::memset(dfg,0,N_SDTO*sizeof(Real));
                std::memset(dsf,0,N_SDTO*sizeof(Real)); std::memset(dp6,0,N_SDTO*sizeof(Real));
                for (int32_t ui = 0; ui < n_uniq; ++ui) {
                    double wg = w_all_u[ui][g]; if (wg == 0.0) continue;
                    size_t off = wp_idx(tm, uniq_tir[ui]);
                    axpy_sdto(dtd, td_val_buf.data()+off, Real(wg));
                    axpy_sdto(dfg, fg_val_buf.data()+off, Real(wg));
                    axpy_sdto(dsf, saf_val_buf.data()+off, Real(wg));
                    axpy_sdto(dp6, p6_val_buf.data()+off, Real(wg));
                }
            }
            for (int32_t ag = 0; ag < N_AG; ++ag) {
                Real* dtd = C_td_ag.data()+(size_t(tm)*N_AG+ag)*N_SDTO;
                Real* dsf = C_sf_ag.data()+(size_t(tm)*N_AG+ag)*N_SDTO;
                std::memset(dtd,0,N_SDTO*sizeof(Real)); std::memset(dsf,0,N_SDTO*sizeof(Real));
                for (int32_t ui = 0; ui < n_uniq; ++ui) {
                    double wg = w_ag_u[ui][ag]; if (wg == 0.0) continue;
                    size_t off = wp_idx(tm, uniq_tir[ui]);
                    axpy_sdto(dtd, td_val_buf.data()+off, Real(wg));
                    axpy_sdto(dsf, saf_val_buf.data()+off, Real(wg));
                }
            }
        }
        tp_A += clk_ms(_ta_sm, clk_now());

        // Step B: yardline-only expected values (laid out [tm][tile][iy][j])
        auto _tb0 = clk_now();
        for (int32_t tm = 0; tm < n_tm_loop; ++tm) {
            int32_t opp_b = is_sym ? 0 : (1 - tm);
            #pragma omp parallel for schedule(static)
            for (int32_t tile = 0; tile < N_TILES; ++tile) {
                int32_t u0 = tile * BLOCK_U, tl = tile_len(tile);
                const Real* c10s = C10_stop.data() + (size_t(tm)*N_TILES+tile)*N_CLK_GRP*y10_tile_stride;
                const Real* c10f = C10_stop_f.data() + (size_t(opp_b)*N_TILES+tile)*N_CLK_GRP*y10_tile_stride;
                for (int32_t iy = 0; iy < N_YDL; ++iy) {
                    auto call_b = [&](const CompactCSR& csr, int32_t cg, const Real* sfv, const Real* p6v, Real* dst) {
                        eval_compact_tile<Real>(csr.typed_data<Real>(), csr.offset[iy], csr.offset[iy+1], 0, tl, BLOCK_U,
                                                true, Real(1), Real(0), nullptr, nullptr, c10s+cg*y10_tile_stride, nullptr,
                                                c10f+cg*y10_tile_stride, nullptr, sfv ? (sfv+u0) : nullptr, p6v ? (p6v+u0) : nullptr, nullptr, dst);
                    };
                    size_t dst_off = (size_t(tm)*N_TILES+tile)*y10_tile_stride + size_t(iy)*BLOCK_U;
                    call_b(fm.dpi_iy_csr, CG_PAS_BASE+1, nullptr, nullptr, E_dpi.data()+dst_off);
                    call_b(fm.int_iy_csr, CG_PAS_BASE+8, nullptr, nullptr, E_int.data()+dst_off);
                    call_b(fm.fum_iy_csr[0], CG_RUN_BASE+3, nullptr, C_p6_v.data()+(size_t(tm)*N_CLK_GRP+CG_RUN_BASE+3)*N_SDTO,
                           E_fum.data()+((size_t(tm)*2+0)*N_TILES+tile)*y10_tile_stride + size_t(iy)*BLOCK_U);
                    call_b(fm.fum_iy_csr[1], CG_PAS_BASE+9, nullptr, C_p6_v.data()+(size_t(tm)*N_CLK_GRP+CG_PAS_BASE+9)*N_SDTO,
                           E_fum.data()+((size_t(tm)*2+1)*N_TILES+tile)*y10_tile_stride + size_t(iy)*BLOCK_U);
                    call_b(fm.fg_blk_iy_csr, CG_FG, nullptr, C_p6_v.data()+(size_t(tm)*N_CLK_GRP+CG_FG)*N_SDTO, E_fg_blk.data()+dst_off);
                    call_b(fm.punt_iy_csr, CG_PUNT, C_sf_v.data()+(size_t(tm)*N_CLK_GRP+CG_PUNT)*N_SDTO,
                           C_p6_v.data()+(size_t(tm)*N_CLK_GRP+CG_PUNT)*N_SDTO, E_punt_live.data()+dst_off);
                }
            }
        }
        tp_B += clk_ms(_tb0, clk_now());

        // Precompute Step 4B hoisted interpolation & deduplicated tir weights ONCE per ti!
        const int32_t off_delay = std::max(0, cfg->off_to_delay);
        const int32_t def_delay = std::max(0, cfg->def_to_delay);
        const bool use_runoff = (cfg->enable_10s_runoff != 0 && t_sec <= 60);
        const int32_t t_bl = (t_sec > 120 && t_sec - 38 <= 120) ? 120 : std::max(0, t_sec - 38);
        const TiInterp tiw_bl = tsec_to_ti_weights(t_bl, dt_mode, ti);
        const bool oto_2mw = (t_sec > 120 && t_sec - off_delay <= 120);
        const int32_t t_oto = oto_2mw ? 120 : std::max(0, t_sec - off_delay);
        const TiInterp tiw_oto = tsec_to_ti_weights(t_oto, dt_mode, ti);
        const bool dto_2mw = (t_sec > 120 && t_sec - def_delay <= 120);
        const int32_t t_dto = dto_2mw ? 120 : std::max(0, t_sec - def_delay);
        const TiInterp tiw_dto = tsec_to_ti_weights(t_dto, dt_mode, ti);

        // Deduplicated dead-clock weights by unique `tir` (cuts 38 DRAM reads -> ~10 using mass/mean-preserving 4s knots!)
        // For runoff (t_sec <= 60 only), keep k-level map (or 2s knots? exact k-level!).
        // 2MW stop rule (t_sec > 120 && t_sec - k <= 120 -> ta = 120) is ALWAYS applied BEFORE knot binning (0.00e+00 exact!).
        int32_t dc_tir_list[DEAD_CLK_LEN], n_dc_tir = 0;
        Real dc_tir_w[4][3][DEAD_CLK_LEN] = {};
        // For runoff (t_sec <= 60 only), keep k-level map up to 64 (since ta_lo can round down to 0)
        constexpr int32_t MAX_RO_K = 64;
        int32_t dc_k_list[MAX_RO_K], n_dc_k = 0, k_ta_arr[MAX_RO_K];
        Real dc_wk_map[4][3][MAX_RO_K] = {};
        TiInterp k_tiw_arr[MAX_RO_K], k_tiw_ro_arr[MAX_RO_K];
        bool k_used[MAX_RO_K] = {};
        for (int32_t qr = qr_lo; qr <= qr_hi; ++qr) {
            for (int32_t tm_m = 0; tm_m < 3; ++tm_m) {
                const double* dpmf = inp->dead_clk_pmf + ((tm_m * 4 + qr) * 5 + cb) * DEAD_CLK_LEN;
                double dsum = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) dsum += std::max(0.0, dpmf[k]);
                double inv = (dsum > 0.0) ? (1.0 / dsum) : 1.0;
                for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                    double wk = std::max(0.0, dpmf[k]) * inv; if (wk <= 1e-12) continue;
                    int32_t ta = (t_sec > 120 && t_sec - k <= 120) ? 120 : std::max(0, t_sec - k);
                    if (!use_runoff) {
                        // Mass & mean preserving knot projection (6s grid-aligned above 360s, 8s in 0..360s; leaves ta==120 & ta==0 exact!)
                        auto add_ta = [&](int32_t tx, double wx) {
                            if (wx <= 0.0) return;
                            auto tw = tsec_to_ti_weights(tx, dt_mode, ti);
                            for (int32_t r = 0; r < tw.n; ++r) {
                                int32_t slot = -1;
                                for (int32_t i = 0; i < n_dc_tir; ++i) if (dc_tir_list[i] == tw.ti[r]) { slot = i; break; }
                                if (slot < 0) { slot = n_dc_tir; dc_tir_list[n_dc_tir++] = tw.ti[r]; }
                                dc_tir_w[qr][tm_m][slot] += Real(wx * tw.w[r]);
                            }
                        };
                        if (ta > 360) {
                            int32_t off = ta - 360;
                            int32_t rem = off % 6;
                            if (rem != 0) {
                                int32_t ta_lo = 360 + (off - rem);
                                int32_t ta_hi = std::min(t_prev_max, ta_lo + 6);
                                double frac = (ta_hi > ta_lo) ? (double(ta - ta_lo) / double(ta_hi - ta_lo)) : 0.0;
                                add_ta(ta_lo, wk * (1.0 - frac));
                                add_ta(ta_hi, wk * frac);
                            } else {
                                add_ta(ta, wk);
                            }
                        } else if (ta > 120) {
                            int32_t ta_lo = 120 + ((ta - 120) & ~7);
                            int32_t ta_hi = std::min(t_prev_max, ta_lo + 8);
                            if (ta_hi > 360) ta_hi = 360;
                            double frac = (ta_hi > ta_lo) ? (double(ta - ta_lo) / double(ta_hi - ta_lo)) : 0.0;
                            if (t_sec > 120 && ta_lo < 120) ta_lo = 120;
                            add_ta(ta_lo, wk * (1.0 - frac));
                            add_ta(ta_hi, wk * frac);
                        } else {
                            // Exact 1s dead-clock resolution for ALL t_sec <= 120 (eliminates 8s-binning kneel-FG sawtooth!)
                            add_ta(ta, wk);
                        }
                    } else {
                        // Exact 1s dead-clock PMF steps inside t_sec <= 60 runoff (NO 8s knot projection onto ta=0!)
                        int32_t ke = t_sec - ta;
                        if (ke >= 0 && ke < MAX_RO_K) { dc_wk_map[qr][tm_m][ke] += Real(wk); k_used[ke] = true; }
                    }
                }
            }
        }
        if (use_runoff) {
            for (int k = 0; k < MAX_RO_K; ++k) if (k_used[k]) {
                dc_k_list[n_dc_k++] = k;
                k_ta_arr[k] = std::max(0, t_sec - k);
                k_tiw_arr[k] = tsec_to_ti_weights(k_ta_arr[k], dt_mode, ti);
                k_tiw_ro_arr[k] = tsec_to_ti_weights(std::max(0, k_ta_arr[k] - 10), dt_mode, ti);
            }
        }
        // Deduplicated spike weights by (tir, dst_flag)!
        int32_t sp_u_tir[DEAD_CLK_LEN], sp_u_flag[DEAD_CLK_LEN], n_sp_u = 0; Real sp_u_w[DEAD_CLK_LEN] = {};
        for (int32_t j = 0; j < sp_nz; ++j) {
            int32_t k = sp_k[j]; bool h2 = (t_sec > 120 && t_sec - k <= 120);
            int32_t ta = h2 ? 120 : std::max(0, t_sec - k);
            int32_t flg = (h2 || ta == 0) ? 0 : 1;
            auto tw = tsec_to_ti_weights(ta, dt_mode, ti);
            for (int32_t r = 0; r < tw.n; ++r) {
                int32_t slot = -1;
                for (int32_t i = 0; i < n_sp_u; ++i) if (sp_u_tir[i] == tw.ti[r] && sp_u_flag[i] == flg) { slot = i; break; }
                if (slot < 0) { slot = n_sp_u; sp_u_tir[n_sp_u] = tw.ti[r]; sp_u_flag[n_sp_u] = flg; ++n_sp_u; }
                sp_u_w[slot] += Real(sp_w[j] * tw.w[r]);
            }
        }

        // ====================================================================
        // TILE-OUTER FUSED LOOP: Step A (6.50 MB L3!) -> Step 4A (522 GB/s!)
        // ====================================================================
        double ti_max_exp = 0.0;
        int64_t ti_m1_cnt = 0;
        const bool need_q_here = !q_by_ti[ti].empty();

        for (int32_t tile = 0; tile < N_TILES; ++tile) {
            const int32_t u0 = tile * BLOCK_U;
            const int32_t tlen = tile_len(tile);
            const int32_t u1 = u0 + tlen;
            int32_t n_sub = 0, sj0[2], slen[2], sqr[2];
            if (t_sec > 360) { sj0[0] = 0; slen[0] = tlen; sqr[0] = 1; n_sub = 1; }
            else {
                if (u0 < SD_POS_U) { sj0[n_sub] = 0; slen[n_sub] = std::min(u1, SD_POS_U) - u0; sqr[n_sub] = 3; ++n_sub; }
                if (u1 > SD_POS_U) { int32_t lo = std::max(u0, SD_POS_U); sj0[n_sub] = lo - u0; slen[n_sub] = u1 - lo; sqr[n_sub] = 2; ++n_sub; }
            }

            for (int32_t tm = 0; tm < n_tm_loop; ++tm) {
                int32_t tm_b = is_sym ? 0 : tm, opp_b = is_sym ? 0 : (1 - tm);

                // STEP A (tile-contiguous, single-tile L3-resident, linear cache-friendly stream!)
                auto _ta0 = clk_now();
                Real* cs_tile = C_stop_tile.data();
                Real* cr_tile = C_run_tile.data();
                Real* cpen_po = C_pen_po_tile.data();
                Real* cpen_pd = C_pen_pd_tile.data();
                Real* cpen_acc = C_pen_acc_tile.data();
                const Real* u_tiles_s[2 * ACT_CLK_LEN];
                const Real* u_tiles_r[2 * ACT_CLK_LEN];
                const Real* pen_tiles[2 * ACT_CLK_LEN];
                for (int32_t ui = 0; ui < n_uniq; ++ui) {
                    u_tiles_s[ui] = get_tile(uniq_tir[ui], tm, 0, tile);
                    u_tiles_r[ui] = uniq_2mw[ui] ? u_tiles_s[ui] : get_tile(uniq_tir[ui], tm, 1, tile);
                }
                if (use_pen_clk) {
                    for (int32_t pi = 0; pi < n_pen_tir; ++pi)
                        pen_tiles[pi] = get_tile(pen_tir_list[pi], tm, 0, tile);
                }
                #pragma omp parallel for schedule(static)
                for (int32_t st = 0; st < N_ST; ++st) {
                    Real acc_s[N_AG][BLOCK_U] = {};
                    Real acc_r[N_AG_RUN][BLOCK_U] = {};
                    const size_t roff = size_t(st) * BLOCK_U;
                    for (int32_t ui = 0; ui < n_uniq; ++ui) {
                        const Real* src_s = u_tiles_s[ui] + roff;
                        Real w0 = Real(w_ag_u[ui][0]), w1 = Real(w_ag_u[ui][1]);
                        Real w2 = Real(w_ag_u[ui][2]), w3 = Real(w_ag_u[ui][3]), w4 = Real(w_ag_u[ui][4]);
                        if (w0 != Real(0)) axpy_n(acc_s[0], src_s, w0, tlen);
                        if (w1 != Real(0)) axpy_n(acc_s[1], src_s, w1, tlen);
                        if (ui_needs_run[ui]) {
                            const Real* src_r = u_tiles_r[ui] + roff;
                            if (w2 != Real(0)) { axpy_n(acc_s[2], src_s, w2, tlen); axpy_n(acc_r[0], src_r, w2, tlen); }
                            if (w3 != Real(0)) { axpy_n(acc_s[3], src_s, w3, tlen); axpy_n(acc_r[1], src_r, w3, tlen); }
                            if (w4 != Real(0)) { axpy_n(acc_s[4], src_s, w4, tlen); axpy_n(acc_r[2], src_r, w4, tlen); }
                        }
                    }
                    if (ext_dt) {
                        const Real* p1s = get_tile(ti_p1, tm, 0, tile) + roff;
                        const Real* p2s = get_tile(ti_p2, tm, 0, tile) + roff;
                        const Real* p1r = get_tile(ti_p1, tm, 1, tile) + roff;
                        const Real* p2r = get_tile(ti_p2, tm, 1, tile) + roff;
                        for (int32_t ag = 0; ag < N_AG; ++ag) {
                            double we = w_ext_ag[ag]; if (we == 0.0) continue;
                            int32_t rg = ag_to_run_idx(ag);
                            for (int32_t j = 0; j < tlen; ++j) {
                                acc_s[ag][j] = Real(std::clamp(double(acc_s[ag][j]) + we*std::clamp(double(p1s[j]-p2s[j]), -0.02, 0.02), 0.0, 1.0));
                                if (rg >= 0) acc_r[rg][j] = Real(std::clamp(double(acc_r[rg][j]) + we*std::clamp(double(p1r[j]-p2r[j]), -0.02, 0.02), 0.0, 1.0));
                            }
                        }
                    }
                    for (int32_t ag = 0; ag < N_AG; ++ag) std::memcpy(cs_tile + size_t(ag)*tile_stride + roff, acc_s[ag], tlen*sizeof(Real));
                    for (int32_t rg = 0; rg < N_AG_RUN; ++rg) std::memcpy(cr_tile + size_t(rg)*tile_stride + roff, acc_r[rg], tlen*sizeof(Real));
                    if (use_pen_clk) {
                        Real ppo[BLOCK_U] = {}, ppd[BLOCK_U] = {}, pacc[BLOCK_U] = {};
                        for (int32_t pi = 0; pi < n_pen_tir; ++pi) {
                            const Real* sp = pen_tiles[pi] + roff;
                            if (pen_tir_w[0][pi] > 0.0) axpy_n(ppo, sp, Real(pen_tir_w[0][pi]), tlen);
                            if (pen_tir_w[1][pi] > 0.0) axpy_n(ppd, sp, Real(pen_tir_w[1][pi]), tlen);
                            if (pen_tir_w[2][pi] > 0.0) axpy_n(pacc, sp, Real(pen_tir_w[2][pi]), tlen);
                        }
                        std::memcpy(cpen_po + roff, ppo, tlen*sizeof(Real));
                        std::memcpy(cpen_pd + roff, ppd, tlen*sizeof(Real));
                        std::memcpy(cpen_acc + roff, pacc, tlen*sizeof(Real));
                    }
                }
                auto _t4a0 = clk_now();
                tp_A += clk_ms(_ta0, _t4a0);

                // Shared tile pointers for tiny 72-row C10 and Step B buffers
                const Real* c10_ags = C10_ag_stop.data() + (size_t(tm_b)*N_TILES+tile)*N_AG*y10_tile_stride;
                const Real* c10_agr = C10_ag_run.data() + (size_t(tm_b)*N_TILES+tile)*N_AG_RUN*y10_tile_stride;
                const Real* c10_agf = C10_ag_stop_f.data() + (size_t(opp_b)*N_TILES+tile)*N_AG*y10_tile_stride;
                const Real* c10_fo_all = C10_stop_f.data() + (size_t(opp_b)*N_TILES+tile)*N_CLK_GRP*y10_tile_stride;
                const Real* ctd_all = C_td_v.data() + size_t(tm_b)*N_CLK_GRP*N_SDTO;
                const Real* cfg_all = C_fg_v.data() + size_t(tm_b)*N_CLK_GRP*N_SDTO;
                const Real* cp6_all = C_p6_v.data() + size_t(tm_b)*N_CLK_GRP*N_SDTO;
                const Real* ctd_ag_tm = C_td_ag.data() + size_t(tm_b)*N_AG*N_SDTO;
                const Real* csf_ag_tm = C_sf_ag.data() + size_t(tm_b)*N_AG*N_SDTO;
                const Real* e_dpi_tile = E_dpi.data() + (size_t(tm_b)*N_TILES+tile)*y10_tile_stride;
                const Real* e_int_tile = E_int.data() + (size_t(tm_b)*N_TILES+tile)*y10_tile_stride;
                const Real* e_rfum_tile = E_fum.data() + ((size_t(tm_b)*2+0)*N_TILES+tile)*y10_tile_stride;
                const Real* e_pfum_tile = E_fum.data() + ((size_t(tm_b)*2+1)*N_TILES+tile)*y10_tile_stride;
                const Real* e_fgb_tile = E_fg_blk.data() + (size_t(tm_b)*N_TILES+tile)*y10_tile_stride;
                const Real* e_ptl_tile = E_punt_live.data() + (size_t(tm_b)*N_TILES+tile)*y10_tile_stride;
                const Real* kn_run_tile = get_tile(ti_kn, tm_b, kn_2mw ? 0 : 1, tile);
                const Real* kn_stp_tile = get_tile(ti_kn, tm_b, 0, tile);
                Real* v_stop_out = get_tile(ti, tm, 0, tile);

                // STEP 4A (runs ENTIRELY in 16 MB L3 at 522 GB/s!)
                auto eval_specials = [&](int32_t st, int32_t j0, int32_t len, bool legal[N_ACT], Real* q_fg, Real* q_pt, Real* q_kn) {
                    int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                    Real e_po[BLOCK_U] = {}, e_pd[BLOCK_U] = {};
                    int32_t e_o = apply_half_the_distance(ydl, -5), yo = std::clamp(ydl - e_o, 1, 99);
                    auto mo = fm.sm.map(yo, dn, std::min(yo, std::min(20, tg + (-e_o))));
                    for (int k = 0; k < mo.n; ++k) axpy_n(e_po, cs_tile + size_t(mo.st[k])*BLOCK_U + j0, Real(mo.w[k]), len);
                    int32_t e_d = apply_half_the_distance(ydl, 5), yd = std::max(1, ydl - e_d);
                    if (e_d >= tg) { auto md = fm.sm.map_1st10(yd); for (int k = 0; k < md.n; ++k) axpy_n(e_pd, c10_ags + size_t(md.iy[k])*BLOCK_U + j0, Real(md.w[k]), len); }
                    else { auto md = fm.sm.map(yd, dn, std::min(yd, std::max(1, tg - e_d))); for (int k = 0; k < md.n; ++k) axpy_n(e_pd, cs_tile + size_t(md.st[k])*BLOCK_U + j0, Real(md.w[k]), len); }

                    if (legal[2]) {
                        Real p_po = Real(inp->fg_pen_rates[0]), p_pd = Real(inp->fg_pen_rates[1]), p_lv = Real(std::max(0.0, 1.0 - inp->fg_pen_rates[0] - inp->fg_pen_rates[1]));
                        double mk_d = fm.fg_make_adj[tm][iy], ms_d = 1.0 - mk_d;
                        double bk_d = std::clamp(inp->fg_blk_rate[iy], 0.0, 1.0) * ms_d, nb_d = ms_d - bk_d;
                        auto mm = fm.sm.map_1st10(inp->fg_miss_opp_ydl[iy]);
                        Real e_nb[BLOCK_U] = {};
                        const Real* c1f_fg = c10_fo_all + CG_FG * y10_tile_stride;
                        for (int k = 0; k < mm.n; ++k) axpy_n(e_nb, c1f_fg + size_t(mm.iy[k])*BLOCK_U + j0, Real(mm.w[k]), len);
                        const Real* e_bk = e_fgb_tile + size_t(iy)*BLOCK_U + j0;
                        const Real* fg_mk = cfg_all + CG_FG*N_SDTO + u0 + j0;
                        Real p_mk = Real(mk_d), p_nb = Real(nb_d), p_bk = Real(bk_d);
                        for (int32_t j = 0; j < len; ++j) q_fg[j] = p_po*e_po[j] + p_pd*e_pd[j] + p_lv*(p_mk*fg_mk[j] + p_nb*e_nb[j] + p_bk*e_bk[j]);
                    }
                    {
                        double po_d = std::clamp(inp->punt_p_pen_off[iy], 0.0, 0.25), pd_d = std::clamp(inp->punt_p_pen_def[iy], 0.0, 0.25);
                        Real p_po = Real(po_d), p_pd = Real(pd_d), p_lv = Real(std::max(0.0, 1.0 - po_d - pd_d));
                        const Real* e_pl = e_ptl_tile + size_t(iy)*BLOCK_U + j0;
                        for (int32_t j = 0; j < len; ++j) q_pt[j] = p_po*e_po[j] + p_pd*e_pd[j] + p_lv*e_pl[j];
                    }
                    if (legal[4]) {
                        std::memset(q_kn, 0, len * sizeof(Real));
                        for (int32_t i = fm.kneel_csr.offset[st]; i < fm.kneel_csr.offset[st+1]; ++i) {
                            const auto& e = fm.kneel_csr.data[i];
                            if (e.kind == 4) axpy_n(q_kn, kn_run_tile + size_t(e.dst)*BLOCK_U + j0, Real(e.prob), len);
                            else if (e.kind == 5) axpy_n(q_kn, kn_run_tile + size_t(fm.sm.st_1st10[e.dst])*BLOCK_U + j0, Real(e.prob), len);
                            else if (e.kind == 3) {
                                const Real* c1f_k = kn_2mw ? (c10_agf + size_t(e.dst)*BLOCK_U + j0)
                                                           : (c10_fo_all + CG_KNEEL*y10_tile_stride + size_t(e.dst)*BLOCK_U + j0);
                                axpy_n(q_kn, c1f_k, Real(e.prob), len);
                            } else if (e.kind == 0) axpy_n(q_kn, kn_stp_tile + size_t(e.dst)*BLOCK_U + j0, Real(e.prob), len);
                        }
                    }
                };

                // Exact post-penalty-state clock-restart delta matching MergedActionCSR (AG_ZERO / AG_EXT / AG_SHORT)
                auto pen_delta_tile = [&](const CompactCSR& csr, int32_t st_p, int32_t ag_orig, const Real* cpen_buf, int32_t j0_p, int32_t rlen_p, Real wt_p, Real* dst_p) {
                    if (wt_p <= Real(0)) return;
                    const Real* cs_orig_base = cs_tile + size_t(ag_orig) * tile_stride;
                    for (int32_t i = csr.offset[st_p]; i < csr.offset[st_p + 1]; ++i) {
                        const auto& e = csr.data[i];
                        int32_t dst_st = -1;
                        if (e.kind == 0) dst_st = e.dst;
                        else if (e.kind == 1) dst_st = fm.sm.st_1st10[e.dst];
                        else continue;
                        const Real* cp_r = cpen_buf + size_t(dst_st) * BLOCK_U + j0_p;
                        const Real* co_r = cs_orig_base + size_t(dst_st) * BLOCK_U + j0_p;
                        Real we = wt_p * Real(e.prob);
                        #pragma omp simd
                        for (int32_t jj = 0; jj < rlen_p; ++jj) dst_p[jj] += we * (cp_r[jj] - co_r[jj]);
                    }
                };
                const bool need_vro_ti = (alloc_vro && t_sec <= 60);
                const Real* slice_ta_zero = (need_vro_ti && t_prev_max > 0) ? get_tile(t_prev_max, tm, 0, tile) : nullptr;
                const Real* slice_ta_ro = (need_vro_ti && t_prev_max > 0) ? get_tile(std::max(0, t_sec - 10), tm, 0, tile) : nullptr;
                auto compute_dp_ro = [&](int32_t st_r, Real* dp_ro_out, bool* has_ro_out) {
                    std::memset(dp_ro_out, 0, tlen * sizeof(Real));
                    for (int32_t j = 0; j < tlen; ++j) has_ro_out[j] = false;
                    if (!need_vro_ti || t_prev_max <= 0 || std::max(0, t_sec - 10) == t_prev_max) return;
                    const int32_t fs_n = st_fs_n[st_r];
                    Real vat[BLOCK_U] = {}, var[BLOCK_U] = {};
                    for (int32_t m = 0; m < fs_n; ++m) {
                        int32_t fst = st_fs_st[st_r][m]; Real fw = Real(st_fs_w[st_r][m]);
                        axpy_n(vat, slice_ta_zero + size_t(fst) * BLOCK_U, fw, tlen);
                        axpy_n(var, slice_ta_ro   + size_t(fst) * BLOCK_U, fw, tlen);
                    }
                    for (int32_t j = 0; j < tlen; ++j) {
                        int32_t u_j = u0 + j;
                        int32_t ot_j = (j & 15) >> 2;
                        int32_t qr_j = (u_j >= SD_POS_U) ? 2 : 3;
                        Real p_ro = Real(inp->p_pre_grid[(qr_j * N_ST + st_r) * 3 + 1]);
                        if (p_ro <= Real(0)) continue;
                        Real vs_j = var[j];
                        if (ot_j > 0) {
                            Real sp_acc = Real(0);
                            for (int32_t m = 0; m < fs_n; ++m)
                                sp_acc += Real(st_fs_w[st_r][m]) * slice_ta_zero[size_t(st_fs_st[st_r][m]) * BLOCK_U + j - 4];
                            if (sp_acc > vs_j) vs_j = sp_acc;
                        }
                        Real vp_j = (vat[j] < vs_j) ? vat[j] : vs_j;
                        dp_ro_out[j] = p_ro * (vp_j - vat[j]);
                        has_ro_out[j] = true;
                    }
                };

                if (!is_nash) {
                    #pragma omp parallel for schedule(static)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                        const bool en_sl = use_slide && ydl >= 2 && ydl <= 15;
                        const bool en_d1 = use_slide && ydl == 1;
                        const bool has_stop1 = en_sl || en_d1;
                        const int32_t stop1_act = en_d1 ? 6 : 5;
                        bool legal[N_ACT] = {true, true, ydl <= 60, true, ydl <= 95, en_sl, en_d1};
                        Real q_fg[BLOCK_U], q_pt[BLOCK_U], q_kn[BLOCK_U], q_run[BLOCK_U], q_pas[BLOCK_U], q_sl[BLOCK_U];
                        eval_specials(st, 0, tlen, legal, q_fg, q_pt, q_kn);
                        const Real* e_ir = e_int_tile + size_t(iy)*BLOCK_U;
                        const Real* e_rfr = e_rfum_tile + size_t(iy)*BLOCK_U;
                        const Real* e_pfr = e_pfum_tile + size_t(iy)*BLOCK_U;
                        const Real* e_dpr = e_dpi_tile + size_t(iy)*BLOCK_U;
                        const Real* c1f_tb0 = c10_fo_all + (CG_PAS_BASE+7)*y10_tile_stride;
                        const Real* rtd_r = ctd_all + ((ydl <= 9) ? (CG_RUN_BASE+2) : CG_RUN_TD_L)*N_SDTO + u0;
                        const Real* ptd_r = ctd_all + ((ydl <= 9) ? (CG_PAS_BASE+2) : CG_PAS_TD_L)*N_SDTO + u0;

                        for (int32_t sb = 0; sb < n_sub; ++sb) {
                            int32_t j0 = sj0[sb], rlen = slen[sb], qr = sqr[sb], ru0 = u0 + j0;
                            auto run_m = [&](const MergedActionCSR& csr, Real* dst) {
                                eval_merged_tile<Real>(csr.typed_data<Real>(), csr.offset[st], csr.offset[st+1],
                                                       j0, rlen, oob_all_stop, p_oob_stop, p_oob_run,
                                                       cs_tile, cr_tile, c10_ags, c10_agr, c10_agf,
                                                       tile_stride, y10_tile_stride, dst, true);
                                const auto& sc = csr.scalars[st];
                                if (sc.w_rtd > 0) axpy_n(dst, rtd_r + j0, Real(sc.w_rtd), rlen);
                                if (sc.w_ptd > 0) axpy_n(dst, ptd_r + j0, Real(sc.w_ptd), rlen);
                                for (int32_t g = 0; g < N_AG; ++g) {
                                    if (sc.w_td_ag[g] > 0) axpy_n(dst, ctd_ag_tm + g*N_SDTO + ru0, Real(sc.w_td_ag[g]), rlen);
                                    if (sc.w_saf_ag[g] > 0) axpy_n(dst, csf_ag_tm + g*N_SDTO + ru0, Real(sc.w_saf_ag[g]), rlen);
                                }
                                if (sc.w_pp6 > 0) axpy_n(dst, cp6_all + (CG_PAS_BASE+6)*N_SDTO + ru0, Real(sc.w_pp6), rlen);
                                if (sc.w_int_tb > 0) for (int k = 0; k < int_tb_m1.n; ++k) axpy_n(dst, c1f_tb0 + size_t(int_tb_m1.iy[k])*BLOCK_U + j0, Real(sc.w_int_tb*int_tb_m1.w[k]), rlen);
                                if (sc.w_int_fld > 0) axpy_n(dst, e_ir + j0, Real(sc.w_int_fld), rlen);
                                if (sc.w_rfum > 0) axpy_n(dst, e_rfr + j0, Real(sc.w_rfum), rlen);
                                if (sc.w_pfum > 0) axpy_n(dst, e_pfr + j0, Real(sc.w_pfum), rlen);
                                if (sc.w_dpi > 0) axpy_n(dst, e_dpr + j0, Real(sc.w_dpi), rlen);
                            };
                            run_m(fm.m0_run_csr[tm_b][qr], q_run + j0);
                            run_m(fm.m0_pas_csr[tm_b][qr], q_pas + j0);
                            if (use_pen_clk) {
                                double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_RUN_BR;
                                const double* pb = fm.p_pas_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_PAS_BR;
                                double p_dpi = inp->pen_dpi_pass_grid[iy];
                                Real dp_pre[BLOCK_U] = {}, dp_r[BLOCK_U] = {}, dp_p[BLOCK_U] = {};
                                pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO,  cpen_po,  j0, rlen, Real(po), dp_pre);
                                pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO,  cpen_pd,  j0, rlen, Real(pd), dp_pre);
                                pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * rb[0]), dp_r);
                                pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * rb[1]), dp_r);
                                pen_delta_tile(fm.pen_off_csr[2], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * pb[0]), dp_p);
                                pen_delta_tile(fm.pen_def_csr[2], st, AG_SHORT, cpen_acc, j0, rlen, Real(pc * pb[1] * (1.0 - p_dpi)), dp_p);
                                for (int32_t jj = 0; jj < rlen; ++jj) {
                                    int32_t j = j0 + jj;
                                    q_run[j] = std::clamp(q_run[j] + dp_pre[jj] + dp_r[jj], Real(0), Real(1));
                                    q_pas[j] = std::clamp(q_pas[j] + dp_pre[jj] + dp_p[jj], Real(0), Real(1));
                                }
                            }
                        }
                        if (has_stop1) {
                            int32_t new_dn = (tg <= ydl-1) ? 1 : ((dn == 4) ? 1 : dn+1); bool flp = (tg > ydl-1 && dn == 4);
                            const Real* sl_sp = flp ? (c10_agf + size_t(AG_SHORT)*y10_tile_stride + size_t(fm.sm.map_1st10(99).iy[0])*BLOCK_U)
                                                    : (cr_tile + size_t(ag_to_run_idx(AG_SHORT))*tile_stride + size_t(fm.sm.map(1,new_dn,1).st[0])*BLOCK_U);
                            for (int32_t sb = 0; sb < n_sub; ++sb) {
                                int32_t j0 = sj0[sb], rlen = slen[sb], qr = sqr[sb], ru0 = u0 + j0;
                                if (fm.has_sl_decel) {
                                    const auto& sl_csr = fm.m0_sl_csr[tm_b][qr];
                                    eval_merged_tile<Real>(sl_csr.typed_data<Real>(), sl_csr.offset[st], sl_csr.offset[st+1],
                                                           j0, rlen, oob_all_stop, p_oob_stop, p_oob_run,
                                                           cs_tile, cr_tile, c10_ags, c10_agr, c10_agf,
                                                           tile_stride, y10_tile_stride, q_sl + j0, true);
                                    const auto& sc = sl_csr.scalars[st];
                                    if (sc.w_rtd > 0) axpy_n(q_sl + j0, rtd_r + j0, Real(sc.w_rtd), rlen);
                                    if (sc.w_ptd > 0) axpy_n(q_sl + j0, ptd_r + j0, Real(sc.w_ptd), rlen);
                                    for (int32_t g = 0; g < N_AG; ++g) {
                                        if (sc.w_td_ag[g] > 0) axpy_n(q_sl + j0, ctd_ag_tm + g*N_SDTO + ru0, Real(sc.w_td_ag[g]), rlen);
                                        if (sc.w_saf_ag[g] > 0) axpy_n(q_sl + j0, csf_ag_tm + g*N_SDTO + ru0, Real(sc.w_saf_ag[g]), rlen);
                                    }
                                    if (sc.w_pp6 > 0) axpy_n(q_sl + j0, cp6_all + (CG_PAS_BASE+6)*N_SDTO + ru0, Real(sc.w_pp6), rlen);
                                    if (sc.w_int_tb > 0) for (int k = 0; k < int_tb_m1.n; ++k) axpy_n(q_sl + j0, c1f_tb0 + size_t(int_tb_m1.iy[k])*BLOCK_U + j0, Real(sc.w_int_tb*int_tb_m1.w[k]), rlen);
                                    if (sc.w_int_fld > 0) axpy_n(q_sl + j0, e_ir + j0, Real(sc.w_int_fld), rlen);
                                    if (sc.w_rfum > 0) axpy_n(q_sl + j0, e_rfr + j0, Real(sc.w_rfum), rlen);
                                    if (sc.w_pfum > 0) axpy_n(q_sl + j0, e_pfr + j0, Real(sc.w_pfum), rlen);
                                    if (sc.w_dpi > 0) axpy_n(q_sl + j0, e_dpr + j0, Real(sc.w_dpi), rlen);
                                    if (use_pen_clk) {
                                        double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                        const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_RUN_BR;
                                        Real dp_pre[BLOCK_U] = {}, dp_r[BLOCK_U] = {};
                                        pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO, cpen_po,  j0, rlen, Real(po), dp_pre);
                                        pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO, cpen_pd,  j0, rlen, Real(pd), dp_pre);
                                        pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,  cpen_acc, j0, rlen, Real(pc * rb[0]), dp_r);
                                        pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,  cpen_acc, j0, rlen, Real(pc * rb[1]), dp_r);
                                        for (int32_t jj = 0; jj < rlen; ++jj) {
                                            int32_t j = j0 + jj;
                                            q_sl[j] = std::clamp(q_sl[j] + dp_pre[jj] + dp_r[jj], Real(0), Real(1));
                                        }
                                    }
                                    Real wsr = Real(p_slide_stop * sc.w_rtd);
                                    for (int32_t jj = 0; jj < rlen; ++jj) { int32_t j = j0 + jj; q_sl[j] = q_sl[j] + wsr * (sl_sp[j] - rtd_r[j]); }
                                } else {
                                    Real wsr = Real(p_slide_stop * fm.m0_run_csr[tm_b][qr].scalars[st].w_rtd);
                                    for (int32_t jj = 0; jj < rlen; ++jj) { int32_t j = j0 + jj; q_sl[j] = q_run[j] + wsr * (sl_sp[j] - rtd_r[j]); }
                                }
                            }
                        }
                        Real* out_row = v_stop_out + size_t(st)*BLOCK_U;
                        if (mc_cap && tm == 0) {
                            uint8_t* p_dst = mc_cap->pi_stop.data() + (size_t(ti) * N_ST + st) * N_SDTO + u0;
                            for (int32_t j = 0; j < tlen; ++j) {
                                Real best = q_run[j]; uint8_t ba = 0;
                                if (q_pas[j] > best) { best = q_pas[j]; ba = 1; }
                                if (legal[2] && q_fg[j] > best) { best = q_fg[j]; ba = 2; }
                                if (q_pt[j] > best) { best = q_pt[j]; ba = 3; }
                                if (legal[4] && q_kn[j] > best) { best = q_kn[j]; ba = 4; }
                                if (has_stop1 && q_sl[j] > best) { best = q_sl[j]; ba = stop1_act; }
                                out_row[j] = best;
                                p_dst[j] = ba;
                            }
                        } else {
                            #pragma omp simd
                            for (int32_t j = 0; j < tlen; ++j) {
                                Real best = (q_run[j] > q_pas[j]) ? q_run[j] : q_pas[j];
                                if (legal[2] && q_fg[j] > best) best = q_fg[j];
                                if (q_pt[j] > best) best = q_pt[j];
                                if (legal[4] && q_kn[j] > best) best = q_kn[j];
                                if (has_stop1 && q_sl[j] > best) best = q_sl[j];
                                out_row[j] = best;
                            }
                        }
                        if (need_vro_ti) {
                            Real dp_ro[BLOCK_U]; bool has_ro[BLOCK_U];
                            compute_dp_ro(st, dp_ro, has_ro);
                            Real* vro_row = get_vro_row(ti, tm, st, tile);
                            for (int32_t j = 0; j < tlen; ++j) {
                                if (!has_ro[j]) { vro_row[j] = out_row[j]; continue; }
                                Real dr = dp_ro[j];
                                Real rr = std::clamp(q_run[j] + dr, Real(0), Real(1));
                                Real rp = std::clamp(q_pas[j] + dr, Real(0), Real(1));
                                Real best = (rr > rp) ? rr : rp;
                                if (legal[2] && q_fg[j] > best) best = q_fg[j];
                                if (q_pt[j] > best) best = q_pt[j];
                                if (legal[4] && q_kn[j] > best) best = q_kn[j];
                                if (has_stop1) { Real rs = std::clamp(q_sl[j] + dr, Real(0), Real(1)); if (rs > best) best = rs; }
                                vro_row[j] = best;
                            }
                        }
                    }
                } else {
                    // FAST DELTA-COMPRESSED MODE 1: base bt=1 + sparse deltas bt0-bt1 & bt2-bt1!
                    #pragma omp parallel for schedule(static) reduction(max:ti_max_exp) reduction(+:ti_m1_cnt,kl_triv,kl_domc,kl_domv,kl_pure,kl_ftrl,kl_fw)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                        const bool en_sl = use_slide && ydl >= 2 && ydl <= 15;
                        const bool en_d1 = use_slide && ydl == 1;
                        const bool has_stop1 = en_sl || en_d1;
                        bool legal[N_ACT] = {true, true, ydl <= 60, true, ydl <= 95, en_sl, en_d1};
                        int32_t leg_acts[N_ACT], m = 0; for (int32_t a = 0; a < N_ACT; ++a) if (legal[a]) leg_acts[m++] = a;
                        Real q_fg[BLOCK_U], q_pt[BLOCK_U], q_kn[BLOCK_U];
                        eval_specials(st, 0, tlen, legal, q_fg, q_pt, q_kn);

                        const Real* e_ir = e_int_tile + size_t(iy)*BLOCK_U;
                        const Real* e_rfr = e_rfum_tile + size_t(iy)*BLOCK_U;
                        const Real* e_pfr = e_pfum_tile + size_t(iy)*BLOCK_U;
                        const Real* e_dpr = e_dpi_tile + size_t(iy)*BLOCK_U;
                        const Real* c1f_tb0 = c10_fo_all + (CG_PAS_BASE+7)*y10_tile_stride;
                        const Real* rtd_r = ctd_all + ((ydl <= 9) ? (CG_RUN_BASE+2) : CG_RUN_TD_L)*N_SDTO + u0;
                        const Real* ptd_r = ctd_all + ((ydl <= 9) ? (CG_PAS_BASE+2) : CG_PAS_TD_L)*N_SDTO + u0;

                        Real q_run[3][BLOCK_U], q_pas[3][BLOCK_U];
                        for (int32_t sb = 0; sb < n_sub; ++sb) {
                            int32_t j0 = sj0[sb], rlen = slen[sb], qr = sqr[sb], ru0 = u0 + j0;
                            auto accum_m1 = [&](const MergedActionCSR& csr, Real* dst, bool zero_init) {
                                eval_merged_tile<Real>(csr.typed_data<Real>(), csr.offset[st], csr.offset[st+1],
                                                       j0, rlen, oob_all_stop, p_oob_stop, p_oob_run,
                                                       cs_tile, cr_tile, c10_ags, c10_agr, c10_agf,
                                                       tile_stride, y10_tile_stride, dst, zero_init);
                                const auto& sc = csr.scalars[st];
                                if (sc.w_rtd != 0) axpy_n(dst, rtd_r + j0, Real(sc.w_rtd), rlen);
                                if (sc.w_ptd != 0) axpy_n(dst, ptd_r + j0, Real(sc.w_ptd), rlen);
                                for (int32_t g = 0; g < N_AG; ++g) {
                                    if (sc.w_td_ag[g] != 0) axpy_n(dst, ctd_ag_tm + g*N_SDTO + ru0, Real(sc.w_td_ag[g]), rlen);
                                    if (sc.w_saf_ag[g] != 0) axpy_n(dst, csf_ag_tm + g*N_SDTO + ru0, Real(sc.w_saf_ag[g]), rlen);
                                }
                                if (sc.w_pp6 != 0) axpy_n(dst, cp6_all + (CG_PAS_BASE+6)*N_SDTO + ru0, Real(sc.w_pp6), rlen);
                                if (sc.w_int_tb != 0) for (int k = 0; k < int_tb_m1.n; ++k) axpy_n(dst, c1f_tb0 + size_t(int_tb_m1.iy[k])*BLOCK_U + j0, Real(sc.w_int_tb*int_tb_m1.w[k]), rlen);
                                if (sc.w_int_fld != 0) axpy_n(dst, e_ir + j0, Real(sc.w_int_fld), rlen);
                                if (sc.w_rfum != 0) axpy_n(dst, e_rfr + j0, Real(sc.w_rfum), rlen);
                                if (sc.w_pfum != 0) axpy_n(dst, e_pfr + j0, Real(sc.w_pfum), rlen);
                                if (sc.w_dpi != 0) axpy_n(dst, e_dpr + j0, Real(sc.w_dpi), rlen);
                            };
                            accum_m1(fm.m1_run_csr[tm_b][qr][1], q_run[1] + j0, true);
                            std::memcpy(q_run[0] + j0, q_run[1] + j0, rlen * sizeof(Real));
                            std::memcpy(q_run[2] + j0, q_run[1] + j0, rlen * sizeof(Real));
                            accum_m1(fm.m1_run_dlt[tm_b][qr][0], q_run[0] + j0, false);
                            accum_m1(fm.m1_run_dlt[tm_b][qr][1], q_run[2] + j0, false);

                            accum_m1(fm.m1_pas_csr[tm_b][qr][1], q_pas[1] + j0, true);
                            std::memcpy(q_pas[0] + j0, q_pas[1] + j0, rlen * sizeof(Real));
                            std::memcpy(q_pas[2] + j0, q_pas[1] + j0, rlen * sizeof(Real));
                            accum_m1(fm.m1_pas_dlt[tm_b][qr][0], q_pas[0] + j0, false);
                            accum_m1(fm.m1_pas_dlt[tm_b][qr][1], q_pas[2] + j0, false);
                            if (use_pen_clk) {
                                double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                double p_dpi = inp->pen_dpi_pass_grid[iy];
                                Real dp_pre[BLOCK_U] = {};
                                pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO, cpen_po, j0, rlen, Real(po), dp_pre);
                                pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO, cpen_pd, j0, rlen, Real(pd), dp_pre);
                                for (int32_t bt = 0; bt < 3; ++bt) {
                                    const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                                    const double* pb = fm.p_pas_adj[tm_b].data() + ((qr*N_BT+bt)*N_ST+st)*N_PAS_BR;
                                    Real dp_r[BLOCK_U] = {}, dp_p[BLOCK_U] = {};
                                    pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * rb[0]), dp_r);
                                    pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * rb[1]), dp_r);
                                    pen_delta_tile(fm.pen_off_csr[2], st, AG_EXT,   cpen_acc, j0, rlen, Real(pc * pb[0]), dp_p);
                                    pen_delta_tile(fm.pen_def_csr[2], st, AG_SHORT, cpen_acc, j0, rlen, Real(pc * pb[1] * (1.0 - p_dpi)), dp_p);
                                    for (int32_t jj = 0; jj < rlen; ++jj) {
                                        int32_t j = j0 + jj;
                                        q_run[bt][j] = std::clamp(q_run[bt][j] + dp_pre[jj] + dp_r[jj], Real(0), Real(1));
                                        q_pas[bt][j] = std::clamp(q_pas[bt][j] + dp_pre[jj] + dp_p[jj], Real(0), Real(1));
                                    }
                                }
                            }
                        }

                        Real q_sl[3][BLOCK_U];
                        const Real* sl_sp = nullptr;
                        if (has_stop1) {
                            int32_t new_dn = (tg <= ydl-1) ? 1 : ((dn == 4) ? 1 : dn+1); bool flp = (tg > ydl-1 && dn == 4);
                            sl_sp = flp ? (c10_agf + size_t(AG_SHORT)*y10_tile_stride + size_t(fm.sm.map_1st10(99).iy[0])*BLOCK_U)
                                        : (cr_tile + size_t(ag_to_run_idx(AG_SHORT))*tile_stride + size_t(fm.sm.map(1,new_dn,1).st[0])*BLOCK_U);
                            for (int32_t sb = 0; sb < n_sub; ++sb) {
                                int32_t j0 = sj0[sb], rlen = slen[sb], qr = sqr[sb], ru0 = u0 + j0;
                                for (int32_t bt = 0; bt < 3; ++bt) {
                                    if (fm.has_sl_decel) {
                                        const auto& sl_csr = fm.m1_sl_csr[tm_b][qr][bt];
                                        eval_merged_tile<Real>(sl_csr.typed_data<Real>(), sl_csr.offset[st], sl_csr.offset[st+1],
                                                               j0, rlen, oob_all_stop, p_oob_stop, p_oob_run,
                                                               cs_tile, cr_tile, c10_ags, c10_agr, c10_agf,
                                                               tile_stride, y10_tile_stride, q_sl[bt] + j0, true);
                                        const auto& sc = sl_csr.scalars[st];
                                        if (sc.w_rtd != 0) axpy_n(q_sl[bt] + j0, rtd_r + j0, Real(sc.w_rtd), rlen);
                                        if (sc.w_ptd != 0) axpy_n(q_sl[bt] + j0, ptd_r + j0, Real(sc.w_ptd), rlen);
                                        for (int32_t g = 0; g < N_AG; ++g) {
                                            if (sc.w_td_ag[g] != 0) axpy_n(q_sl[bt] + j0, ctd_ag_tm + g*N_SDTO + ru0, Real(sc.w_td_ag[g]), rlen);
                                            if (sc.w_saf_ag[g] != 0) axpy_n(q_sl[bt] + j0, csf_ag_tm + g*N_SDTO + ru0, Real(sc.w_saf_ag[g]), rlen);
                                        }
                                        if (sc.w_pp6 != 0) axpy_n(q_sl[bt] + j0, cp6_all + (CG_PAS_BASE+6)*N_SDTO + ru0, Real(sc.w_pp6), rlen);
                                        if (sc.w_int_tb != 0) for (int k = 0; k < int_tb_m1.n; ++k) axpy_n(q_sl[bt] + j0, c1f_tb0 + size_t(int_tb_m1.iy[k])*BLOCK_U + j0, Real(sc.w_int_tb*int_tb_m1.w[k]), rlen);
                                        if (sc.w_int_fld != 0) axpy_n(q_sl[bt] + j0, e_ir + j0, Real(sc.w_int_fld), rlen);
                                        if (sc.w_rfum != 0) axpy_n(q_sl[bt] + j0, e_rfr + j0, Real(sc.w_rfum), rlen);
                                        if (sc.w_pfum != 0) axpy_n(q_sl[bt] + j0, e_pfr + j0, Real(sc.w_pfum), rlen);
                                        if (sc.w_dpi != 0) axpy_n(q_sl[bt] + j0, e_dpr + j0, Real(sc.w_dpi), rlen);
                                        if (use_pen_clk) {
                                            double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                            const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                                            Real dp_pre[BLOCK_U] = {}, dp_r[BLOCK_U] = {};
                                            pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO, cpen_po,  j0, rlen, Real(po), dp_pre);
                                            pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO, cpen_pd,  j0, rlen, Real(pd), dp_pre);
                                            pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,  cpen_acc, j0, rlen, Real(pc * rb[0]), dp_r);
                                            pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,  cpen_acc, j0, rlen, Real(pc * rb[1]), dp_r);
                                            for (int32_t jj = 0; jj < rlen; ++jj) {
                                                int32_t j = j0 + jj;
                                                q_sl[bt][j] = std::clamp(q_sl[bt][j] + dp_pre[jj] + dp_r[jj], Real(0), Real(1));
                                            }
                                        }
                                        Real wsr = Real(p_slide_stop * sc.w_rtd);
                                        for (int32_t jj = 0; jj < rlen; ++jj) { int32_t j = j0 + jj; q_sl[bt][j] = q_sl[bt][j] + wsr * (sl_sp[j] - rtd_r[j]); }
                                    } else {
                                        Real wsr = Real(p_slide_stop * fm.m1_run_csr[tm_b][qr][bt].scalars[st].w_rtd);
                                        for (int32_t jj = 0; jj < rlen; ++jj) { int32_t j = j0 + jj; q_sl[bt][j] = q_run[bt][j] + wsr * (sl_sp[j] - rtd_r[j]); }
                                    }
                                }
                            }
                        }

                        Real* out_row = v_stop_out + size_t(st)*BLOCK_U;
                        Real* vro_row = need_vro_ti ? get_vro_row(ti, tm, st, tile) : nullptr;
                        Real dp_ro[BLOCK_U]; bool has_ro[BLOCK_U];
                        if (need_vro_ti) compute_dp_ro(st, dp_ro, has_ro);
                        const bool has_kn = legal[4], has_fg = legal[2], has_sl = has_stop1;
                        for (int32_t j = 0; j < tlen; ++j) {
                            auto eval_m1_pt = [&](double dr, bool store_ro) -> Real {
                                int32_t u = u0 + j;
                                int32_t qr = (t_sec > 360) ? 1 : ((u >= SD_POS_U) ? 2 : 3);
                                double st_best = double(q_pt[j]);
                                if (has_fg && double(q_fg[j]) > st_best) st_best = double(q_fg[j]);
                                if (has_kn && double(q_kn[j]) > st_best) st_best = double(q_kn[j]);
                                double r0 = std::clamp(double(q_run[0][j]) + dr, 0.0, 1.0);
                                double r1 = std::clamp(double(q_run[1][j]) + dr, 0.0, 1.0);
                                double r2 = std::clamp(double(q_run[2][j]) + dr, 0.0, 1.0);
                                double p0 = std::clamp(double(q_pas[0][j]) + dr, 0.0, 1.0);
                                double p1 = std::clamp(double(q_pas[1][j]) + dr, 0.0, 1.0);
                                double p2 = std::clamp(double(q_pas[2][j]) + dr, 0.0, 1.0);
                                double rp_max = std::max({r0, r1, r2, p0, p1, p2});
                                double rtd = double(rtd_r[j]);
                                double sl0 = has_sl ? std::clamp(double(q_sl[0][j]) + dr, 0.0, 1.0) : -1.0;
                                double sl1 = has_sl ? std::clamp(double(q_sl[1][j]) + dr, 0.0, 1.0) : -1.0;
                                double sl2 = has_sl ? std::clamp(double(q_sl[2][j]) + dr, 0.0, 1.0) : -1.0;
                                double sl_max = has_sl ? std::max({sl0, sl1, sl2}) : -1.0;
                                double sl_mc = has_sl ? (cfg->p_td_concede*(p_slide_stop*double(sl_sp[j]) + (1.0-p_slide_stop)*rtd) + (1.0-cfg->p_td_concede)*sl1) : 1.0;
                                if (!has_sl || (sl_max <= st_best + 1e-9 && (!use_concede || sl_mc >= st_best - 1e-9))) {
                                    if (rp_max <= st_best + 1e-9 && (!use_concede || (cfg->p_td_concede*rtd + (1.0-cfg->p_td_concede)*std::max(r1, p1)) >= st_best - 1e-9)) {
                                        if (!store_ro) ++ti_m1_cnt;
                                        return Real(st_best);
                                    }
                                }
                                double rp_rmin = std::min({r0, r1, r2}), rp_rmax = std::max({r0, r1, r2});
                                double rp_pmin = std::min({p0, p1, p2}), rp_pmax = std::max({p0, p1, p2});
                                if (!has_sl && (!use_concede || cfg->p_td_concede*rtd + (1.0-cfg->p_td_concede)*r1 >= std::max(st_best, rp_pmax) - 1e-9)
                                    && rp_rmin >= std::max(st_best, rp_pmax) - 1e-9) {
                                    const double* q_emp = inp->p_box_grid + (qr*N_ST+st)*3;
                                    double du = rp_rmax - rp_rmin, fv;
                                    if (du <= 1e-12 || cfg->lambda_kl <= 1e-12) fv = rp_rmin;
                                    else if (du <= 5e-3 * cfg->lambda_kl) {
                                        double mu = q_emp[0]*r0 + q_emp[1]*r1 + q_emp[2]*r2;
                                        double d0=r0-mu, d1=r1-mu, d2=r2-mu;
                                        fv = mu - (0.5/cfg->lambda_kl)*(q_emp[0]*d0*d0 + q_emp[1]*d1*d1 + q_emp[2]*d2*d2);
                                    } else {
                                        double il = 1.0/cfg->lambda_kl;
                                        double z = std::max(q_emp[0],1e-15)*fast_exp_neg((r0-rp_rmin)*il)
                                                 + std::max(q_emp[1],1e-15)*fast_exp_neg((r1-rp_rmin)*il)
                                                 + std::max(q_emp[2],1e-15)*fast_exp_neg((r2-rp_rmin)*il);
                                        fv = rp_rmin - cfg->lambda_kl*fast_log_le1(z);
                                    }
                                    if (use_concede) { double rmc = cfg->p_td_concede*rtd + (1.0-cfg->p_td_concede)*r1; if (rmc < fv) fv = rmc; }
                                    if (!store_ro) ++ti_m1_cnt;
                                    return Real(fv);
                                }
                                if (!has_sl && (!use_concede || cfg->p_td_concede*rtd + (1.0-cfg->p_td_concede)*p1 >= std::max(st_best, rp_rmax) - 1e-9)
                                    && rp_pmin >= std::max(st_best, rp_rmax) - 1e-9) {
                                    const double* q_emp = inp->p_box_grid + (qr*N_ST+st)*3;
                                    double du = rp_pmax - rp_pmin, fv;
                                    if (du <= 1e-12 || cfg->lambda_kl <= 1e-12) fv = rp_pmin;
                                    else if (du <= 5e-3 * cfg->lambda_kl) {
                                        double mu = q_emp[0]*p0 + q_emp[1]*p1 + q_emp[2]*p2;
                                        double d0=p0-mu, d1=p1-mu, d2=p2-mu;
                                        fv = mu - (0.5/cfg->lambda_kl)*(q_emp[0]*d0*d0 + q_emp[1]*d1*d1 + q_emp[2]*d2*d2);
                                    } else {
                                        double il = 1.0/cfg->lambda_kl;
                                        double z = std::max(q_emp[0],1e-15)*fast_exp_neg((p0-rp_pmin)*il)
                                                 + std::max(q_emp[1],1e-15)*fast_exp_neg((p1-rp_pmin)*il)
                                                 + std::max(q_emp[2],1e-15)*fast_exp_neg((p2-rp_pmin)*il);
                                        fv = rp_pmin - cfg->lambda_kl*fast_log_le1(z);
                                    }
                                    if (use_concede) { double pmc = cfg->p_td_concede*rtd + (1.0-cfg->p_td_concede)*p1; if (pmc < fv) fv = pmc; }
                                    if (!store_ro) ++ti_m1_cnt;
                                    return Real(fv);
                                }
                                const double* q_emp = inp->p_box_grid + (qr*N_ST+st)*3;
                                double M[N_ACT * 3], mc[N_ACT];
                                for (int32_t r = 0; r < m; ++r) {
                                    int32_t a = leg_acts[r];
                                    if (a == 0) { M[r*3]=r0; M[r*3+1]=r1; M[r*3+2]=r2; mc[r]=cfg->p_td_concede*rtd+(1.0-cfg->p_td_concede)*r1; }
                                    else if (a == 1) { M[r*3]=p0; M[r*3+1]=p1; M[r*3+2]=p2; mc[r]=cfg->p_td_concede*rtd+(1.0-cfg->p_td_concede)*p1; }
                                    else if (a == 2) { M[r*3]=M[r*3+1]=M[r*3+2]=mc[r]=double(q_fg[j]); }
                                    else if (a == 3) { M[r*3]=M[r*3+1]=M[r*3+2]=mc[r]=double(q_pt[j]); }
                                    else if (a == 4) { M[r*3]=M[r*3+1]=M[r*3+2]=mc[r]=double(q_kn[j]); }
                                    else { M[r*3]=sl0; M[r*3+1]=sl1; M[r*3+2]=sl2; mc[r]=sl_mc; }
                                }
                                double veq, peq[N_ACT], qeq[4], gap;
                                KlStats kls{};
                                solve_kl_zero_sum(M, m, 3, q_emp, cfg->lambda_kl, use_concede?1:0, mc, veq, peq, qeq, gap, false, (do_prof && !store_ro) ? &kls : nullptr);
                                if (do_prof && !store_ro) { kl_triv+=kls.triv; kl_domc+=kls.domc; kl_domv+=kls.domv; kl_pure+=kls.pure; kl_ftrl+=kls.ftrl; kl_fw+=kls.fw; }
                                if (!store_ro) { if (gap > ti_max_exp) ti_max_exp = gap; ++ti_m1_cnt; }
                                return Real(veq);
                            };
                            out_row[j] = eval_m1_pt(0.0, false);
                            if (vro_row) vro_row[j] = has_ro[j] ? eval_m1_pt(double(dp_ro[j]), true) : out_row[j];
                        }
                    }
                }
                tp_4A += clk_ms(_t4a0, clk_now());

                // Capture any queries belonging to this (ti, tm, tile) while C_stop_tile / C_run_tile are L3-hot!
                if (need_q_here) {
                    for (const auto& qs : q_by_ti[ti]) {
                        int32_t qi = qs.qi; auto& qm = qmeta[qi];
                        if (qm.tm != tm && !(is_sym && tm == 0)) continue;
                        int32_t u = (qm.sd_c + SD_MAX) * N_TO + qm.ot * 4 + qm.dt;
                        if (u < u0 || u >= u1) continue;
                        int32_t j = u - u0, st = qm.st, sd = qm.sd_c, qr = get_qtr_regime(t_sec, sd);
                        int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                        auto& qo = qm.part[qs.r];
                        const bool en_sl = use_slide && ydl >= 2 && ydl <= 15;
                        const bool en_d1 = use_slide && ydl == 1;
                        const bool has_stop1 = en_sl || en_d1;
                        bool legal[N_ACT] = {true, true, ydl <= 60, true, ydl <= 95, en_sl, en_d1};
                        Real q_fg = 0, q_pt = 0, q_kn = 0, q_sl = 0;
                        eval_specials(st, j, 1, legal, &q_fg, &q_pt, &q_kn);
                        if (!is_nash) {
                            auto em = [&](const MergedActionCSR& csr) -> Real {
                                Real val = 0;
                                eval_merged_tile<Real>(csr.typed_data<Real>(), csr.offset[st], csr.offset[st+1], j, 1, oob_all_stop, p_oob_stop, p_oob_run,
                                                       cs_tile, cr_tile, c10_ags, c10_agr, c10_agf, tile_stride, y10_tile_stride, &val, true);
                                const auto& sc = csr.scalars[st];
                                if (sc.w_rtd>0) val+=Real(sc.w_rtd)*ctd_all[((ydl<=9)?(CG_RUN_BASE+2):CG_RUN_TD_L)*N_SDTO+u];
                                if (sc.w_ptd>0) val+=Real(sc.w_ptd)*ctd_all[((ydl<=9)?(CG_PAS_BASE+2):CG_PAS_TD_L)*N_SDTO+u];
                                for (int32_t g=0;g<N_AG;++g){ if (sc.w_td_ag[g]>0) val+=Real(sc.w_td_ag[g])*ctd_ag_tm[g*N_SDTO+u]; if (sc.w_saf_ag[g]>0) val+=Real(sc.w_saf_ag[g])*csf_ag_tm[g*N_SDTO+u]; }
                                if (sc.w_pp6>0) val+=Real(sc.w_pp6)*cp6_all[(CG_PAS_BASE+6)*N_SDTO+u];
                                if (sc.w_int_tb>0) { Real tb=0; for (int k=0;k<int_tb_m1.n;++k) tb+=Real(int_tb_m1.w[k])*c10_fo_all[(CG_PAS_BASE+7)*y10_tile_stride+size_t(int_tb_m1.iy[k])*BLOCK_U+j]; val+=Real(sc.w_int_tb)*tb; }
                                if (sc.w_int_fld>0) val+=Real(sc.w_int_fld)*e_int_tile[size_t(iy)*BLOCK_U+j];
                                if (sc.w_rfum>0) val+=Real(sc.w_rfum)*e_rfum_tile[size_t(iy)*BLOCK_U+j];
                                if (sc.w_pfum>0) val+=Real(sc.w_pfum)*e_pfum_tile[size_t(iy)*BLOCK_U+j];
                                if (sc.w_dpi>0) val+=Real(sc.w_dpi)*e_dpi_tile[size_t(iy)*BLOCK_U+j];
                                return val;
                            };
                            Real qr_v = em(fm.m0_run_csr[tm_b][qr]);
                            Real qp_v = em(fm.m0_pas_csr[tm_b][qr]);
                            if (use_pen_clk) {
                                double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_RUN_BR;
                                const double* pb = fm.p_pas_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_PAS_BR;
                                double p_dpi = inp->pen_dpi_pass_grid[iy];
                                Real dp_pre = 0, dp_r = 0, dp_p = 0;
                                pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO,  cpen_po,  j, 1, Real(po), &dp_pre);
                                pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO,  cpen_pd,  j, 1, Real(pd), &dp_pre);
                                pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,   cpen_acc, j, 1, Real(pc * rb[0]), &dp_r);
                                pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,   cpen_acc, j, 1, Real(pc * rb[1]), &dp_r);
                                pen_delta_tile(fm.pen_off_csr[2], st, AG_EXT,   cpen_acc, j, 1, Real(pc * pb[0]), &dp_p);
                                pen_delta_tile(fm.pen_def_csr[2], st, AG_SHORT, cpen_acc, j, 1, Real(pc * pb[1] * (1.0 - p_dpi)), &dp_p);
                                qr_v = std::clamp(qr_v + dp_pre + dp_r, Real(0), Real(1));
                                qp_v = std::clamp(qp_v + dp_pre + dp_p, Real(0), Real(1));
                            }
                            if (has_stop1) {
                                int32_t new_dn = (tg <= ydl-1) ? 1 : ((dn == 4) ? 1 : dn+1); bool flp = (tg > ydl-1 && dn == 4);
                                const Real* sl_sp = flp ? (c10_agf + size_t(AG_SHORT)*y10_tile_stride + size_t(fm.sm.map_1st10(99).iy[0])*BLOCK_U)
                                                        : (cr_tile + size_t(ag_to_run_idx(AG_SHORT))*tile_stride + size_t(fm.sm.map(1,new_dn,1).st[0])*BLOCK_U);
                                if (fm.has_sl_decel) {
                                    const auto& sl_csr = fm.m0_sl_csr[tm_b][qr];
                                    q_sl = em(sl_csr);
                                    if (use_pen_clk) {
                                        double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                                        const double* rb = fm.p_run_adj[tm_b].data() + ((qr*N_BT+3)*N_ST+st)*N_RUN_BR;
                                        Real dp_pre = 0, dp_r = 0;
                                        pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO, cpen_po,  j, 1, Real(po), &dp_pre);
                                        pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO, cpen_pd,  j, 1, Real(pd), &dp_pre);
                                        pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,  cpen_acc, j, 1, Real(pc * rb[0]), &dp_r);
                                        pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,  cpen_acc, j, 1, Real(pc * rb[1]), &dp_r);
                                        q_sl = std::clamp(q_sl + dp_pre + dp_r, Real(0), Real(1));
                                    }
                                    Real wsr = Real(p_slide_stop * sl_csr.scalars[st].w_rtd);
                                    q_sl = q_sl + wsr * (sl_sp[j] - ctd_all[((ydl<=9)?(CG_RUN_BASE+2):CG_RUN_TD_L)*N_SDTO+u]);
                                } else {
                                    Real wsr = Real(p_slide_stop * fm.m0_run_csr[tm_b][qr].scalars[st].w_rtd);
                                    q_sl = qr_v + wsr * (sl_sp[j] - ctd_all[((ydl<=9)?(CG_RUN_BASE+2):CG_RUN_TD_L)*N_SDTO+u]);
                                }
                            }
                            qo.q_stop[0] = double(qr_v);
                            qo.q_stop[1] = double(qp_v);
                            qo.q_stop[2] = legal[2] ? double(q_fg) : -1.0;
                            qo.q_stop[3] = double(q_pt);
                            qo.q_stop[4] = legal[4] ? double(q_kn) : -1.0;
                            qo.q_stop[5] = legal[5] ? double(q_sl) : -1.0;
                            qo.q_stop[6] = legal[6] ? double(q_sl) : -1.0;
                            int ba = 0; for (int a=1;a<N_ACT;++a) if (legal[a] && qo.q_stop[a] > qo.q_stop[ba]) ba = a;
                            qo.pi_off[ba] = 1.0;
                            for (int jj=0;jj<3;++jj) qo.pi_def[jj] = inp->p_box_grid[(qr*N_ST+st)*3+jj];
                            qo.exploit_gap = 0.0;
                        } else {
                            // Mode 1 scalar capture
                            auto cs_g = [&](int32_t ag) -> const Real* { return cs_tile + size_t(ag)*tile_stride; };
                            auto cr_g = [&](int32_t ag) -> const Real* { return cr_tile + size_t(ag_to_run_idx(ag))*tile_stride; };
                            auto c1s_g = [&](int32_t ag) -> const Real* { return c10_ags + size_t(ag)*y10_tile_stride; };
                            auto c1r_g = [&](int32_t ag) -> const Real* { return c10_agr + size_t(ag_to_run_idx(ag))*y10_tile_stride; };
                            auto c1f_g = [&](int32_t ag) -> const Real* { return c10_agf + size_t(ag)*y10_tile_stride; };
                            Real e_pre_o=0,e_pre_d=0,e_rpo=0,e_rpd=0,e_ppo=0,e_ppd_nd=0,e_inc=0,e_int_tb=0;
                            eval_compact_tile<Real>(fm.pen_off_csr[0].typed_data<Real>(),fm.pen_off_csr[0].offset[st],fm.pen_off_csr[0].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_ZERO),nullptr,c1s_g(AG_ZERO),nullptr,c1f_g(AG_ZERO),nullptr,csf_ag_tm+AG_ZERO*N_SDTO+u0,nullptr,nullptr,&e_pre_o);
                            eval_compact_tile<Real>(fm.pen_def_csr[0].typed_data<Real>(),fm.pen_def_csr[0].offset[st],fm.pen_def_csr[0].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_ZERO),nullptr,c1s_g(AG_ZERO),nullptr,c1f_g(AG_ZERO),nullptr,nullptr,nullptr,nullptr,&e_pre_d);
                            eval_compact_tile<Real>(fm.pen_off_csr[1].typed_data<Real>(),fm.pen_off_csr[1].offset[st],fm.pen_off_csr[1].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_EXT),nullptr,c1s_g(AG_EXT),nullptr,c1f_g(AG_EXT),nullptr,csf_ag_tm+AG_EXT*N_SDTO+u0,nullptr,nullptr,&e_rpo);
                            eval_compact_tile<Real>(fm.pen_def_csr[1].typed_data<Real>(),fm.pen_def_csr[1].offset[st],fm.pen_def_csr[1].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_EXT),nullptr,c1s_g(AG_EXT),nullptr,c1f_g(AG_EXT),nullptr,nullptr,nullptr,nullptr,&e_rpd);
                            eval_compact_tile<Real>(fm.pen_off_csr[2].typed_data<Real>(),fm.pen_off_csr[2].offset[st],fm.pen_off_csr[2].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_EXT),nullptr,c1s_g(AG_EXT),nullptr,c1f_g(AG_EXT),nullptr,csf_ag_tm+AG_EXT*N_SDTO+u0,nullptr,nullptr,&e_ppo);
                            eval_compact_tile<Real>(fm.pen_def_csr[2].typed_data<Real>(),fm.pen_def_csr[2].offset[st],fm.pen_def_csr[2].offset[st+1],j,1,BLOCK_U,true,Real(1),Real(0),cs_g(AG_SHORT),nullptr,c1s_g(AG_SHORT),nullptr,c1f_g(AG_SHORT),nullptr,nullptr,nullptr,nullptr,&e_ppd_nd);
                            double p_dpi = inp->pen_dpi_pass_grid[iy];
                            Real e_ppd = Real(p_dpi)*e_dpi_tile[size_t(iy)*BLOCK_U+j] + Real(1.0-p_dpi)*e_ppd_nd;
                            if (dn == 4) { auto m1 = fm.sm.map_1st10(100-ydl); for (int k=0;k<m1.n;++k) e_inc+=Real(m1.w[k])*c1f_g(AG_FAST)[size_t(m1.iy[k])*BLOCK_U+j]; }
                            else { auto mr = fm.sm.map(ydl, dn+1, tg); for (int k=0;k<mr.n;++k) e_inc+=Real(mr.w[k])*cs_g(AG_FAST)[size_t(mr.st[k])*BLOCK_U+j]; }
                            for (int k=0;k<int_tb_m1.n;++k) e_int_tb+=Real(int_tb_m1.w[k])*c10_fo_all[(CG_PAS_BASE+7)*y10_tile_stride+size_t(int_tb_m1.iy[k])*BLOCK_U+j];
                            Real e_if=e_int_tile[size_t(iy)*BLOCK_U+j], e_rf=e_rfum_tile[size_t(iy)*BLOCK_U+j], e_pf=e_pfum_tile[size_t(iy)*BLOCK_U+j];
                            const auto& r_gain = (tm==1 && fm.has_t1_run_adj) ? fm.run_gain_t1 : fm.run_gain_csr;
                            const auto& p_gain = (tm==1 && fm.has_t1_pas_adj) ? fm.pas_gain_t1 : fm.pas_gain_csr;
                            static constexpr int32_t P_AG[5] = {AG_SHORT, AG_SHORT, AG_EXT, AG_EXT, AG_LONG};
                            Real e_rg[3][2]={}, e_pg[3][5]={};
                            for (int bt=0;bt<3;++bt){
                                for (int gb=0;gb<2;++gb) eval_compact_tile<Real>(r_gain[gb][bt].typed_data<Real>(),r_gain[gb][bt].offset[st],r_gain[gb][bt].offset[st+1],j,1,BLOCK_U,oob_all_stop,p_oob_stop,p_oob_run,cs_g(AG_SHORT),cr_g(AG_SHORT),c1s_g(AG_SHORT),c1r_g(AG_SHORT),c1f_g(AG_SHORT),ctd_ag_tm+AG_SHORT*N_SDTO+u0,csf_ag_tm+AG_SHORT*N_SDTO+u0,nullptr,nullptr,&e_rg[bt][gb]);
                                for (int gb=0;gb<5;++gb){ int ag=P_AG[gb]; eval_compact_tile<Real>(p_gain[gb][bt].typed_data<Real>(),p_gain[gb][bt].offset[st],p_gain[gb][bt].offset[st+1],j,1,BLOCK_U,oob_all_stop,p_oob_stop,p_oob_run,cs_g(ag),cr_g(ag),c1s_g(ag),c1r_g(ag),c1f_g(ag),ctd_ag_tm+ag*N_SDTO+u0,csf_ag_tm+ag*N_SDTO+u0,nullptr,nullptr,&e_pg[bt][gb]); }
                            }
                            double pc=inp->p_pre_grid[(qr*N_ST+st)*3+0], po=inp->p_pre_grid[(qr*N_ST+st)*3+1], pd=inp->p_pre_grid[(qr*N_ST+st)*3+2];
                            double rtd=double(ctd_all[((ydl<=9)?(CG_RUN_BASE+2):CG_RUN_TD_L)*N_SDTO+u]), ptd=double(ctd_all[((ydl<=9)?(CG_PAS_BASE+2):CG_PAS_TD_L)*N_SDTO+u]), pp6=double(cp6_all[(CG_PAS_BASE+6)*N_SDTO+u]);
                            double pre_u=po*double(e_pre_o)+pd*double(e_pre_d), qr_b[3], qp_b[3], qsl_b[3]={};
                            Real dp_pre_r = 0;
                            if (use_pen_clk) {
                                pen_delta_tile(fm.pen_off_csr[0], st, AG_ZERO, cpen_po, j, 1, Real(po), &dp_pre_r);
                                pen_delta_tile(fm.pen_def_csr[0], st, AG_ZERO, cpen_pd, j, 1, Real(pd), &dp_pre_r);
                            }
                            double dp_pre = double(dp_pre_r);
                            for (int bt=0;bt<3;++bt){
                                const double* rb=fm.p_run_adj[tm].data()+((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                                const double* pb=fm.p_pas_adj[tm].data()+((qr*N_BT+bt)*N_ST+st)*N_PAS_BR;
                                qr_b[bt]=pre_u+pc*(rb[0]*double(e_rpo)+rb[1]*double(e_rpd)+rb[2]*rtd+rb[3]*double(e_rf)+rb[4]*double(e_rg[bt][0])+rb[5]*double(e_rg[bt][1]));
                                qp_b[bt]=pre_u+pc*(pb[0]*double(e_ppo)+pb[1]*double(e_ppd)+pb[2]*ptd+pb[3]*double(e_pg[bt][4])+pb[4]*double(e_pg[bt][2])+pb[5]*double(e_pg[bt][3])+pb[6]*pp6+pb[7]*double(e_int_tb)+pb[8]*double(e_if)+pb[9]*double(e_pf)+pb[10]*double(e_inc)+pb[11]*double(e_pg[bt][0])+pb[12]*double(e_pg[bt][1]));
                                if (use_pen_clk) {
                                    Real dp_r = 0, dp_p = 0;
                                    pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT,   cpen_acc, j, 1, Real(pc * rb[0]), &dp_r);
                                    pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT,   cpen_acc, j, 1, Real(pc * rb[1]), &dp_r);
                                    pen_delta_tile(fm.pen_off_csr[2], st, AG_EXT,   cpen_acc, j, 1, Real(pc * pb[0]), &dp_p);
                                    pen_delta_tile(fm.pen_def_csr[2], st, AG_SHORT, cpen_acc, j, 1, Real(pc * pb[1] * (1.0 - p_dpi)), &dp_p);
                                    qr_b[bt] = std::clamp(qr_b[bt] + dp_pre + double(dp_r), 0.0, 1.0);
                                    qp_b[bt] = std::clamp(qp_b[bt] + dp_pre + double(dp_p), 0.0, 1.0);
                                }
                            }
                            double sl_sp_val = 0.0;
                            if (has_stop1){
                                int nd=(tg<=ydl-1)?1:((dn==4)?1:dn+1); bool flp=(tg>ydl-1&&dn==4);
                                sl_sp_val=flp?double(c1f_g(AG_SHORT)[size_t(fm.sm.map_1st10(99).iy[0])*BLOCK_U+j]):double(cr_g(AG_SHORT)[size_t(fm.sm.map(1,nd,1).st[0])*BLOCK_U+j]);
                                for (int bt=0;bt<3;++bt){
                                    const double* rb=fm.p_run_adj[tm].data()+((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                                    if (fm.has_sl_decel) {
                                        const auto& sl_csr = fm.m1_sl_csr[tm_b][qr][bt];
                                        Real sv = 0;
                                        eval_merged_tile<Real>(sl_csr.typed_data<Real>(), sl_csr.offset[st], sl_csr.offset[st+1], j, 1, oob_all_stop, p_oob_stop, p_oob_run,
                                                               cs_tile, cr_tile, c10_ags, c10_agr, c10_agf, tile_stride, y10_tile_stride, &sv, true);
                                        const auto& sc = sl_csr.scalars[st];
                                        if (sc.w_rtd!=0) sv+=Real(sc.w_rtd)*ctd_all[((ydl<=9)?(CG_RUN_BASE+2):CG_RUN_TD_L)*N_SDTO+u];
                                        if (sc.w_ptd!=0) sv+=Real(sc.w_ptd)*ctd_all[((ydl<=9)?(CG_PAS_BASE+2):CG_PAS_TD_L)*N_SDTO+u];
                                        for (int32_t g=0;g<N_AG;++g){ if (sc.w_td_ag[g]!=0) sv+=Real(sc.w_td_ag[g])*ctd_ag_tm[g*N_SDTO+u]; if (sc.w_saf_ag[g]!=0) sv+=Real(sc.w_saf_ag[g])*csf_ag_tm[g*N_SDTO+u]; }
                                        if (sc.w_pp6!=0) sv+=Real(sc.w_pp6)*cp6_all[(CG_PAS_BASE+6)*N_SDTO+u];
                                        if (sc.w_int_tb!=0) { Real tb=0; for (int k=0;k<int_tb_m1.n;++k) tb+=Real(int_tb_m1.w[k])*c10_fo_all[(CG_PAS_BASE+7)*y10_tile_stride+size_t(int_tb_m1.iy[k])*BLOCK_U+j]; sv+=Real(sc.w_int_tb)*tb; }
                                        if (sc.w_int_fld!=0) sv+=Real(sc.w_int_fld)*e_int_tile[size_t(iy)*BLOCK_U+j];
                                        if (sc.w_rfum!=0) sv+=Real(sc.w_rfum)*e_rfum_tile[size_t(iy)*BLOCK_U+j];
                                        if (sc.w_pfum!=0) sv+=Real(sc.w_pfum)*e_pfum_tile[size_t(iy)*BLOCK_U+j];
                                        if (sc.w_dpi!=0) sv+=Real(sc.w_dpi)*e_dpi_tile[size_t(iy)*BLOCK_U+j];
                                        double sd_b = double(sv);
                                        if (use_pen_clk) {
                                            Real dp_r = 0;
                                            pen_delta_tile(fm.pen_off_csr[1], st, AG_EXT, cpen_acc, j, 1, Real(pc * rb[0]), &dp_r);
                                            pen_delta_tile(fm.pen_def_csr[1], st, AG_EXT, cpen_acc, j, 1, Real(pc * rb[1]), &dp_r);
                                            sd_b = std::clamp(sd_b + dp_pre + double(dp_r), 0.0, 1.0);
                                        }
                                        qsl_b[bt] = sd_b + (p_slide_stop * sc.w_rtd) * (sl_sp_val - rtd);
                                    } else {
                                        qsl_b[bt]=qr_b[bt]+(p_slide_stop*pc*rb[2])*(sl_sp_val-rtd);
                                    }
                                }
                            }
                            const double* q_emp=inp->p_box_grid+(qr*N_ST+st)*3;
                            qo.q_stop[0]=q_emp[0]*qr_b[0]+q_emp[1]*qr_b[1]+q_emp[2]*qr_b[2];
                            qo.q_stop[1]=q_emp[0]*qp_b[0]+q_emp[1]*qp_b[1]+q_emp[2]*qp_b[2];
                            qo.q_stop[2]=legal[2]?double(q_fg):-1.0; qo.q_stop[3]=double(q_pt);
                            qo.q_stop[4]=legal[4]?double(q_kn):-1.0; qo.q_stop[5]=legal[5]?(q_emp[0]*qsl_b[0]+q_emp[1]*qsl_b[1]+q_emp[2]*qsl_b[2]):-1.0;
                            qo.q_stop[6]=legal[6]?(q_emp[0]*qsl_b[0]+q_emp[1]*qsl_b[1]+q_emp[2]*qsl_b[2]):-1.0;
                            int32_t leg_acts[N_ACT], m=0; double M[N_ACT*3], mc[N_ACT];
                            for (int32_t a=0;a<N_ACT;++a){ if(!legal[a])continue; int r=m++; leg_acts[r]=a;
                                if(a==0){for(int b=0;b<3;++b)M[r*3+b]=qr_b[b];mc[r]=cfg->p_td_concede*rtd+(1.0-cfg->p_td_concede)*qr_b[1];}
                                else if(a==1){for(int b=0;b<3;++b)M[r*3+b]=qp_b[b];mc[r]=cfg->p_td_concede*rtd+(1.0-cfg->p_td_concede)*qp_b[1];}
                                else if(a==2){for(int b=0;b<3;++b)M[r*3+b]=double(q_fg);mc[r]=double(q_fg);}
                                else if(a==3){for(int b=0;b<3;++b)M[r*3+b]=double(q_pt);mc[r]=double(q_pt);}
                                else if(a==4){for(int b=0;b<3;++b)M[r*3+b]=double(q_kn);mc[r]=double(q_kn);}
                                else{for(int b=0;b<3;++b)M[r*3+b]=qsl_b[b];mc[r]=cfg->p_td_concede*(p_slide_stop*sl_sp_val+(1.0-p_slide_stop)*rtd)+(1.0-cfg->p_td_concede)*qsl_b[1];}
                            }
                            double veq,peq[N_ACT]={},qeq[4]={},gap=0.0;
                            solve_kl_zero_sum(M,m,3,q_emp,cfg->lambda_kl,use_concede?1:0,mc,veq,peq,qeq,gap);
                            for (int32_t r=0;r<m;++r) qo.pi_off[leg_acts[r]]=peq[r];
                            for (int32_t jj=0;jj<4;++jj) qo.pi_def[jj]=qeq[jj];
                            qo.exploit_gap=gap;
                        }
                    }
                }
                if (is_sym) std::memcpy(get_tile(ti, 1, 0, tile), get_tile(ti, 0, 0, tile), tile_stride * sizeof(Real));

                // STEP 4B (runs immediately on the same tile! st-blocked & di-outer for sequential streaming!)
                auto _t4b0 = clk_now();
                Real* v_run_out = get_tile(ti, tm, 1, tile);
                const bool need_q1 = (t_sec > 360);
                const bool need_q2 = (!need_q1 && u1 > SD_POS_U);
                const bool need_q3 = (!need_q1 && u0 < SD_POS_U);
                const int32_t j_q3_hi = need_q3 ? std::min(tlen, SD_POS_U - u0) : 0;
                const int32_t j_q2_lo = need_q2 ? std::max(0, SD_POS_U - u0) : tlen;
                constexpr int32_t ST_BLK = IS_F32 ? 16 : 8;

                // Precompute hoisted tile pointers for fixed-delay / spike slices once per (ti, tm, tile)
                const Real* bl_tiles[4];
                const Real* oto_tiles[4];
                const Real* dto_tiles[4];
                const Real* sp_tiles[DEAD_CLK_LEN];
                for (int32_t r = 0; r < tiw_bl.n; ++r)  bl_tiles[r]  = get_tile(tiw_bl.ti[r], tm, 0, tile);
                for (int32_t r = 0; r < tiw_oto.n; ++r) oto_tiles[r] = get_tile(tiw_oto.ti[r], tm, 0, tile);
                for (int32_t r = 0; r < tiw_dto.n; ++r) dto_tiles[r] = get_tile(tiw_dto.ti[r], tm, 0, tile);
                for (int32_t si = 0; si < n_sp_u; ++si) sp_tiles[si] = get_tile(sp_u_tir[si], tm, 0, tile);

                #pragma omp parallel for schedule(static)
                for (int32_t st0 = 0; st0 < N_ST; st0 += ST_BLK) {
                    const int32_t cnt = std::min(ST_BLK, N_ST - st0);
                    Real v_t2[ST_BLK][3][BLOCK_U] = {};
                    Real v_t3[ST_BLK][3][BLOCK_U] = {};

                    if (!use_runoff) {
                        for (int32_t di = 0; di < n_dc_tir; ++di) {
                            const Real* sr_base = get_tile(dc_tir_list[di], tm, 0, tile) + size_t(st0) * BLOCK_U;
                            if (need_q1) {
                                const Real w0 = dc_tir_w[1][0][di], w1 = dc_tir_w[1][1][di], w2 = dc_tir_w[1][2][di];
                                if (w0 == Real(0) && w1 == Real(0) && w2 == Real(0)) continue;
                                for (int32_t s = 0; s < cnt; ++s) {
                                    const Real* sr = sr_base + size_t(s) * BLOCK_U;
                                    Real* d0 = v_t2[s][0]; Real* d1 = v_t2[s][1]; Real* d2 = v_t2[s][2];
                                    #pragma omp simd
                                    for (int32_t j = 0; j < tlen; ++j) {
                                        Real x = sr[j];
                                        d0[j] += w0 * x;
                                        d1[j] += w1 * x;
                                        d2[j] += w2 * x;
                                    }
                                }
                            } else {
                                const Real w20 = need_q2 ? dc_tir_w[2][0][di] : Real(0);
                                const Real w21 = need_q2 ? dc_tir_w[2][1][di] : Real(0);
                                const Real w22 = need_q2 ? dc_tir_w[2][2][di] : Real(0);
                                const Real w30 = need_q3 ? dc_tir_w[3][0][di] : Real(0);
                                const Real w31 = need_q3 ? dc_tir_w[3][1][di] : Real(0);
                                const Real w32 = need_q3 ? dc_tir_w[3][2][di] : Real(0);
                                const bool do2 = (w20 != Real(0) || w21 != Real(0) || w22 != Real(0));
                                const bool do3 = (w30 != Real(0) || w31 != Real(0) || w32 != Real(0));
                                if (!do2 && !do3) continue;
                                for (int32_t s = 0; s < cnt; ++s) {
                                    const Real* sr = sr_base + size_t(s) * BLOCK_U;
                                    if (do3) {
                                        Real* d0 = v_t3[s][0]; Real* d1 = v_t3[s][1]; Real* d2 = v_t3[s][2];
                                        #pragma omp simd
                                        for (int32_t j = 0; j < j_q3_hi; ++j) {
                                            Real x = sr[j];
                                            d0[j] += w30 * x;
                                            d1[j] += w31 * x;
                                            d2[j] += w32 * x;
                                        }
                                    }
                                    if (do2) {
                                        Real* d0 = v_t2[s][0]; Real* d1 = v_t2[s][1]; Real* d2 = v_t2[s][2];
                                        #pragma omp simd
                                        for (int32_t j = j_q2_lo; j < tlen; ++j) {
                                            Real x = sr[j];
                                            d0[j] += w20 * x;
                                            d1[j] += w21 * x;
                                            d2[j] += w22 * x;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int32_t ki = 0; ki < n_dc_k; ++ki) {
                            int32_t k = dc_k_list[ki];
                            Real w20 = need_q2 ? dc_wk_map[2][0][k] : Real(0);
                            Real w21 = need_q2 ? dc_wk_map[2][1][k] : Real(0);
                            Real w22 = need_q2 ? dc_wk_map[2][2][k] : Real(0);
                            Real w30 = need_q3 ? dc_wk_map[3][0][k] : Real(0);
                            Real w31 = need_q3 ? dc_wk_map[3][1][k] : Real(0);
                            Real w32 = need_q3 ? dc_wk_map[3][2][k] : Real(0);
                            const bool do2 = (w20 != Real(0) || w21 != Real(0) || w22 != Real(0));
                            const bool do3 = (w30 != Real(0) || w31 != Real(0) || w32 != Real(0));
                            if (!do2 && !do3) continue;
                            int32_t ta = k_ta_arr[k];
                            for (int32_t s = 0; s < cnt; ++s) {
                                int32_t st = st0 + s;
                                const Real* vc_r = get_vro_row(ta, tm, st, tile);
                                if (do3) {
                                    Real* d0 = v_t3[s][0]; Real* d1 = v_t3[s][1]; Real* d2 = v_t3[s][2];
                                    #pragma omp simd
                                    for (int32_t j = 0; j < j_q3_hi; ++j) {
                                        Real x = vc_r[j];
                                        d0[j] += w30 * x; d1[j] += w31 * x; d2[j] += w32 * x;
                                    }
                                }
                                if (do2) {
                                    Real* d0 = v_t2[s][0]; Real* d1 = v_t2[s][1]; Real* d2 = v_t2[s][2];
                                    #pragma omp simd
                                    for (int32_t j = j_q2_lo; j < tlen; ++j) {
                                        Real x = vc_r[j];
                                        d0[j] += w20 * x; d1[j] += w21 * x; d2[j] += w22 * x;
                                    }
                                }
                            }
                        }
                    }

                    for (int32_t s = 0; s < cnt; ++s) {
                        int32_t st = st0 + s;
                        Real* out_row = v_run_out + size_t(st) * BLOCK_U;
                        int32_t dn = inp->state_down[st], st_sp = st_after_spike[st];
                        Real v_bl[BLOCK_U] = {}, v_oto[BLOCK_U] = {}, v_dto[BLOCK_U] = {}, v_spike[BLOCK_U] = {};
                        for (int32_t r = 0; r < tiw_bl.n; ++r)  axpy_n(v_bl,  bl_tiles[r]+size_t(st)*BLOCK_U, Real(tiw_bl.w[r]), tlen);
                        for (int32_t r = 0; r < tiw_oto.n; ++r) axpy_n(v_oto, oto_tiles[r]+size_t(st)*BLOCK_U, Real(tiw_oto.w[r]), tlen);
                        for (int32_t r = 0; r < tiw_dto.n; ++r) axpy_n(v_dto, dto_tiles[r]+size_t(st)*BLOCK_U, Real(tiw_dto.w[r]), tlen);
                        if (dn <= 3) {
                            for (int32_t si = 0; si < n_sp_u; ++si) {
                                int32_t dst_st = sp_u_flag[si] ? st_sp : st;
                                axpy_n(v_spike, sp_tiles[si]+size_t(dst_st)*BLOCK_U, sp_u_w[si], tlen);
                            }
                        }
                        // ZERO cross-tile boundaries: every complete sd row (16 floats) sits strictly inside [0..BLOCK_U)!
                        uint8_t* pr_dst = (mc_cap && tm == 0) ? (mc_cap->pi_run.data() + (size_t(ti) * N_ST + st) * N_SDTO + u0) : nullptr;
                        for (int32_t j = 0; j < tlen; ++j) {
                            int32_t ot = (j & 15) >> 2, dt = j & 3;
                            bool uq3 = (!need_q1 && (u0 + j) < SD_POS_U);
                            Real v0 = uq3 ? v_t3[s][0][j] : v_t2[s][0][j];
                            Real v1 = uq3 ? v_t3[s][1][j] : v_t2[s][1][j];
                            Real v2_raw = uq3 ? v_t3[s][2][j] : v_t2[s][2][j];
                            bool b38 = (v_bl[j] > v2_raw);
                            Real v2 = b38 ? v_bl[j] : v2_raw;
                            Real v3 = (ot > 0) ? (oto_2mw ? v_oto[j] : v_oto[j - 4]) : Real(-1);
                            Real v4 = (dn <= 3) ? v_spike[j] : Real(-1);
                            Real bh = v0; uint8_t bt = 0;
                            if (v1 > bh) { bh = v1; bt = 1; }
                            if (v2 > bh) { bh = v2; bt = 2; }
                            if (v3 > bh) { bh = v3; bt = 3; }
                            if (v4 > bh) { bh = v4; bt = 4; }
                            uint8_t def_to = 0;
                            if (dt > 0) {
                                Real vd = dto_2mw ? v_dto[j] : v_dto[j - 1];
                                Real dopt = (v3 > vd) ? v3 : vd;
                                if (dopt < bh) {
                                    out_row[j] = dopt;
                                    def_to = (vd > v3) ? 1 : 0;
                                    if (vd <= v3) bt = 3; // offense takes TO before defense
                                } else {
                                    out_row[j] = bh;
                                }
                            } else {
                                out_row[j] = bh;
                            }
                            if (pr_dst) {
                                pr_dst[j] = uint8_t((bt & 7) | ((bt == 2 && b38) ? 8 : 0) | (def_to ? 16 : 0));
                            }
                        }
                    }
                }
                if (is_sym) std::memcpy(get_tile(ti, 1, 1, tile), get_tile(ti, 0, 1, tile), tile_stride * sizeof(Real));
                tp_4B += clk_ms(_t4b0, clk_now());
            }
        }
        if (ti_max_exp > global_max_exploit) global_max_exploit = ti_max_exp;
        n_mode1_solved += ti_m1_cnt;

        auto _t4c0 = clk_now();
        compute_w_post_at(ti, t_sec);
        compute_scoring_vals_at(ti, t_sec);
        if (ft_out && ft_out->sd_count > 0) {
            for (int32_t si = 0; si < ft_out->sd_count; ++si) {
                int32_t sd = std::clamp(ft_out->sd_list[si], -SD_MAX, SD_MAX);
                int32_t s = sd + SD_MAX;
                int32_t s_opp = (N_SD - 1 - s);
                size_t base_to = (size_t(si) * n_t + size_t(ti)) * N_TO;
                size_t base_y = base_to * N_YDL;
                for (int32_t ot = 0; ot < 4; ++ot) {
                    for (int32_t dt = 0; dt < 4; ++dt) {
                        int32_t to = ot * 4 + dt;
                        int32_t u = s * N_TO + to;
                        int32_t u_opp = s_opp * N_TO + dt * 4 + ot;
                        if (ft_out->w_post_td)  ft_out->w_post_td[base_to + to]  = double(td_val_buf.data()[wp_idx(0, ti) + u]);
                        if (ft_out->w_post_fg)  ft_out->w_post_fg[base_to + to]  = double(fg_val_buf.data()[wp_idx(0, ti) + u]);
                        if (ft_out->w_post_saf) ft_out->w_post_saf[base_to + to] = double(saf_val_buf.data()[wp_idx(0, ti) + u]);
                        if (ft_out->v_opp_td)   ft_out->v_opp_td[base_to + to]   = double(p6_val_buf.data()[wp_idx(0, ti) + u]);
                        if (ft_out->v_opp_1st10) {
                            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                                int32_t st10 = fm.sm.st_1st10[iy];
                                ft_out->v_opp_1st10[base_y + size_t(to) * N_YDL + iy] = 1.0 - double(read_v_pt(ti, 1, 0, st10, u_opp));
                            }
                        }
                    }
                }
            }
        }
        tp_4C += clk_ms(_t4c0, clk_now());

        // Fill remaining query fields (v_stop, v_run, v_run_off, def_to_prob)
        for (const auto& qs : q_by_ti[ti]) {
            int32_t qi = qs.qi; auto& qm = qmeta[qi];
            int32_t tm = qm.tm, st = qm.st, sd = qm.sd_c, ot = qm.ot, dt = qm.dt;
            int32_t s = sd + SD_MAX, u = s * N_TO + ot * 4 + dt;
            auto& qo = qm.part[qs.r];
            qo.v_stop = double(read_v_pt(ti, tm, 0, st, u));
            qo.v_run  = double(read_v_pt(ti, tm, 1, st, u));
            qo.xp_wp  = double(xp_wp_buf.data()[wp_idx(tm, ti) + u]);
            qo.tpt_wp = double(tpt_wp_buf.data()[wp_idx(tm, ti) + u]);
            qo.pat_choice_wp = std::max(qo.xp_wp, qo.tpt_wp);
            qo.onside_wp = double(onside_wp_buf.data()[wp_idx(tm, ti) + u]);

            double dummy_vr = 0.0;
            eval_run_fields_at(t_sec, tm, st, sd, ot, dt, dummy_vr, qo.v_run_off, qo.def_to_prob);
            qm.done[qs.r] = true;
            finalize_query(qi);
        }
    }

    if (do_prof) {
        double m0_r_nnz = 0, m0_p_nnz = 0, m1_r_nnz = 0, m1_p_nnz = 0;
        int m0_bid[20] = {};
        if (!is_nash) {
            for (int q=1;q<=3;++q) { m0_r_nnz += fm.m0_run_csr[0][q].data.size(); m0_p_nnz += fm.m0_pas_csr[0][q].data.size(); }
            for (const auto& e : fm.m0_pas_csr[0][2].data) if (e.buf_id < 20) ++m0_bid[e.buf_id];
            m0_r_nnz /= 3.0 * N_ST; m0_p_nnz /= 3.0 * N_ST;
            std::fprintf(stderr, "[BID pas qr=2] ");
            for (int b=0;b<20;++b) if (m0_bid[b]) std::fprintf(stderr, "%d:%.1f ", b, double(m0_bid[b])/N_ST);
            std::fprintf(stderr, "\n");
        } else {
            for (int q=1;q<=3;++q) for (int bt=0;bt<3;++bt) {
                m1_r_nnz += fm.m1_run_csr[0][q][bt].data.size();
                m1_p_nnz += fm.m1_pas_csr[0][q][bt].data.size();
            }
            m1_r_nnz /= 9.0 * N_ST; m1_p_nnz /= 9.0 * N_ST;
            double dlt_r = 0, dlt_p = 0;
            for (int q=1;q<=3;++q) for (int d=0;d<2;++d) { dlt_r += fm.m1_run_dlt[0][q][d].data.size(); dlt_p += fm.m1_pas_dlt[0][q][d].data.size(); }
            std::fprintf(stderr, "[M1_DLT] avg=(%.1f,%.1f) vs full=(%.1f,%.1f)\n", dlt_r/(6.0*N_ST), dlt_p/(6.0*N_ST), m1_r_nnz, m1_p_nnz);
        }
        std::fprintf(stderr, "[PROF fp=%d n_t=%d mode=%d] build=%.1fms A=%.1fms B=%.1fms 4A=%.1fms 4B=%.1fms 4C=%.1fms | m0_nnz=(%.1f,%.1f) m1_gain_nnz=(%.1f,%.1f)\n",
                     IS_F32 ? 32 : 64, n_t, cfg->solver_mode, tp_build, tp_A, tp_B, tp_4A, tp_4B, tp_4C, m0_r_nnz, m0_p_nnz, m1_r_nnz, m1_p_nnz);
        if (is_nash) std::fprintf(stderr, "[KL_STATS] triv=%lld domc=%lld domv=%lld pure=%lld ftrl=%lld fw=%lld\n",
                                  (long long)kl_triv,(long long)kl_domc,(long long)kl_domv,(long long)kl_pure,(long long)kl_ftrl,(long long)kl_fw);
    }
    if (w_post_out != nullptr) for (size_t i = 0; i < w_post_buf.n; ++i) w_post_out[i] = double(w_post_buf.data()[i]);
    if (max_exploit_out) *max_exploit_out = global_max_exploit;
    if (stats_out) {
        stats_out[0] = ot_wp0; stats_out[1] = ot_w; stats_out[2] = ot_l; stats_out[3] = ot_t;
        stats_out[4] = double(n_mode1_solved); stats_out[5] = double(n_t);
    }
    return 0;
}

} // namespace

// ============================================================================
// Exported C-ABI Entry Points
// ============================================================================

extern "C" {

void solve_zero_sum_batch_c(
    const double* M, int32_t N, int32_t m, int32_t n, double tol,
    double* v_out, double* pi_off_out, double* pi_def_out,
    double* max_gap_out, int32_t* counts_out
) {
    int32_t n_sad = 0, n_rm = 0, n_lp = 0;
    double max_gap = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:n_sad,n_rm,n_lp) reduction(max:max_gap)
    for (int32_t i = 0; i < N; ++i) {
        double gap = 0.0;
        int32_t path = solve_zero_sum_single(M + size_t(i)*m*n, m, n, tol, v_out[i], pi_off_out + size_t(i)*m, pi_def_out + size_t(i)*n, gap);
        if (path == 0) ++n_sad; else if (path == 1) ++n_rm; else ++n_lp;
        if (gap > max_gap) max_gap = gap;
    }
    if (max_gap_out) *max_gap_out = max_gap;
    if (counts_out) { counts_out[0] = n_sad; counts_out[1] = n_rm; counts_out[2] = n_lp; }
}

void compute_ot_wp_c(
    double pregame_wp, double total_line, int32_t is_postseason, int32_t reg_ot_both_poss,
    double* wp_tm0_out, double* p_win_out, double* p_loss_out, double* p_tie_out
) {
    double wp0, w, l, t;
    solve_ot_markov(pregame_wp, total_line, is_postseason, reg_ot_both_poss, wp0, w, l, t);
    if (wp_tm0_out) *wp_tm0_out = wp0;
    if (p_win_out) *p_win_out = w;
    if (p_loss_out) *p_loss_out = l;
    if (p_tie_out) *p_tie_out = t;
}

void* create_workspace_c() {
    return new SolverWorkspace();
}

void destroy_workspace_c(void* ws) {
    delete static_cast<SolverWorkspace*>(ws);
}

int32_t solve_clock_game_ws_c(
    void* ws_ptr,
    const SolverInputs* inp, const SolverConfig* cfg,
    const QueryRow* queries, int32_t n_queries, QueryOut* q_out,
    double* w_post_out, double* conservation_max_err_out,
    double* max_exploit_out, double* stats_out
) {
    SolverWorkspace* ws = static_cast<SolverWorkspace*>(ws_ptr);
    if (!ws || !inp || !cfg) return -1;
    if (cfg->use_fp32 != 0)
        return run_solver_impl<float>(ws, inp, cfg, queries, n_queries, q_out, w_post_out, conservation_max_err_out, max_exploit_out, stats_out);
    return run_solver_impl<double>(ws, inp, cfg, queries, n_queries, q_out, w_post_out, conservation_max_err_out, max_exploit_out, stats_out);
}

int32_t solve_clock_game_c(
    const SolverInputs* inp, const SolverConfig* cfg,
    const QueryRow* queries, int32_t n_queries, QueryOut* q_out,
    double* w_post_out, double* conservation_max_err_out,
    double* max_exploit_out, double* stats_out
) {
    SolverWorkspace ws;
    if (cfg->use_fp32 != 0)
        return run_solver_impl<float>(&ws, inp, cfg, queries, n_queries, q_out, w_post_out, conservation_max_err_out, max_exploit_out, stats_out);
    return run_solver_impl<double>(&ws, inp, cfg, queries, n_queries, q_out, w_post_out, conservation_max_err_out, max_exploit_out, stats_out);
}

int32_t extract_frozen_terminals_c(
    void* ws_ptr,
    const SolverInputs* inp, const SolverConfig* cfg,
    const int32_t* sd_list, int32_t sd_count,
    double* w_post_td_out, double* w_post_fg_out, double* w_post_saf_out,
    double* v_opp_td_out, double* v_opp_1st10_out,
    const QueryRow* queries, int32_t n_queries, QueryOut* q_out,
    double* conservation_max_err_out, double* max_exploit_out, double* stats_out
) {
    if (!inp || !cfg || !sd_list || sd_count <= 0) return -1;
    SolverWorkspace local_ws;
    SolverWorkspace* ws = ws_ptr ? static_cast<SolverWorkspace*>(ws_ptr) : &local_ws;
    FrozenTerminalsOut ft{sd_count, sd_list, w_post_td_out, w_post_fg_out, w_post_saf_out, v_opp_td_out, v_opp_1st10_out};
    if (cfg->use_fp32 != 0)
        return run_solver_impl<float>(ws, inp, cfg, queries, n_queries, q_out, nullptr, conservation_max_err_out, max_exploit_out, stats_out, nullptr, &ft);
    return run_solver_impl<double>(ws, inp, cfg, queries, n_queries, q_out, nullptr, conservation_max_err_out, max_exploit_out, stats_out, nullptr, &ft);
}

struct McStartState {
    int32_t t_sec;
    int32_t sd;
    int32_t o_to;
    int32_t d_to;
    int32_t st;
    int32_t clock_stopped;
};

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double crn_u(uint64_t gseed, uint32_t step, uint32_t ch) {
    uint64_t h = splitmix64(gseed ^ (uint64_t(step) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(ch) * 0xbf58476d1ce4e5b9ULL));
    return double(h >> 11) * (1.0 / 9007199254740992.0);
}

static inline int32_t draw_cdf_i32(const int32_t* vals, const double* cdf, int32_t n, double u) {
    for (int32_t i = 0; i < n - 1; ++i) if (u < cdf[i]) return vals[i];
    return vals[n - 1];
}

int32_t run_mc_recovery_c(
    const SolverInputs* inp,
    const SolverConfig* cfg,
    const McStartState* starts,
    int32_t n_sim,
    const double* emp_cdf,        // [4*3*4*3*5] CDF over {run,pass,fg,punt,kneel}
    uint64_t base_seed,
    int32_t max_steps,
    int32_t* y_out,               // [3 * n_sim]: win (0/1) for (solver, emp, naive)
    int32_t* act0_out,            // [3 * n_sim]: opening action taken (0..5, -1 if running start)
    int32_t* n_snaps_out,         // [3 * n_sim]: snaps simulated
    int32_t* n_diverge_out,       // [2]: count of games where pol1/pol2 diverged from solver
    double* v_solver_start_out,   // [n_sim]: exact DP oracle value at start state
    double* cons_err_out,
    double* ot_wp0_out
) {
    if (!inp || !cfg || !starts || n_sim <= 0 || !emp_cdf || !y_out) return -1;
    if (cfg->solver_mode != 0) return -2;

    const int32_t dt_mode = cfg->dt_mode;
    const int32_t ti_max = tsec_to_ti_max(cfg->t_max_sec, dt_mode);
    const int32_t n_t = ti_max + 1;
    const bool use_slide = (cfg->enable_slide != 0);
    const bool use_onside = (cfg->enable_onside != 0);
    const bool use_runoff_cfg = (cfg->enable_10s_runoff != 0);
    const int32_t off_delay = std::max(0, cfg->off_to_delay);
    const int32_t def_delay = std::max(0, cfg->def_to_delay);

    // 1. Solve Mode 0 DP once while capturing exact compact policy tables
    std::unique_ptr<SolverWorkspace> ws_ptr(new SolverWorkspace());
    SolverWorkspace& ws = *ws_ptr;
    McCapture cap;
    cap.ti_max = ti_max;
    const size_t full_sz = size_t(n_t) * N_ST * N_SDTO;
    cap.pi_stop.assign(full_sz, 0);
    cap.pi_run.assign(full_sz, 0);
    cap.onside_choice.assign(size_t(n_t) * N_SDTO, 0);
    cap.pat_choice.assign(size_t(n_t) * N_SDTO, 0);

    std::vector<QueryRow> q_rows(n_sim);
    std::vector<QueryOut> q_outs(n_sim);
    for (int32_t i = 0; i < n_sim; ++i) {
        q_rows[i] = {0, starts[i].t_sec, starts[i].sd, starts[i].o_to, starts[i].d_to, starts[i].st};
    }
    double cons_err = 0.0, max_exp = 0.0, stats[8] = {};
    int32_t rc = run_solver_impl<float>(&ws, inp, cfg, q_rows.data(), n_sim, q_outs.data(),
                                        nullptr, &cons_err, &max_exp, stats, &cap);
    if (rc != 0) return rc;
    if (cons_err_out) *cons_err_out = cons_err;
    const double ot_wp0 = stats[0];
    if (ot_wp0_out) *ot_wp0_out = ot_wp0;
    if (v_solver_start_out) {
        for (int32_t i = 0; i < n_sim; ++i)
            v_solver_start_out[i] = starts[i].clock_stopped ? q_outs[i].v_stop : q_outs[i].v_run;
    }

    const FactoredModel& fm = ws.fm;
    if (!fm.is_sym) return -3; // Monte Carlo recovery uses symmetric league-even surface

    // 2. Build exact sampling CDFs from the same FactoredModel & inputs used by the DP
    struct MDraw { double cp; int32_t dst; uint8_t code; };
    struct MRowCdf { std::vector<int32_t> off; std::vector<MDraw> items; };
    auto build_m_cdf = [&](const MergedActionCSR& csr) {
        MRowCdf out;
        out.off.reserve(N_ST + 1);
        out.off.push_back(0);
        for (int32_t st = 0; st < N_ST; ++st) {
            double acc = 0.0;
            for (int32_t idx = csr.offset[st]; idx < csr.offset[st + 1]; ++idx) {
                const auto& e = csr.data[idx];
                if (e.prob <= 0.0) continue;
                acc += e.prob;
                out.items.push_back({acc, e.dst, e.buf_id});
            }
            const auto& sc = csr.scalars[st];
            auto push_sc = [&](double p, uint8_t code) {
                if (p <= 0.0) return;
                acc += p;
                out.items.push_back({acc, 0, code});
            };
            push_sc(sc.w_rtd, 30);
            push_sc(sc.w_ptd, 31);
            for (int32_t g = 0; g < N_AG; ++g) push_sc(sc.w_td_ag[g], uint8_t(32 + g));
            for (int32_t g = 0; g < N_AG; ++g) push_sc(sc.w_saf_ag[g], uint8_t(37 + g));
            push_sc(sc.w_pp6, 42);
            push_sc(sc.w_int_tb, 43);
            push_sc(sc.w_int_fld, 44);
            push_sc(sc.w_rfum, 45);
            push_sc(sc.w_pfum, 46);
            push_sc(sc.w_dpi, 47);
            if (!out.items.empty() && acc > 0.0) {
                int32_t b0 = out.off.back();
                double inv = 1.0 / acc;
                for (int32_t k = b0; k < int32_t(out.items.size()); ++k) out.items[k].cp *= inv;
                out.items.back().cp = 1.0;
            }
            out.off.push_back(int32_t(out.items.size()));
        }
        return out;
    };

    MRowCdf mc_run[N_QR], mc_pas[N_QR], mc_sl[N_QR];
    std::vector<double> pen_acc_frac[3][N_QR];
    for (int32_t qr = 1; qr <= 3; ++qr) {
        if (fm.m0_run_csr[0][qr].offset.size() < size_t(N_ST + 1) ||
            fm.m0_pas_csr[0][qr].offset.size() < size_t(N_ST + 1)) continue;
        mc_run[qr] = build_m_cdf(fm.m0_run_csr[0][qr]);
        mc_pas[qr] = build_m_cdf(fm.m0_pas_csr[0][qr]);
        if (fm.has_sl_decel && fm.m0_sl_csr[0][qr].offset.size() >= size_t(N_ST + 1)) {
            mc_sl[qr] = build_m_cdf(fm.m0_sl_csr[0][qr]);
        }
        pen_acc_frac[0][qr].assign(N_ST, 0.0);
        pen_acc_frac[1][qr].assign(N_ST, 0.0);
        pen_acc_frac[2][qr].assign(N_ST, 0.0);
        for (int32_t st = 0; st < N_ST; ++st) {
            int32_t iy = fm.st_iy[st];
            double pc = inp->p_pre_grid[(qr * N_ST + st) * 3 + 0];
            const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_RUN_BR;
            const double* pb = fm.p_pas_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_PAS_BR;
            double p_dpi = inp->pen_dpi_pass_grid[iy];
            double pr_acc = pc * (rb[0] + rb[1]);
            double pp_acc = pc * (pb[0] + pb[1] * (1.0 - p_dpi));
            double sr = 0.0, sp = 0.0, ssl = 0.0;
            for (int32_t idx = fm.m0_run_csr[0][qr].offset[st]; idx < fm.m0_run_csr[0][qr].offset[st + 1]; ++idx) {
                uint8_t b = fm.m0_run_csr[0][qr].data[idx].buf_id;
                if (b == AG_EXT || b == (11 + AG_EXT)) sr += fm.m0_run_csr[0][qr].data[idx].prob;
            }
            for (int32_t idx = fm.m0_pas_csr[0][qr].offset[st]; idx < fm.m0_pas_csr[0][qr].offset[st + 1]; ++idx) {
                uint8_t b = fm.m0_pas_csr[0][qr].data[idx].buf_id;
                if (b == AG_EXT || b == (11 + AG_EXT)) sp += fm.m0_pas_csr[0][qr].data[idx].prob;
            }
            if (fm.has_sl_decel && fm.m0_sl_csr[0][qr].offset.size() >= size_t(N_ST + 1)) {
                for (int32_t idx = fm.m0_sl_csr[0][qr].offset[st]; idx < fm.m0_sl_csr[0][qr].offset[st + 1]; ++idx) {
                    uint8_t b = fm.m0_sl_csr[0][qr].data[idx].buf_id;
                    if (b == AG_EXT || b == (11 + AG_EXT)) ssl += fm.m0_sl_csr[0][qr].data[idx].prob;
                }
            }
            pen_acc_frac[0][qr][st] = (sr > 1e-12) ? std::clamp(pr_acc / sr, 0.0, 1.0) : 0.0;
            pen_acc_frac[1][qr][st] = (sp > 1e-12) ? std::clamp(pp_acc / sp, 0.0, 1.0) : 0.0;
            pen_acc_frac[2][qr][st] = (ssl > 1e-12) ? std::clamp(pr_acc / ssl, 0.0, 1.0) : 0.0;
        }
    }

    struct CDraw { double cp; int32_t dst; int8_t kind; };
    struct CRowCdf { std::vector<int32_t> off; std::vector<CDraw> items; };
    auto build_c_cdf = [&](const CompactCSR& csr, int32_t n_rows) {
        CRowCdf out;
        out.off.reserve(n_rows + 1);
        out.off.push_back(0);
        for (int32_t r = 0; r < n_rows; ++r) {
            double acc = 0.0;
            for (int32_t idx = csr.offset[r]; idx < csr.offset[r + 1]; ++idx) {
                const auto& e = csr.data[idx];
                if (e.prob <= 0.0) continue;
                acc += e.prob;
                out.items.push_back({acc, e.dst, e.kind});
            }
            if (!out.items.empty() && acc > 0.0) {
                int32_t b0 = out.off.back();
                double inv = 1.0 / acc;
                for (int32_t k = b0; k < int32_t(out.items.size()); ++k) out.items[k].cp *= inv;
                out.items.back().cp = 1.0;
            }
            out.off.push_back(int32_t(out.items.size()));
        }
        return out;
    };
    CRowCdf cc_kneel = build_c_cdf(fm.kneel_csr, N_ST);
    CRowCdf cc_punt  = build_c_cdf(fm.punt_iy_csr, N_YDL);
    CRowCdf cc_fgb   = build_c_cdf(fm.fg_blk_iy_csr, N_YDL);
    CRowCdf cc_int   = build_c_cdf(fm.int_iy_csr, N_YDL);
    CRowCdf cc_fum0  = build_c_cdf(fm.fum_iy_csr[0], N_YDL);
    CRowCdf cc_fum1  = build_c_cdf(fm.fum_iy_csr[1], N_YDL);
    CRowCdf cc_dpi   = build_c_cdf(fm.dpi_iy_csr, N_YDL);

    // Pre-build pre-snap +/-5yd spot mapping tables
    int32_t st_after_spike[N_ST], st_po[N_ST], st_pd[N_ST], st_sl[N_ST];
    bool st_sl_flip[N_ST];
    int32_t st_fs[N_ST];
    for (int32_t st = 0; st < N_ST; ++st) {
        int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st];
        st_after_spike[st] = (dn <= 3) ? fm.sm.map(ydl, dn + 1, tg).st[0] : st;
        int32_t e_o = apply_half_the_distance(ydl, -5), yo = std::clamp(ydl - e_o, 1, 99);
        st_po[st] = fm.sm.map(yo, dn, std::min(yo, std::min(20, tg + (-e_o)))).st[0];
        st_fs[st] = st_po[st];
        int32_t e_d = apply_half_the_distance(ydl, 5), yd = std::max(1, ydl - e_d);
        st_pd[st] = (e_d >= tg) ? fm.sm.st_1st10[fm.sm.map_1st10(yd).iy[0]]
                                : fm.sm.map(yd, dn, std::min(yd, std::max(1, tg - e_d))).st[0];
        int32_t new_dn = (tg <= ydl - 1) ? 1 : ((dn == 4) ? 1 : dn + 1);
        bool flp = (tg > ydl - 1 && dn == 4);
        st_sl_flip[st] = flp;
        st_sl[st] = flp ? fm.sm.st_1st10[fm.sm.map_1st10(99).iy[0]]
                        : fm.sm.map(1, new_dn, 1).st[0];
    }

    // Clock CDFs (matching DP build_clock_pmf_group verbatim)
    auto to_cdf = [](const int32_t* ks, const double* ws, int32_t nz, int32_t* out_k, double* out_c) -> int32_t {
        if (nz <= 0) { out_k[0] = 0; out_c[0] = 1.0; return 1; }
        double acc = 0.0;
        for (int32_t i = 0; i < nz; ++i) { out_k[i] = ks[i]; acc += ws[i]; out_c[i] = acc; }
        if (acc > 0.0) { double inv = 1.0 / acc; for (int32_t i = 0; i < nz; ++i) out_c[i] *= inv; }
        out_c[nz - 1] = 1.0;
        return nz;
    };
    int32_t clk_n[N_CLK_GRP], clk_kv[N_CLK_GRP][ACT_CLK_LEN]; double clk_cv[N_CLK_GRP][ACT_CLK_LEN];
    int32_t ag_n[N_AG], ag_kv[N_AG][ACT_CLK_LEN]; double ag_cv[N_AG][ACT_CLK_LEN];
    int32_t agx_n[N_AG], agx_kv[N_AG][ACT_CLK_LEN]; double agx_cv[N_AG][ACT_CLK_LEN];
    {
        double pmf[N_CLK_GRP][ACT_CLK_LEN];
        int32_t cnz[N_CLK_GRP], ck[N_CLK_GRP][ACT_CLK_LEN]; double cw[N_CLK_GRP][ACT_CLK_LEN];
        int32_t anz[N_AG], ak[N_AG][ACT_CLK_LEN]; double aw[N_AG][ACT_CLK_LEN];
        int32_t xnz[N_AG], xk[N_AG][ACT_CLK_LEN]; double xw[N_AG][ACT_CLK_LEN];
        build_clock_pmf_group(inp, pmf, cnz, ck, cw, anz, ak, aw, xnz, xk, xw);
        for (int32_t g = 0; g < N_CLK_GRP; ++g) clk_n[g] = to_cdf(ck[g], cw[g], cnz[g], clk_kv[g], clk_cv[g]);
        for (int32_t a = 0; a < N_AG; ++a) {
            ag_n[a]  = to_cdf(ak[a], aw[a], anz[a], ag_kv[a], ag_cv[a]);
            agx_n[a] = to_cdf(xk[a], xw[a], xnz[a], agx_kv[a], agx_cv[a]);
        }
    }
    int32_t dead_n[3][4][5] = {}, dead_kv[3][4][5][DEAD_CLK_LEN] = {}; double dead_cv[3][4][5][DEAD_CLK_LEN] = {};
    for (int32_t tm_m = 0; tm_m < 3; ++tm_m) {
        for (int32_t qr = 0; qr < 4; ++qr) {
            for (int32_t cb = 0; cb < 5; ++cb) {
                const double* src = inp->dead_clk_pmf + ((tm_m * 4 + qr) * 5 + cb) * DEAD_CLK_LEN;
                double s = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) s += std::max(0.0, src[k]);
                int32_t nz = 0; int32_t tk[DEAD_CLK_LEN]; double tw[DEAD_CLK_LEN];
                if (s > 0.0) {
                    double inv = 1.0 / s;
                    for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                        double w = std::max(0.0, src[k]) * inv;
                        if (w > 1e-12) { tk[nz] = k; tw[nz] = w; ++nz; }
                    }
                }
                dead_n[tm_m][qr][cb] = to_cdf(tk, tw, nz, dead_kv[tm_m][qr][cb], dead_cv[tm_m][qr][cb]);
            }
        }
    }
    int32_t sp_n = 0, sp_kv[DEAD_CLK_LEN] = {}; double sp_cv[DEAD_CLK_LEN] = {};
    {
        double s = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) s += std::max(0.0, inp->spike_clk_pmf[k]);
        int32_t tk[DEAD_CLK_LEN]; double tw[DEAD_CLK_LEN];
        if (s > 0.0) {
            double inv = 1.0 / s;
            for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                double w = std::max(0.0, inp->spike_clk_pmf[k]) * inv;
                if (w > 1e-12) { tk[sp_n] = k; tw[sp_n] = w; ++sp_n; }
            }
        }
        sp_n = to_cdf(tk, tw, sp_n, sp_kv, sp_cv);
    }
    int32_t pen_n[3] = {}, pen_kv[3][DEAD_CLK_LEN] = {}; double pen_cv[3][DEAD_CLK_LEN] = {};
    if (inp->dead_clk_pen_pmf) {
        for (int32_t pr = 0; pr < 3; ++pr) {
            const double* src = inp->dead_clk_pen_pmf + pr * DEAD_CLK_LEN;
            double s = 0.0; for (int k = 0; k < DEAD_CLK_LEN; ++k) s += std::max(0.0, src[k]);
            double inv = (s > 0.0) ? (1.0 / s) : 1.0;
            int32_t nz = 0; int32_t tk[DEAD_CLK_LEN]; double tw[DEAD_CLK_LEN];
            for (int k = 0; k < DEAD_CLK_LEN; ++k) {
                double w = std::max(0.0, src[k]) * inv;
                if (w > 1e-12) { tk[nz] = (pr == 2) ? std::min(DEAD_CLK_LEN - 1, k + 7) : k; tw[nz] = w; ++nz; }
            }
            if (nz == 0) { tk[0] = (pr == 2) ? 7 : 0; tw[0] = 1.0; nz = 1; }
            pen_n[pr] = to_cdf(tk, tw, nz, pen_kv[pr], pen_cv[pr]);
        }
    }

    // Kickoff CDF
    struct KoDraw { double cp; int32_t k; int32_t iy; int8_t type; }; // 0=reg, 1=ret_td, 2=fum_lost
    std::vector<KoDraw> ko_cdf;
    {
        double acc = 0.0;
        for (int32_t k = 0; k <= MAX_KO_SEC; ++k) {
            for (int32_t yi = 0; yi < 99; ++yi) {
                double p = inp->ko_p_aim_sec_ydl[k * 99 + yi];
                if (p <= 1e-12) continue;
                auto m1 = fm.sm.map_1st10(yi + 1);
                for (int32_t r = 0; r < m1.n; ++r) {
                    acc += p * m1.w[r];
                    ko_cdf.push_back({acc, k, m1.iy[r], 0});
                }
            }
        }
        if (inp->ko_p_ret_td > 0.0) { acc += inp->ko_p_ret_td; ko_cdf.push_back({acc, inp->ko_ret_td_sec, 0, 1}); }
        if (inp->ko_p_fum_lost > 0.0) { acc += inp->ko_p_fum_lost; ko_cdf.push_back({acc, inp->ko_fum_sec, 0, 2}); }
        if (acc > 0.0) { double inv = 1.0 / acc; for (auto& d : ko_cdf) d.cp *= inv; ko_cdf.back().cp = 1.0; }
    }
    const int32_t st_saf_fk = fm.sm.st_1st10[fm.sm.map_1st10(65).iy[0]];
    const int32_t st_int_tb = fm.sm.st_1st10[fm.sm.map_1st10(80).iy[0]];
    const int32_t st_ons_rec = fm.sm.st_1st10[fm.sm.map_1st10(inp->onside_rec_ydl).iy[0]];
    const int32_t st_ons_fail = fm.sm.st_1st10[fm.sm.map_1st10(inp->onside_fail_opp_ydl).iy[0]];
    const int32_t st_ko_fum = fm.sm.st_1st10[fm.sm.map_1st10(std::clamp(100 - inp->ko_fum_rec_ydl, 1, 99)).iy[0]];

    // Helper: sample from MRowCdf / CRowCdf
    auto sample_m = [](const MRowCdf& rcdf, int32_t st, double u) -> MDraw {
        int32_t a = rcdf.off[st], b = rcdf.off[st + 1];
        if (b <= a) return {1.0, st, 0};
        for (int32_t i = a; i < b - 1; ++i) if (u < rcdf.items[i].cp) return rcdf.items[i];
        return rcdf.items[b - 1];
    };
    auto sample_c = [](const CRowCdf& rcdf, int32_t row, double u) -> CDraw {
        int32_t a = rcdf.off[row], b = rcdf.off[row + 1];
        if (b <= a) return {1.0, 0, 0};
        for (int32_t i = a; i < b - 1; ++i) if (u < rcdf.items[i].cp) return rcdf.items[i];
        return rcdf.items[b - 1];
    };
    auto ti_lookup = [&](int32_t t_sec) -> int32_t {
        if (t_sec <= 0) return 0;
        if (t_sec <= 120) return t_sec;
        if (dt_mode == 1) return std::min(ti_max, t_sec);
        if (dt_mode == 2 || t_sec <= 360) return std::min(ti_max, 120 + (t_sec - 120 + 1) / 2);
        return std::min(ti_max, 240 + (t_sec - 360 + 3) / 6);
    };
    auto apply_clk = [](int32_t& t_sec, int32_t& cs, int32_t k, bool want_stop) {
        int32_t tn = std::max(0, t_sec - k);
        if (t_sec > 120 && tn <= 120) { t_sec = 120; cs = 1; }
        else if (tn == 0) { t_sec = 0; cs = 1; }
        else { t_sec = tn; cs = want_stop ? 1 : 0; }
    };

    // 3. Paired CRN forward Q4 rollout loop across all 3 policies
    int32_t div_emp = 0, div_nav = 0;
    #pragma omp parallel for schedule(static) reduction(+:div_emp,div_nav)
    for (int32_t i = 0; i < n_sim; ++i) {
        uint64_t gseed = splitmix64(base_seed + uint64_t(i) * 0x9e3779b97f4a7c15ULL);
        for (int32_t pol = 0; pol < 3; ++pol) {
            int32_t tm = 0;
            int32_t t_sec = starts[i].t_sec;
            int32_t sd = starts[i].sd;
            int32_t o_to = starts[i].o_to;
            int32_t d_to = starts[i].d_to;
            int32_t st = starts[i].st;
            int32_t cs = starts[i].clock_stopped ? 1 : 0;
            int32_t first_act = -1;
            int32_t snaps = 0;
            bool ended = false;
            bool did_div = false;
            int32_t winner_orig = 0;

            auto flip_poss = [&]() {
                tm ^= 1; sd = -sd; std::swap(o_to, d_to);
            };
            auto finish_game = [&](int32_t cur_tm, int32_t cur_sd, uint32_t step) {
                if (cur_sd > 0) winner_orig = (cur_tm == 0) ? 1 : 0;
                else if (cur_sd < 0) winner_orig = (cur_tm == 0) ? 0 : 1;
                else {
                    double u_ot = crn_u(gseed, step, 8);
                    double p_win_cur = (cur_tm == 0) ? ot_wp0 : (1.0 - ot_wp0);
                    winner_orig = (u_ot < p_win_cur) ? ((cur_tm == 0) ? 1 : 0) : ((cur_tm == 0) ? 0 : 1);
                }
                ended = true;
            };
            auto do_kickoff = [&](uint32_t step) {
                for (int32_t ko_depth = 0; ko_depth < 2; ++ko_depth) {
                    if (t_sec <= 0) { finish_game(tm, sd, step + uint32_t(ko_depth)); return; }
                    int32_t ti = ti_lookup(t_sec);
                    int32_t sdc = std::clamp(sd, -SD_MAX, SD_MAX);
                    int32_t u = (sdc + SD_MAX) * N_TO + o_to * 4 + d_to;
                    bool kick_ons = (use_onside && sd < 0 && cap.onside_choice[size_t(ti) * N_SDTO + u] == 1);
                    double u_ko = crn_u(gseed, step + uint32_t(ko_depth), 7);
                    if (kick_ons) {
                        apply_clk(t_sec, cs, inp->onside_clock_sec, true);
                        if (t_sec <= 0) { finish_game(tm, sd, step + uint32_t(ko_depth) + 1); return; }
                        if (u_ko < inp->onside_p_rec) {
                            st = st_ons_rec;
                        } else {
                            flip_poss();
                            st = st_ons_fail;
                        }
                        return;
                    }
                    KoDraw kd = ko_cdf.back();
                    for (size_t idx = 0; idx + 1 < ko_cdf.size(); ++idx) {
                        if (u_ko < ko_cdf[idx].cp) { kd = ko_cdf[idx]; break; }
                    }
                    apply_clk(t_sec, cs, kd.k, true);
                    if (t_sec <= 0) { finish_game(tm, sd, step + uint32_t(ko_depth) + 1); return; }
                    if (kd.type == 0) {
                        flip_poss();
                        st = fm.sm.st_1st10[kd.iy];
                        return;
                    } else if (kd.type == 1) {
                        // Return TD by receiving team: match DP compute_w_post_at (sd - 7 from kicking team,
                        // i.e. +7 for return team, then return team kicks off with depth guard ko_depth < 2).
                        flip_poss();
                        sd += 7;
                        if (t_sec <= 0) { finish_game(tm, sd, step + uint32_t(ko_depth) + 1); return; }
                        if (ko_depth == 0) {
                            continue;
                        }
                        flip_poss();
                        st = fm.sm.st_1st10[fm.sm.map_1st10(inp->ko_tb_ydl).iy[0]];
                        return;
                    } else {
                        st = st_ko_fum;
                        return;
                    }
                }
            };
            auto do_td = [&](uint32_t step) {
                int32_t sdc_pre = std::clamp(sd, -SD_MAX, SD_MAX);
                sd += 6;
                if (t_sec <= 0) {
                    if (sd > 0 || sd < -2) { finish_game(tm, sd, step); return; }
                    int32_t u = (sdc_pre + SD_MAX) * N_TO + o_to * 4 + d_to;
                    bool go2 = (cap.pat_choice[u] == 1);
                    double ut = crn_u(gseed, step, 6);
                    const double* tp = go2 ? inp->tpt_probs : inp->pat_probs;
                    if (ut < tp[0]) sd += (go2 ? 2 : 1);
                    else if (ut >= tp[0] + tp[1]) sd -= 2;
                    finish_game(tm, sd, step);
                    return;
                }
                int32_t ti = ti_lookup(t_sec);
                int32_t u = (sdc_pre + SD_MAX) * N_TO + o_to * 4 + d_to;
                bool go2 = (cap.pat_choice[size_t(ti) * N_SDTO + u] == 1);
                double ut = crn_u(gseed, step, 6);
                const double* tp = go2 ? inp->tpt_probs : inp->pat_probs;
                if (ut < tp[0]) sd += (go2 ? 2 : 1);
                else if (ut >= tp[0] + tp[1]) sd -= 2;
                do_kickoff(step);
            };
            auto do_safety = [&](uint32_t step) {
                sd -= 2;
                if (t_sec <= 0) { finish_game(tm, sd, step); return; }
                apply_clk(t_sec, cs, 5, true);
                if (t_sec <= 0) { finish_game(tm, sd, step); return; }
                flip_poss();
                st = st_saf_fk;
            };
            auto do_fg_make = [&](uint32_t step) {
                sd += 3;
                if (t_sec <= 0) { finish_game(tm, sd, step); return; }
                do_kickoff(step);
            };

            auto apply_compact_out = [&](const CDraw& cd, int32_t cg, uint32_t step) {
                int32_t k = draw_cdf_i32(clk_kv[cg], clk_cv[cg], clk_n[cg], crn_u(gseed, step, 3));
                bool oob_all_stop = (t_sec <= 300);
                double p_os = oob_all_stop ? 1.0 : inp->oob_stop_rates[1];
                if (cd.kind == 8) { apply_clk(t_sec, cs, k, true); do_td(step); }
                else if (cd.kind == 9) { apply_clk(t_sec, cs, k, true); do_safety(step); }
                else if (cd.kind == 10) { apply_clk(t_sec, cs, k, true); flip_poss(); do_td(step); }
                else if (cd.kind == 11) { apply_clk(t_sec, cs, k, true); do_fg_make(step); }
                else if (cd.kind == 0) { apply_clk(t_sec, cs, k, true); st = cd.dst; }
                else if (cd.kind == 1) { apply_clk(t_sec, cs, k, true); st = fm.sm.st_1st10[cd.dst]; }
                else if (cd.kind == 3) { apply_clk(t_sec, cs, k, true); flip_poss(); st = fm.sm.st_1st10[cd.dst]; }
                else if (cd.kind == 4) { apply_clk(t_sec, cs, k, false); st = cd.dst; }
                else if (cd.kind == 5) { apply_clk(t_sec, cs, k, false); st = fm.sm.st_1st10[cd.dst]; }
                else if (cd.kind == 6) {
                    bool stop = (oob_all_stop || crn_u(gseed, step, 4) < p_os);
                    apply_clk(t_sec, cs, k, stop); st = cd.dst;
                } else if (cd.kind == 7) {
                    bool stop = (oob_all_stop || crn_u(gseed, step, 4) < p_os);
                    apply_clk(t_sec, cs, k, stop); st = fm.sm.st_1st10[cd.dst];
                }
            };

            for (int32_t step = 0; step < max_steps && !ended; ++step) {
                if (t_sec <= 0) { finish_game(tm, sd, uint32_t(step)); break; }
                int32_t ti = ti_lookup(t_sec);
                int32_t sdc = std::clamp(sd, -SD_MAX, SD_MAX);
                int32_t u = (sdc + SD_MAX) * N_TO + o_to * 4 + d_to;
                int32_t qr = get_qtr_regime(t_sec, sd);
                int32_t cb = get_clock_bucket(t_sec);
                int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];

                // Running clock phase (matched optimal tempo/TO across all 3 policies!)
                if (cs == 0) {
                    uint8_t pr = cap.pi_run[(size_t(ti) * N_ST + st) * N_SDTO + u];
                    int32_t bt = pr & 7;
                    bool b38 = (pr & 8) != 0;
                    bool dto = (pr & 16) != 0;
                    if (dto && d_to > 0) {
                        d_to -= 1;
                        apply_clk(t_sec, cs, def_delay, true);
                        continue;
                    }
                    if (bt == 3 && o_to > 0) {
                        o_to -= 1;
                        apply_clk(t_sec, cs, off_delay, true);
                        continue;
                    }
                    if (bt == 4 && dn <= 3) {
                        int32_t ksp = draw_cdf_i32(sp_kv, sp_cv, sp_n, crn_u(gseed, uint32_t(step), 5));
                        bool h2 = (t_sec > 120 && t_sec - ksp <= 120);
                        apply_clk(t_sec, cs, ksp, true);
                        if (!h2 && t_sec > 0) st = st_after_spike[st];
                        continue;
                    }
                    if (bt == 2 && b38) {
                        apply_clk(t_sec, cs, 38, true);
                        continue;
                    }
                    int32_t tm_m = std::clamp(bt, 0, 2);
                    int32_t kd = draw_cdf_i32(dead_kv[tm_m][qr][cb], dead_cv[tm_m][qr][cb], dead_n[tm_m][qr][cb],
                                              crn_u(gseed, uint32_t(step), 5));
                    bool use_ro = (use_runoff_cfg && t_sec <= 60);
                    double p_ro = use_ro ? inp->p_pre_grid[(qr * N_ST + st) * 3 + 1] : 0.0;
                    apply_clk(t_sec, cs, kd, true);
                    if (t_sec <= 0) { finish_game(tm, sd, uint32_t(step)); break; }
                    if (use_ro && p_ro > 0.0 && crn_u(gseed, uint32_t(step), 9) < p_ro) {
                        st = st_fs[st];
                        if (sd < 0 && o_to > 0) { o_to -= 1; cs = 1; }
                        else { apply_clk(t_sec, cs, 10, true); }
                        continue;
                    }
                    ti = ti_lookup(t_sec);
                    qr = get_qtr_regime(t_sec, sd);
                    ydl = inp->state_ydl[st]; dn = inp->state_down[st]; tg = inp->state_togo[st]; iy = fm.st_iy[st];
                }

                // Stopped-clock scrimmage action selection
                bool legal[N_ACT] = {true, true, ydl <= 60, true, ydl <= 95, use_slide && ydl >= 2 && ydl <= 15, use_slide && ydl == 1};
                int32_t a_sol = int32_t(cap.pi_stop[(size_t(ti) * N_ST + st) * N_SDTO + u]);
                int32_t act = a_sol;
                if (pol == 1) {
                    int32_t tgb = (tg <= 2) ? 0 : ((tg <= 6) ? 1 : 2);
                    int32_t ylb = (ydl <= 20) ? 0 : ((ydl <= 40) ? 1 : ((ydl <= 60) ? 2 : 3));
                    int32_t sdb = (sd <= -4) ? 0 : ((sd <= 3) ? 1 : 2);
                    const double* ec = emp_cdf + ((((dn - 1) * 3 + tgb) * 4 + ylb) * 3 + sdb) * 5;
                    double ue = crn_u(gseed, uint32_t(step), 0);
                    int32_t ea = 4;
                    for (int32_t k = 0; k < 4; ++k) if (ue < ec[k]) { ea = k; break; }
                    if (!legal[ea]) {
                        if (ea == 2) ea = (dn == 4) ? 3 : 1;
                        else if (ea == 4) ea = 0;
                        else ea = a_sol;
                    }
                    act = ea;
                    if (act != a_sol) did_div = true;
                } else if (pol == 2) {
                    if (dn == 4) act = (ydl > 40) ? 3 : (legal[2] ? 2 : 3);
                    else act = 0;
                    if (act != a_sol) did_div = true;
                }
                if (step == 0) first_act = act;
                snaps += 1;

                // Execute exact Study 1A transition for chosen action
                const bool use_pen_clk = (t_sec > 300) && (inp->dead_clk_pen_pmf != nullptr);
                const bool oob_all_stop = (t_sec <= 300);
                const double p_os = oob_all_stop ? 1.0 : inp->oob_stop_rates[1];

                if (act == 0 || act == 1 || act == 5 || act == 6) {
                    const int32_t is_p = (act == 1) ? 1 : 0;
                    const bool is_stop1_act = (act == 5 || act == 6);
                    const bool use_sl_decel_mc = (is_stop1_act && fm.has_sl_decel && mc_sl[qr].off.size() >= size_t(N_ST + 1));
                    const int32_t pen_idx = use_sl_decel_mc ? 2 : is_p;
                    const bool exact_ag = (t_sec <= 20);
                    MDraw md = sample_m(is_p ? mc_pas[qr] : (use_sl_decel_mc ? mc_sl[qr] : mc_run[qr]), st, crn_u(gseed, uint32_t(step), 1));
                    uint8_t c = md.code;
                    if (c < 27) {
                        int32_t ag = 0; bool stop = true; bool flp = false; int32_t dst_st = 0;
                        if (c < 5)       { ag = c;      stop = true;  flp = false; dst_st = md.dst; }
                        else if (c < 8)  { ag = c - 3;  stop = false; flp = false; dst_st = md.dst; }
                        else if (c < 11) { ag = c - 6;  stop = (oob_all_stop || crn_u(gseed, uint32_t(step), 4) < p_os); flp = false; dst_st = md.dst; }
                        else if (c < 16) { ag = c - 11; stop = true;  flp = false; dst_st = fm.sm.st_1st10[md.dst]; }
                        else if (c < 19) { ag = c - 14; stop = false; flp = false; dst_st = fm.sm.st_1st10[md.dst]; }
                        else if (c < 22) { ag = c - 17; stop = (oob_all_stop || crn_u(gseed, uint32_t(step), 4) < p_os); flp = false; dst_st = fm.sm.st_1st10[md.dst]; }
                        else             { ag = c - 22; stop = true;  flp = true;  dst_st = fm.sm.st_1st10[md.dst]; }

                        int32_t k = 0;
                        if (use_pen_clk && ag == AG_ZERO) {
                            double po = inp->p_pre_grid[(qr * N_ST + st) * 3 + 1];
                            double pd = inp->p_pre_grid[(qr * N_ST + st) * 3 + 2];
                            int32_t pr_i = (crn_u(gseed, uint32_t(step), 9) < po / std::max(po + pd, 1e-12)) ? 0 : 1;
                            k = draw_cdf_i32(pen_kv[pr_i], pen_cv[pr_i], pen_n[pr_i], crn_u(gseed, uint32_t(step), 3));
                            t_sec = std::max(120, t_sec - k); cs = 1;
                        } else if (use_pen_clk && (c == AG_EXT || c == (11 + AG_EXT)) && crn_u(gseed, uint32_t(step), 9) < pen_acc_frac[pen_idx][qr][st]) {
                            k = draw_cdf_i32(pen_kv[2], pen_cv[2], pen_n[2], crn_u(gseed, uint32_t(step), 3));
                            t_sec = std::max(120, t_sec - k); cs = 1;
                        } else {
                            k = exact_ag
                                ? draw_cdf_i32(agx_kv[ag], agx_cv[ag], agx_n[ag], crn_u(gseed, uint32_t(step), 3))
                                : draw_cdf_i32(ag_kv[ag], ag_cv[ag], ag_n[ag], crn_u(gseed, uint32_t(step), 3));
                            apply_clk(t_sec, cs, k, stop);
                        }
                        if (flp) flip_poss();
                        st = dst_st;
                    } else if (c == 30) {
                        const double p_sl_mc = std::clamp(inp->p_slide_stop_at_1, 0.0, 1.0);
                        if ((act == 5 || act == 6) && crn_u(gseed, uint32_t(step), 6) < p_sl_mc) {
                            int32_t k = exact_ag
                                ? draw_cdf_i32(agx_kv[AG_SHORT], agx_cv[AG_SHORT], agx_n[AG_SHORT], crn_u(gseed, uint32_t(step), 3))
                                : draw_cdf_i32(ag_kv[AG_SHORT], ag_cv[AG_SHORT], ag_n[AG_SHORT], crn_u(gseed, uint32_t(step), 3));
                            apply_clk(t_sec, cs, k, st_sl_flip[st]);
                            if (st_sl_flip[st]) flip_poss();
                            st = st_sl[st];
                        } else {
                            int32_t cg_rtd = (ydl <= 9) ? (CG_RUN_BASE + 2) : CG_RUN_TD_L;
                            int32_t k = draw_cdf_i32(clk_kv[cg_rtd], clk_cv[cg_rtd], clk_n[cg_rtd], crn_u(gseed, uint32_t(step), 3));
                            apply_clk(t_sec, cs, k, true);
                            do_td(uint32_t(step));
                        }
                    } else if (c == 31) {
                        int32_t cg_ptd = (ydl <= 9) ? (CG_PAS_BASE + 2) : CG_PAS_TD_L;
                        int32_t k = draw_cdf_i32(clk_kv[cg_ptd], clk_cv[cg_ptd], clk_n[cg_ptd], crn_u(gseed, uint32_t(step), 3));
                        apply_clk(t_sec, cs, k, true);
                        do_td(uint32_t(step));
                    } else if (c >= 32 && c < 37) {
                        int32_t ag = c - 32;
                        int32_t k = exact_ag
                            ? draw_cdf_i32(agx_kv[ag], agx_cv[ag], agx_n[ag], crn_u(gseed, uint32_t(step), 3))
                            : draw_cdf_i32(ag_kv[ag], ag_cv[ag], ag_n[ag], crn_u(gseed, uint32_t(step), 3));
                        apply_clk(t_sec, cs, k, true);
                        do_td(uint32_t(step));
                    } else if (c >= 37 && c < 42) {
                        int32_t ag = c - 37;
                        int32_t k = exact_ag
                            ? draw_cdf_i32(agx_kv[ag], agx_cv[ag], agx_n[ag], crn_u(gseed, uint32_t(step), 3))
                            : draw_cdf_i32(ag_kv[ag], ag_cv[ag], ag_n[ag], crn_u(gseed, uint32_t(step), 3));
                        apply_clk(t_sec, cs, k, true);
                        do_safety(uint32_t(step));
                    } else if (c == 42) {
                        int32_t k = draw_cdf_i32(clk_kv[CG_PAS_BASE + 6], clk_cv[CG_PAS_BASE + 6], clk_n[CG_PAS_BASE + 6], crn_u(gseed, uint32_t(step), 3));
                        apply_clk(t_sec, cs, k, true);
                        flip_poss();
                        do_td(uint32_t(step));
                    } else if (c == 43) {
                        int32_t k = draw_cdf_i32(clk_kv[CG_PAS_BASE + 7], clk_cv[CG_PAS_BASE + 7], clk_n[CG_PAS_BASE + 7], crn_u(gseed, uint32_t(step), 3));
                        apply_clk(t_sec, cs, k, true);
                        flip_poss();
                        st = st_int_tb;
                    } else if (c == 44) {
                        CDraw cd = sample_c(cc_int, iy, crn_u(gseed, uint32_t(step), 2));
                        apply_compact_out(cd, CG_PAS_BASE + 8, uint32_t(step));
                    } else if (c == 45) {
                        CDraw cd = sample_c(cc_fum0, iy, crn_u(gseed, uint32_t(step), 2));
                        apply_compact_out(cd, CG_RUN_BASE + 3, uint32_t(step));
                    } else if (c == 46) {
                        CDraw cd = sample_c(cc_fum1, iy, crn_u(gseed, uint32_t(step), 2));
                        apply_compact_out(cd, CG_PAS_BASE + 9, uint32_t(step));
                    } else if (c == 47) {
                        CDraw cd = sample_c(cc_dpi, iy, crn_u(gseed, uint32_t(step), 2));
                        apply_compact_out(cd, CG_PAS_BASE + 1, uint32_t(step));
                    }
                } else if (act == 2) {
                    double p_po = inp->fg_pen_rates[0], p_pd = inp->fg_pen_rates[1];
                    double ub = crn_u(gseed, uint32_t(step), 1);
                    if (ub < p_po) { st = st_po[st]; cs = 1; }
                    else if (ub < p_po + p_pd) { st = st_pd[st]; cs = 1; }
                    else {
                        double mk_d = fm.fg_make_adj[0][iy], ms_d = 1.0 - mk_d;
                        double bk_d = std::clamp(inp->fg_blk_rate[iy], 0.0, 1.0) * ms_d;
                        double us = crn_u(gseed, uint32_t(step), 2);
                        if (us < mk_d) {
                            int32_t k = draw_cdf_i32(clk_kv[CG_FG], clk_cv[CG_FG], clk_n[CG_FG], crn_u(gseed, uint32_t(step), 3));
                            apply_clk(t_sec, cs, k, true);
                            do_fg_make(uint32_t(step));
                        } else if (us < mk_d + bk_d) {
                            CDraw cd = sample_c(cc_fgb, iy, crn_u(gseed, uint32_t(step), 4));
                            apply_compact_out(cd, CG_FG, uint32_t(step));
                        } else {
                            int32_t k = draw_cdf_i32(clk_kv[CG_FG], clk_cv[CG_FG], clk_n[CG_FG], crn_u(gseed, uint32_t(step), 3));
                            apply_clk(t_sec, cs, k, true);
                            flip_poss();
                            st = fm.sm.st_1st10[fm.sm.map_1st10(inp->fg_miss_opp_ydl[iy]).iy[0]];
                        }
                    }
                } else if (act == 3) {
                    double po_d = std::clamp(inp->punt_p_pen_off[iy], 0.0, 0.25);
                    double pd_d = std::clamp(inp->punt_p_pen_def[iy], 0.0, 0.25);
                    double ub = crn_u(gseed, uint32_t(step), 1);
                    if (ub < po_d) { st = st_po[st]; cs = 1; }
                    else if (ub < po_d + pd_d) { st = st_pd[st]; cs = 1; }
                    else {
                        CDraw cd = sample_c(cc_punt, iy, crn_u(gseed, uint32_t(step), 2));
                        apply_compact_out(cd, CG_PUNT, uint32_t(step));
                    }
                } else if (act == 4) {
                    CDraw cd = sample_c(cc_kneel, st, crn_u(gseed, uint32_t(step), 1));
                    bool kn_2mw = (t_sec > 120 && t_sec - 2 <= 120);
                    int32_t k = kn_2mw ? (t_sec - 120) : 2;
                    if (cd.kind == 4) { apply_clk(t_sec, cs, k, false); st = cd.dst; }
                    else if (cd.kind == 5) { apply_clk(t_sec, cs, k, false); st = fm.sm.st_1st10[cd.dst]; }
                    else if (cd.kind == 3) { apply_clk(t_sec, cs, k, true); flip_poss(); st = fm.sm.st_1st10[cd.dst]; }
                    else { apply_clk(t_sec, cs, k, true); st = cd.dst; }
                }
            }
            if (!ended) finish_game(tm, sd, uint32_t(max_steps));
            if (pol == 1 && did_div) div_emp += 1;
            if (pol == 2 && did_div) div_nav += 1;
            y_out[pol * n_sim + i] = winner_orig;
            if (act0_out) act0_out[pol * n_sim + i] = first_act;
            if (n_snaps_out) n_snaps_out[pol * n_sim + i] = snaps;
        }
    }
    if (n_diverge_out) { n_diverge_out[0] = div_emp; n_diverge_out[1] = div_nav; }
    return 0;
}

int32_t map_state_c(
    const int32_t* ydl_grid, const int32_t* togo_grid, const int32_t* grid_to_state,
    int32_t ydl, int32_t down, int32_t togo, int32_t* st_out, double* w_out
) {
    SpatialMapper sm; sm.init(ydl_grid, togo_grid, grid_to_state);
    auto mr = sm.map(ydl, down, togo);
    for (int32_t k = 0; k < mr.n; ++k) { st_out[k] = mr.st[k]; w_out[k] = mr.w[k]; }
    return mr.n;
}

} // extern "C"
