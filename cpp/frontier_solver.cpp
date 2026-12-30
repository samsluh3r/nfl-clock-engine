// Study 4B Compiled C++20 + OpenMP 5-Channel Lagrangian Frontier & Equal-Capability Engine
// Pure C-ABI shared library (zero pybind11), called via ctypes.
// Reuses clock_solver_core.hpp for 100% shared FactoredModel, CSR transitions,
// SpatialMapper, TiInterp, and KL-regularized zero-sum solver (zero duplicated physics).
//
// 5-Channel Vector Vec5 = [P_TD, P_FG, EW_viable, Et_viable, W_total]:
//   - P_viable = P_TD            when sd <= -4 (FG still leaves offense trailing)
//   - P_viable = P_TD + P_FG     when sd >= -3 (FG ties/takes/extends lead)
//   - Offense maximizes UNCLIPPED J_lambda(v) = W_total + lambda * P_viable (NO [0,1] clamps!)
//   - Defense ALWAYS minimizes TRUE W_total (lambda_def = 0, NEVER J_lambda!)

#include "clock_solver_core.hpp"

#include <chrono>

namespace {
using namespace clock_core;

struct Vec5 {
    double d[5];
    static Vec5 zero() { return {{0.0, 0.0, 0.0, 0.0, 0.0}}; }
    static Vec5 w_only(double w) { return {{0.0, 0.0, 0.0, 0.0, w}}; }
};

static inline void v5_zero(Vec5& a) {
    a.d[0] = a.d[1] = a.d[2] = a.d[3] = a.d[4] = 0.0;
}

static inline void v5_axpy(Vec5& dst, const Vec5& src, double w) {
    dst.d[0] += w * src.d[0];
    dst.d[1] += w * src.d[1];
    dst.d[2] += w * src.d[2];
    dst.d[3] += w * src.d[3];
    dst.d[4] += w * src.d[4];
}

static inline void v5_add_w(Vec5& dst, double src_w, double w) {
    dst.d[4] += w * src_w;
}

static inline Vec5 v5_lin2(const Vec5& a, double wa, const Vec5& b, double wb) {
    return {{
        wa * a.d[0] + wb * b.d[0],
        wa * a.d[1] + wb * b.d[1],
        wa * a.d[2] + wb * b.d[2],
        wa * a.d[3] + wb * b.d[3],
        wa * a.d[4] + wb * b.d[4],
    }};
}

static inline Vec5 v5_lin3(const Vec5& a, double wa, const Vec5& b, double wb, const Vec5& c, double wc) {
    return {{
        wa * a.d[0] + wb * b.d[0] + wc * c.d[0],
        wa * a.d[1] + wb * b.d[1] + wc * c.d[1],
        wa * a.d[2] + wb * b.d[2] + wc * c.d[2],
        wa * a.d[3] + wb * b.d[3] + wc * c.d[3],
        wa * a.d[4] + wb * b.d[4] + wc * c.d[4],
    }};
}

static inline Vec5 v5_sub(const Vec5& a, const Vec5& b) {
    return {{
        a.d[0] - b.d[0], a.d[1] - b.d[1], a.d[2] - b.d[2], a.d[3] - b.d[3], a.d[4] - b.d[4]
    }};
}

static inline double v5_j(const Vec5& v, double lam, bool fg_viable) {
    const double p_viab = v.d[0] + (fg_viable ? v.d[1] : 0.0);
    return v.d[4] + lam * p_viab;
}

// Track pre-clamp raw numerical drift outside [0, 1] (and Et_viable < 0) and clamp outputs strictly.
static double g_last_frontier_max_raw_drift = 0.0;
static inline void v5_clamp_and_track(double* row, double& max_drift) {
    auto upd = [&](double x, double lo, double hi) -> double {
        if (x < lo) { double d = lo - x; if (d > max_drift) max_drift = d; return lo; }
        if (x > hi) { double d = x - hi; if (d > max_drift) max_drift = d; return hi; }
        return x;
    };
    row[0] = upd(row[0], 0.0, 1.0); // P_TD
    row[1] = upd(row[1], 0.0, 1.0); // P_FG
    const double psum = row[0] + row[1];
    if (psum > 1.0) {
        double d = psum - 1.0; if (d > max_drift) max_drift = d;
        const double inv = 1.0 / psum;
        row[0] *= inv;
        row[1] *= inv;
    }
    row[2] = upd(row[2], 0.0, 1.0); // EW_viable
    if (row[3] < 0.0) { double d = -row[3]; if (d > max_drift) max_drift = d; row[3] = 0.0; } // Et_viable
    row[4] = upd(row[4], 0.0, 1.0); // W_total
}

// Evaluate MergedActionCSR (built in FP64) onto a single Vec5
static inline Vec5 eval_merged_v5(
    const MergedEntry* data, int32_t a0, int32_t a1,
    bool oob_all_stop, double p_oob_stop, double p_oob_run,
    const Vec5* cs_gen,    // [N_AG * N_ST]
    const Vec5* cr_gen,    // [N_AG_RUN * N_ST]
    const Vec5* c10_ags,   // [N_AG * N_YDL]
    const Vec5* c10_agr,   // [N_AG_RUN * N_YDL]
    const double* c10_agf  // [N_AG * N_YDL] (W_total only!)
) {
    Vec5 out = Vec5::zero();
    for (int32_t i = a0; i < a1; ++i) {
        const uint8_t bid = data[i].buf_id;
        const int32_t dst = data[i].dst;
        const double p = data[i].prob;
        if (bid < 5) {
            v5_axpy(out, cs_gen[size_t(bid) * N_ST + dst], p);
        } else if (bid < 8) {
            v5_axpy(out, cr_gen[size_t(bid - 5) * N_ST + dst], p);
        } else if (bid < 11) {
            const int32_t r = bid - 8;
            if (oob_all_stop) {
                v5_axpy(out, cs_gen[size_t(r + 2) * N_ST + dst], p);
            } else {
                v5_axpy(out, cs_gen[size_t(r + 2) * N_ST + dst], p * p_oob_stop);
                v5_axpy(out, cr_gen[size_t(r) * N_ST + dst], p * p_oob_run);
            }
        } else if (bid < 16) {
            v5_axpy(out, c10_ags[size_t(bid - 11) * N_YDL + dst], p);
        } else if (bid < 19) {
            v5_axpy(out, c10_agr[size_t(bid - 16) * N_YDL + dst], p);
        } else if (bid < 22) {
            const int32_t r = bid - 19;
            if (oob_all_stop) {
                v5_axpy(out, c10_ags[size_t(r + 2) * N_YDL + dst], p);
            } else {
                v5_axpy(out, c10_ags[size_t(r + 2) * N_YDL + dst], p * p_oob_stop);
                v5_axpy(out, c10_agr[size_t(r) * N_YDL + dst], p * p_oob_run);
            }
        } else {
            v5_add_w(out, c10_agf[size_t(bid - 22) * N_YDL + dst], p);
        }
    }
    return out;
}

static inline Vec5 eval_compact_v5(
    const CompactEntry* data, int32_t a0, int32_t a1,
    bool oob_all_stop, double p_oob_stop, double p_oob_run,
    const Vec5* cs_st, const Vec5* cr_st,
    const Vec5* c10_s, const Vec5* c10_r,
    const double* c10_f,
    double sf_w, double p6_w
) {
    Vec5 out = Vec5::zero();
    for (int32_t i = a0; i < a1; ++i) {
        const auto& e = data[i];
        switch (e.kind) {
            case 0: v5_axpy(out, cs_st[e.dst], e.prob); break;
            case 1: v5_axpy(out, c10_s[e.dst], e.prob); break;
            case 3: v5_add_w(out, c10_f[e.dst], e.prob); break;
            case 4: v5_axpy(out, cr_st[e.dst], e.prob); break;
            case 5: v5_axpy(out, c10_r[e.dst], e.prob); break;
            case 6:
                if (oob_all_stop) v5_axpy(out, cs_st[e.dst], e.prob);
                else {
                    v5_axpy(out, cs_st[e.dst], e.prob * p_oob_stop);
                    v5_axpy(out, cr_st[e.dst], e.prob * p_oob_run);
                }
                break;
            case 7:
                if (oob_all_stop) v5_axpy(out, c10_s[e.dst], e.prob);
                else {
                    v5_axpy(out, c10_s[e.dst], e.prob * p_oob_stop);
                    v5_axpy(out, c10_r[e.dst], e.prob * p_oob_run);
                }
                break;
            case 9: v5_add_w(out, sf_w, e.prob); break;
            case 10: v5_add_w(out, p6_w, e.prob); break;
            default: break;
        }
    }
    return out;
}

static inline double eval_compact_w(
    const CompactEntry* data, int32_t a0, int32_t a1,
    const double* c10_f, double sf_w, double p6_w
) {
    double out = 0.0;
    for (int32_t i = a0; i < a1; ++i) {
        const auto& e = data[i];
        if (e.kind == 3) out += e.prob * c10_f[e.dst];
        else if (e.kind == 9) out += e.prob * sf_w;
        else if (e.kind == 10) out += e.prob * p6_w;
    }
    return out;
}

} // namespace

// ============================================================================
// C-ABI Structs (must match src/lib/frontier_solver.py verbatim)
// ============================================================================
extern "C" {

struct FrontierConfig {
    int32_t regime;            // 0=normal_box_marginal, 1=nash_box_concede, 2=protect_sticks_bdb
    int32_t defense_mode;      // regime=1: 0=d*(0) locked Nash mix, 1=d_BR(a) Stackelberg minimizing W_total
    int32_t policy_mode;       // 0=BellmanOpt, 1=EqCap_Hurry, 2=EqCap_Normal, 3=EqCap_Bleed, 4=EqCap_ScoreFirst(+0.50), 5=StaticScript, 6=NormalTempo_NoTO_NoSpike_NoSlide
    int32_t static_tempo;      // policy_mode=5: 0=normal, 1=hurry, 2=bleed
    int32_t static_fg4_ydl;    // policy_mode=5: FG on 4th if ydl <= static_fg4_ydl (-1=never)
    int32_t static_t_slide;    // policy_mode=5: slide if t >= static_t_slide && 2<=ydl<=15 (-1=never)
    int32_t static_kneel_y;    // policy_mode=5: kneel if ydl <= static_kneel_y && t > static_kneel_t (-1=off)
    int32_t static_kneel_t;    // policy_mode=5: FG if ydl <= static_kneel_y && t <= static_kneel_t
    double  static_p_pass;     // policy_mode=5: fixed pass share
    int32_t t_max_sec;         // <= 360
    int32_t dt_mode;           // 1=exact 1s, 2=1s(<=120)+2s(122..360)
    int32_t max_o_to;          // 0..3
    int32_t max_d_to;          // 0..3
    int32_t enable_slide;      // 1/0
    int32_t enable_concede_td; // 1/0
    int32_t enable_10s_runoff; // 1/0
    int32_t off_to_delay;      // default 2
    int32_t def_to_delay;      // default 3
    int32_t n_threads;         // OpenMP threads
    double  lambda_kl;         // KL regularization anchor for regime=1 (default 0.05)
    double  p_td_concede;      // default 0.90
    double  p_slide_stop_at_1; // realistic slide probability
};

struct FrozenSdTerminals {
    int32_t sd;
    int32_t n_t;               // ti_max + 1
    double  ot_wp0;
    const double* w_post_td;   // [n_t * N_TO]
    const double* w_post_fg;   // [n_t * N_TO]
    const double* w_post_saf;  // [n_t * N_TO]
    const double* v_opp_td;    // [n_t * N_TO]
    const double* v_opp_1st10; // [n_t * N_TO * N_YDL]
};

struct BdbParams {
    int32_t use_bdb;
    int32_t bdb_ydl_max;       // default 65
    double  base_comp;
    double  base_oob_given_comp;
    double  base_exp15;
    double  base_exp15_1h;
    double  base_int_2h;
    double  base_int_1h;
    double  delta_oob_cut;
    double  delta_explosive_cut;
    double  delta_short_yield;
};

struct FrontierQuery {
    int32_t t_sec;
    int32_t o_to;
    int32_t d_to;
    int32_t st;
};

} // extern "C"

namespace {

// Per-thread reusable scratch buffers for single-drive 5-channel DP (100% FP64, zero clamping!)
struct ThreadScratch {
    // Store full V_stop across two ot rows [2][4][n_t * N_ST] so ot-1 & dt-1 reads are O(1)
    std::vector<Vec5> v_stop_ot[2][4];
    // Store runoff-adjusted stopped-clock values for t_sec in [0..60] of current (ot, dt)
    std::vector<Vec5> v_stop_ro;
    // Ring buffer for V_run of current (ot, dt): [RING_LEN * N_ST]
    std::vector<Vec5> v_run_ring;
    // Also store V_run for current (ot, dt) at full n_t? Only needed for BDB/query at t_sec!
    // Actually ring buffer holds last 64 ti steps (covers max dead-clock 45s + 10s runoff + 7s play!).
    // Per-ti Step A/B L3-resident scratch (~1.15 MB total!)
    std::vector<Vec5> C_stop;          // [N_AG * N_ST]
    std::vector<Vec5> C_run;           // [N_AG_RUN * N_ST]
    std::vector<Vec5> C_pen_po;        // [N_ST]
    std::vector<Vec5> C_pen_pd;        // [N_ST]
    std::vector<Vec5> C_pen_acc;       // [N_ST]
    std::vector<Vec5> C10_ag_stop;     // [N_AG * N_YDL]
    std::vector<Vec5> C10_ag_run;      // [N_AG_RUN * N_YDL]
    std::vector<double> C10_ag_stop_f; // [N_AG * N_YDL]
    std::vector<double> C10_stop_f;    // [N_CLK_GRP * N_YDL]
    std::vector<Vec5> E_dpi;           // [N_YDL]
    std::vector<Vec5> E_punt_live;     // [N_YDL]
    std::vector<double> E_int;         // [N_YDL]
    std::vector<double> E_fum[2];      // [N_YDL]
    std::vector<double> E_fg_blk;      // [N_YDL]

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

// Shared precomputed clock/state metadata built ONCE per solve
struct FrontierMeta {
    int32_t dt_mode = 1;
    int32_t ti_max = 0;
    int32_t n_t = 0;
    int32_t sd = 0;
    bool fg_is_viable = false;
    double v_end = 0.0;
    double clk_pmf[N_CLK_GRP][ACT_CLK_LEN];
    int32_t clk_nz[N_CLK_GRP], clk_k[N_CLK_GRP][ACT_CLK_LEN];
    double clk_w[N_CLK_GRP][ACT_CLK_LEN];
    int32_t ag_nz[N_AG], ag_k[N_AG][ACT_CLK_LEN];
    double ag_w[N_AG][ACT_CLK_LEN];
    int32_t ag_ex_nz[N_AG], ag_ex_k[N_AG][ACT_CLK_LEN];
    double ag_ex_w[N_AG][ACT_CLK_LEN];
    int32_t sp_nz = 0, sp_k[DEAD_CLK_LEN];
    double sp_w[DEAD_CLK_LEN];
    int32_t pen_nz[3] = {}, pen_k[3][DEAD_CLK_LEN] = {};
    double pen_w[3][DEAD_CLK_LEN] = {};
    int32_t st_after_spike[N_ST], st_fs_n[N_ST], st_fs_st[N_ST][4];
    double st_fs_w[N_ST][4];
    // Precomputed slide-1yd landing state (for each st with 2<=ydl<=15)
    int32_t sl_dst_st[N_ST], sl_dst_iy[N_ST];
    bool sl_flp[N_ST];
    // Precomputed FG/Punt/Penalty state mappings for all N_ST
    int32_t pen_o_n[N_ST], pen_o_st[N_ST][4]; double pen_o_w[N_ST][4];
    int32_t pen_d_n[N_ST], pen_d_st[N_ST][4]; double pen_d_w[N_ST][4]; bool pen_d_10[N_ST];
    int32_t fg_miss_n[N_YDL], fg_miss_iy[N_YDL][2]; double fg_miss_w[N_YDL][2];
    int32_t inc_n[N_ST], inc_dst[N_ST][4]; double inc_w[N_ST][4]; bool inc_flp[N_ST];

    void init(const SolverInputs* inp, const FactoredModel& fm, const FrozenSdTerminals* ft, int32_t dt_m, int32_t t_max) {
        dt_mode = dt_m;
        ti_max = tsec_to_ti_max(t_max, dt_mode);
        n_t = ti_max + 1;
        sd = ft->sd;
        fg_is_viable = (sd >= -3);
        v_end = (sd > 0) ? 1.0 : ((sd < 0) ? 0.0 : ft->ot_wp0);

        build_clock_pmf_group(inp, clk_pmf, clk_nz, clk_k, clk_w, ag_nz, ag_k, ag_w, ag_ex_nz, ag_ex_k, ag_ex_w);

        sp_nz = 0;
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
        std::memset(pen_nz, 0, sizeof(pen_nz));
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
                    else { double f = double(ke - lo) / double(hi - lo); bk[lo] += w * (1.0 - f); bk[hi] += w * f; }
                }
                for (int k = 0; k < DEAD_CLK_LEN; ++k)
                    if (bk[k] > 1e-12) { pen_k[pr][pen_nz[pr]] = k; pen_w[pr][pen_nz[pr]] = bk[k]; ++pen_nz[pr]; }
                if (pen_nz[pr] == 0) { pen_k[pr][0] = (pr == 2) ? 7 : 0; pen_w[pr][0] = 1.0; pen_nz[pr] = 1; }
            }
        }
        int32_t opp_iy99 = fm.sm.map_1st10(99).iy[0];
        for (int32_t st = 0; st < N_ST; ++st) {
            int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st];
            st_after_spike[st] = (dn <= 3) ? fm.sm.map(ydl, dn + 1, tg).st[0] : st;
            int32_t eff = apply_half_the_distance(ydl, -5);
            int32_t yn = std::clamp(ydl - eff, 1, 99);
            auto mr = fm.sm.map(yn, dn, std::min(yn, std::min(20, tg + (-eff))));
            st_fs_n[st] = mr.n; for (int k = 0; k < mr.n; ++k) { st_fs_st[st][k] = mr.st[k]; st_fs_w[st][k] = mr.w[k]; }
            pen_o_n[st] = mr.n; for (int k = 0; k < mr.n; ++k) { pen_o_st[st][k] = mr.st[k]; pen_o_w[st][k] = mr.w[k]; }
            int32_t e_d = apply_half_the_distance(ydl, 5), yd = std::max(1, ydl - e_d);
            if (e_d >= tg) {
                pen_d_10[st] = true;
                auto md = fm.sm.map_1st10(yd);
                pen_d_n[st] = md.n; for (int k = 0; k < md.n; ++k) { pen_d_st[st][k] = md.iy[k]; pen_d_w[st][k] = md.w[k]; }
            } else {
                pen_d_10[st] = false;
                auto md = fm.sm.map(yd, dn, std::min(yd, std::max(1, tg - e_d)));
                pen_d_n[st] = md.n; for (int k = 0; k < md.n; ++k) { pen_d_st[st][k] = md.st[k]; pen_d_w[st][k] = md.w[k]; }
            }
            bool flp = (tg > ydl - 1 && dn == 4);
            sl_flp[st] = flp;
            int32_t new_dn = (tg <= ydl - 1) ? 1 : ((dn == 4) ? 1 : dn + 1);
            sl_dst_iy[st] = opp_iy99;
            sl_dst_st[st] = fm.sm.map(1, new_dn, 1).st[0];
            if (dn == 4) {
                inc_flp[st] = true;
                auto m1 = fm.sm.map_1st10(100 - ydl);
                inc_n[st] = m1.n; for (int k = 0; k < m1.n; ++k) { inc_dst[st][k] = m1.iy[k]; inc_w[st][k] = m1.w[k]; }
            } else {
                inc_flp[st] = false;
                auto m0 = fm.sm.map(ydl, dn + 1, tg);
                inc_n[st] = m0.n; for (int k = 0; k < m0.n; ++k) { inc_dst[st][k] = m0.st[k]; inc_w[st][k] = m0.w[k]; }
            }
        }
        for (int32_t iy = 0; iy < N_YDL; ++iy) {
            auto mm = fm.sm.map_1st10(inp->fg_miss_opp_ydl[iy]);
            fg_miss_n[iy] = mm.n;
            for (int k = 0; k < mm.n; ++k) { fg_miss_iy[iy][k] = mm.iy[k]; fg_miss_w[iy][k] = mm.w[k]; }
        }
    }
};

// Optional locked defense tables for Regime 1 defense_mode==0 (d*(0))
struct LockedDefense0 {
    int32_t n_t = 0;
    int32_t n_to = 0;
    int32_t max_dt = 0;
    std::vector<float> pi_def;    // [((ot*(max_dt+1)+dt)*n_t + ti)*N_ST*4]
    std::vector<uint8_t> def_to;  // [((ot*(max_dt+1)+dt)*n_t + ti)*N_ST]
    void allocate(int32_t n_t_in, int32_t max_ot, int32_t max_dt_in) {
        n_t = n_t_in;
        max_dt = max_dt_in;
        n_to = (max_ot + 1) * (max_dt + 1);
        pi_def.assign(size_t(n_to) * n_t * N_ST * 4, 0.0f);
        def_to.assign(size_t(n_to) * n_t * N_ST, 0);
    }
    inline size_t slot(int32_t ot, int32_t dt, int32_t ti, int32_t st) const {
        return ((size_t(ot * (max_dt + 1) + dt) * n_t) + size_t(ti)) * N_ST + size_t(st);
    }
};

// Exact Stackelberg defense KL-regularized best response on TRUE W_total (lambda_def = 0)
static inline Vec5 eval_def_kl_br(
    const Vec5 q_bt[3], bool has_conc, const Vec5& q_conc,
    const double* q_emp, double lambda_kl, double pi_def_out[4]
) {
    const double w0 = q_bt[0].d[4], w1 = q_bt[1].d[4], w2 = q_bt[2].d[4];
    const double w_min = std::min({w0, w1, w2});
    double p0, p1, p2, v_kl;
    if (lambda_kl <= 1e-12 || (std::max({w0, w1, w2}) - w_min) <= 1e-14) {
        // Pure argmin W_total (break ties with q_emp order)
        int best = 0;
        if (w1 < w0) best = 1;
        if (w2 < std::min(w0, w1)) best = 2;
        p0 = (best == 0) ? 1.0 : 0.0;
        p1 = (best == 1) ? 1.0 : 0.0;
        p2 = (best == 2) ? 1.0 : 0.0;
        v_kl = std::min({w0, w1, w2});
    } else {
        const double il = 1.0 / lambda_kl;
        const double z0 = std::max(q_emp[0], 1e-15) * fast_exp_neg((w0 - w_min) * il);
        const double z1 = std::max(q_emp[1], 1e-15) * fast_exp_neg((w1 - w_min) * il);
        const double z2 = std::max(q_emp[2], 1e-15) * fast_exp_neg((w2 - w_min) * il);
        const double z = z0 + z1 + z2;
        const double inv_z = 1.0 / z;
        p0 = z0 * inv_z; p1 = z1 * inv_z; p2 = z2 * inv_z;
        v_kl = w_min - lambda_kl * fast_log_le1(z);
    }
    if (has_conc && q_conc.d[4] < v_kl) {
        if (pi_def_out) { pi_def_out[0] = 0.0; pi_def_out[1] = 0.0; pi_def_out[2] = 0.0; pi_def_out[3] = 1.0; }
        return q_conc;
    }
    if (pi_def_out) { pi_def_out[0] = p0; pi_def_out[1] = p1; pi_def_out[2] = p2; pi_def_out[3] = 0.0; }
    return v5_lin3(q_bt[0], p0, q_bt[1], p1, q_bt[2], p2);
}

// Single-drive 5-channel backward DP for ONE (sd, lambda) pair (or lambda=0 defense capture)
static void solve_single_drive_lambda(
    const SolverInputs* inp,
    const FactoredModel& fm,
    const FrontierMeta& meta,
    const FrozenSdTerminals* ft,
    const FrontierConfig* cfg,
    const BdbParams* bdb,
    double lam,
    int32_t eff_policy_mode,
    const LockedDefense0* lock_in,   // read-only locked d*(0) when regime==1 && defense_mode==0 && !capturing
    LockedDefense0* lock_out,        // write d*(0) when capturing at lambda==0
    const FrontierQuery* queries,
    int32_t n_queries,
    Vec5* q_out_v5,                  // [n_queries]
    int32_t* q_best_act,             // optional [n_queries]
    int32_t* q_best_run_act,         // optional [n_queries]
    int32_t* q_def_to_flag,          // optional [n_queries]
    double* max_exploit_out,
    ThreadScratch& sc,
    double* q_out_act = nullptr      // optional [n_queries * N_ACT * 3] = [W_total, P_viable, J_lambda]
) {
    const int32_t dt_mode = meta.dt_mode;
    const int32_t ti_max = meta.ti_max;
    const int32_t n_t = meta.n_t;
    const int32_t max_ot = std::clamp(cfg->max_o_to, 0, 3);
    const int32_t max_dt = std::clamp(cfg->max_d_to, 0, 3);
    const bool is_nash = (cfg->regime == 1);
    const bool use_bdb = (cfg->regime == 2 && bdb != nullptr && bdb->use_bdb != 0);
    const int32_t bdb_ydl_max = use_bdb ? std::clamp(bdb->bdb_ydl_max, 1, 99) : 0;
    const bool no_cap = (eff_policy_mode == 6);
    const bool use_slide = (cfg->enable_slide != 0) && !no_cap;
    const double p_slide_stop = std::clamp(cfg->p_slide_stop_at_1, 0.0, 1.0);
    const bool use_concede = (is_nash && cfg->enable_concede_td != 0);
    const bool use_locked_d0 = (is_nash && lock_in != nullptr && lock_out == nullptr);
    const bool fg_viab = meta.fg_is_viable;
    const int32_t off_delay = std::max(0, cfg->off_to_delay);
    const int32_t def_delay = std::max(0, cfg->def_to_delay);
    const bool is_static = (eff_policy_mode == 5);
    const double eff_lam = (eff_policy_mode == 4) ? 0.50 : lam;
    const int32_t forced_tempo = (eff_policy_mode == 1) ? 1 : ((eff_policy_mode == 2 || eff_policy_mode == 6) ? 0 : ((eff_policy_mode == 3) ? 2 : -1));
    const double v_end = meta.v_end;
    const bool capture_d0 = (lock_out != nullptr);
    double local_max_exp = 0.0;

    sc.ensure(n_t, max_dt);

    // Organize queries by (ot, dt, ti)
    struct QItem { int32_t qi; int32_t r; double w; };
    std::vector<std::vector<QItem>> q_buckets(size_t((max_ot + 1) * (max_dt + 1)) * n_t);
    auto qb_idx = [&](int32_t ot, int32_t dt, int32_t ti) -> size_t {
        return (size_t(ot * (max_dt + 1) + dt) * n_t) + size_t(ti);
    };
    for (int32_t qi = 0; qi < n_queries; ++qi) {
        if (q_out_v5) v5_zero(q_out_v5[qi]);
        int32_t ot = std::clamp(queries[qi].o_to, 0, max_ot);
        int32_t dt = std::clamp(queries[qi].d_to, 0, max_dt);
        int32_t t_q = std::max(0, queries[qi].t_sec);
        auto tw = tsec_to_ti_weights(t_q, dt_mode, ti_max);
        for (int32_t r = 0; r < tw.n; ++r) {
            q_buckets[qb_idx(ot, dt, tw.ti[r])].push_back({qi, r, tw.w[r]});
        }
    }
    std::vector<int32_t> q_tmp_act(n_queries, -1);
    std::vector<int32_t> q_tmp_run(n_queries, -1);
    std::vector<int32_t> q_tmp_dto(n_queries, 0);
    std::vector<double> q_tmp_wmax(n_queries, -1.0);
    std::vector<double> q_act_acc;
    std::vector<double> q_act_wsum;
    if (q_out_act) {
        q_act_acc.assign(size_t(n_queries) * N_ACT * 3, 0.0);
        q_act_wsum.assign(size_t(n_queries) * N_ACT, 0.0);
    }

    // Helper: lookup frozen terminal Vec5 at (t_sec, to_idx) with linear ti interpolation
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

    // DAG outer loop over (ot, dt) -> strictly reads only (ot, dt), (ot-1, dt), (ot, dt-1)!
    for (int32_t ot = 0; ot <= max_ot; ++ot) {
        const int32_t r_cur = ot & 1;
        const int32_t r_prv = 1 - r_cur;
        for (int32_t dt = 0; dt <= max_dt; ++dt) {
            const int32_t to_idx = ot * 4 + dt;
            Vec5* vs_cur = sc.v_stop_ot[r_cur][dt].data();
            const Vec5* vs_om1 = (ot > 0) ? sc.v_stop_ot[r_prv][dt].data() : nullptr;
            const Vec5* vs_dm1 = (dt > 0) ? sc.v_stop_ot[r_cur][dt - 1].data() : nullptr;
            Vec5* vr_ring = sc.v_run_ring.data();
            auto get_vs = [&](int32_t ti) -> Vec5* { return vs_cur + size_t(ti) * N_ST; };
            auto get_vr = [&](int32_t ti) -> Vec5* { return vr_ring + size_t(ti & (RING_LEN - 1)) * N_ST; };

            // Precompute BDB static constants per (ydl) if enabled
            const double b_comp = use_bdb ? bdb->base_comp : 0.0;
            const double b_oob = use_bdb ? bdb->base_oob_given_comp : 0.0;
            const double b_exp = use_bdb ? bdb->base_exp15 : 0.0;
            const double b_exp1 = use_bdb ? bdb->base_exp15_1h : 0.0;
            const double b_int2 = use_bdb ? bdb->base_int_2h : 0.0;
            const double b_int1 = use_bdb ? bdb->base_int_1h : 0.0;
            const double d_oob = use_bdb ? bdb->delta_oob_cut : 0.0;
            const double d_exp = use_bdb ? bdb->delta_explosive_cut : 0.0;
            const double d_sh = use_bdb ? bdb->delta_short_yield : 0.0;

            for (int32_t ti = 0; ti <= ti_max; ++ti) {
                const int32_t t_sec = ti_to_tsec(ti, dt_mode);
                if (ti == 0) {
                    Vec5* vs0 = get_vs(0);
                    Vec5* vr0 = get_vr(0);
                    const Vec5 ve = Vec5::w_only(v_end);
                    for (int32_t st = 0; st < N_ST; ++st) { vs0[st] = ve; vr0[st] = ve; sc.v_stop_ro[st] = ve; }
                    for (const auto& qi : q_buckets[qb_idx(ot, dt, 0)]) {
                        if (q_out_v5) v5_axpy(q_out_v5[qi.qi], ve, qi.w);
                        if (qi.w > q_tmp_wmax[qi.qi]) {
                            q_tmp_wmax[qi.qi] = qi.w;
                            q_tmp_act[qi.qi] = 0;
                            q_tmp_run[qi.qi] = 0;
                            q_tmp_dto[qi.qi] = 0;
                        }
                    }
                    continue;
                }

                const bool oob_all_stop = (t_sec <= 300);
                const double p_oob_stop = oob_all_stop ? 1.0 : inp->oob_stop_rates[1];
                const double p_oob_run = 1.0 - p_oob_stop;
                const int32_t cb = get_clock_bucket(t_sec);
                const int32_t qr = get_qtr_regime(t_sec, meta.sd);
                const int32_t t_prev_max = ti_to_tsec(ti - 1, dt_mode);
                const int32_t ti_p1 = ti - 1;
                const int32_t ti_p2 = (ti >= 2) ? (ti - 2) : -1;
                const int32_t dt_cur = t_sec - t_prev_max;
                const int32_t dt_prev = (ti_p2 >= 0) ? (t_prev_max - ti_to_tsec(ti_p2, dt_mode)) : 0;
                // Do NOT linearly extrapolate multi-channel Vec5 across policy-switch boundaries (dt_mode != 1);
                // evaluate k < dt_cur at t_prev_max to preserve exact convexity & channel positivity [0, 1].
                const bool ext_dt = false;

                // Active-clock unique tir map
                struct KMap { int32_t n; int32_t tir[2]; double w[2]; bool hit_2mw; bool use_ext; double ext_frac; };
                KMap kmap[ACT_CLK_LEN];
                for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
                    if (ext_dt && k < dt_cur) { kmap[k] = {0, {0, 0}, {0, 0}, false, true, double(dt_cur - k) / double(dt_prev)}; }
                    else {
                        int32_t ta = std::max(0, std::min(t_prev_max, t_sec - k));
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        kmap[k] = {tw.n, {tw.ti[0], tw.ti[1]}, {tw.w[0], tw.w[1]}, (t_sec > 120 && ta <= 120), false, 0.0};
                    }
                }
                int32_t uniq_tir[2 * ACT_CLK_LEN]; bool uniq_2mw[2 * ACT_CLK_LEN];
                double w_ag_u[2 * ACT_CLK_LEN][N_AG] = {}, w_all_u[2 * ACT_CLK_LEN][N_CLK_GRP] = {};
                double w_ext_ag[N_AG] = {};
                int32_t n_uniq = 0;
                auto find_u = [&](int32_t tir, bool h2) -> int32_t {
                    for (int32_t i = 0; i < n_uniq; ++i) if (uniq_tir[i] == tir && uniq_2mw[i] == h2) return i;
                    uniq_tir[n_uniq] = tir; uniq_2mw[n_uniq] = h2; return n_uniq++;
                };
                for (int32_t g = 0; g < N_CLK_GRP; ++g) for (int32_t j = 0; j < meta.clk_nz[g]; ++j) {
                    int32_t k = meta.clk_k[g][j]; double wk = meta.clk_w[g][j];
                    if (kmap[k].use_ext) { int32_t ui1 = find_u(ti_p1, false); w_all_u[ui1][g] += wk; }
                    else for (int32_t r = 0; r < kmap[k].n; ++r) w_all_u[find_u(kmap[k].tir[r], kmap[k].hit_2mw)][g] += wk * kmap[k].w[r];
                }
                const bool exact_act_clk = (t_sec <= 20);
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    int32_t nz = exact_act_clk ? meta.ag_ex_nz[ag] : meta.ag_nz[ag];
                    const int32_t* ks = exact_act_clk ? meta.ag_ex_k[ag] : meta.ag_k[ag];
                    const double* ws_p = exact_act_clk ? meta.ag_ex_w[ag] : meta.ag_w[ag];
                    for (int32_t j = 0; j < nz; ++j) {
                        int32_t k = ks[j]; double wk = ws_p[j];
                        if (kmap[k].use_ext) { int32_t ui1 = find_u(ti_p1, false); w_ag_u[ui1][ag] += wk; w_ext_ag[ag] += wk * kmap[k].ext_frac; }
                        else for (int32_t r = 0; r < kmap[k].n; ++r) w_ag_u[find_u(kmap[k].tir[r], kmap[k].hit_2mw)][ag] += wk * kmap[k].w[r];
                    }
                }
                bool ui_needs_run[2 * ACT_CLK_LEN] = {};
                for (int32_t ui = 0; ui < n_uniq; ++ui) ui_needs_run[ui] = (w_ag_u[ui][2] != 0.0 || w_ag_u[ui][3] != 0.0 || w_ag_u[ui][4] != 0.0);

                // Penalty clock restart outside Q4 final 5:00
                const bool use_pen_clk = (t_sec > 300) && (inp->dead_clk_pen_pmf != nullptr);
                int32_t pen_tir_list[DEAD_CLK_LEN], n_pen_tir = 0;
                double pen_tir_w[3][DEAD_CLK_LEN] = {};
                if (use_pen_clk) {
                    for (int32_t pr = 0; pr < 3; ++pr) {
                        for (int32_t j = 0; j < meta.pen_nz[pr]; ++j) {
                            int32_t ta = std::max(120, std::min(t_prev_max, t_sec - meta.pen_k[pr][j]));
                            auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                            for (int32_t r = 0; r < tw.n; ++r) {
                                int32_t slot = -1;
                                for (int32_t i = 0; i < n_pen_tir; ++i) if (pen_tir_list[i] == tw.ti[r]) { slot = i; break; }
                                if (slot < 0) { slot = n_pen_tir; pen_tir_list[n_pen_tir++] = tw.ti[r]; }
                                pen_tir_w[pr][slot] += meta.pen_w[pr][j] * tw.w[r];
                            }
                        }
                    }
                }

                // Step A: accumulate C_stop[N_AG][N_ST] and C_run[N_AG_RUN][N_ST] (1.08 MB L2/L3 hot!)
                Vec5* C_s = sc.C_stop.data();
                Vec5* C_r = sc.C_run.data();
                std::memset(C_s, 0, size_t(N_AG) * N_ST * sizeof(Vec5));
                std::memset(C_r, 0, size_t(N_AG_RUN) * N_ST * sizeof(Vec5));
                for (int32_t ui = 0; ui < n_uniq; ++ui) {
                    const Vec5* src_s = get_vs(uniq_tir[ui]);
                    const Vec5* src_r = uniq_2mw[ui] ? src_s : get_vr(uniq_tir[ui]);
                    const double w0 = w_ag_u[ui][0], w1 = w_ag_u[ui][1];
                    const double w2 = w_ag_u[ui][2], w3 = w_ag_u[ui][3], w4 = w_ag_u[ui][4];
                    if (w0 != 0.0) for (int32_t st = 0; st < N_ST; ++st) v5_axpy(C_s[0 * N_ST + st], src_s[st], w0);
                    if (w1 != 0.0) for (int32_t st = 0; st < N_ST; ++st) v5_axpy(C_s[1 * N_ST + st], src_s[st], w1);
                    if (ui_needs_run[ui]) {
                        if (w2 != 0.0) for (int32_t st = 0; st < N_ST; ++st) { v5_axpy(C_s[2 * N_ST + st], src_s[st], w2); v5_axpy(C_r[0 * N_ST + st], src_r[st], w2); }
                        if (w3 != 0.0) for (int32_t st = 0; st < N_ST; ++st) { v5_axpy(C_s[3 * N_ST + st], src_s[st], w3); v5_axpy(C_r[1 * N_ST + st], src_r[st], w3); }
                        if (w4 != 0.0) for (int32_t st = 0; st < N_ST; ++st) { v5_axpy(C_s[4 * N_ST + st], src_s[st], w4); v5_axpy(C_r[2 * N_ST + st], src_r[st], w4); }
                    }
                }
                if (ext_dt) {
                    const Vec5* p1s = get_vs(ti_p1); const Vec5* p2s = get_vs(ti_p2);
                    const Vec5* p1r = get_vr(ti_p1); const Vec5* p2r = get_vr(ti_p2);
                    for (int32_t ag = 0; ag < N_AG; ++ag) {
                        const double we = w_ext_ag[ag]; if (we == 0.0) continue;
                        const int32_t rg = ag_to_run_idx(ag);
                        for (int32_t st = 0; st < N_ST; ++st) {
                            for (int ch = 0; ch < 5; ++ch) {
                                C_s[ag * N_ST + st].d[ch] += we * (p1s[st].d[ch] - p2s[st].d[ch]);
                                if (rg >= 0) C_r[rg * N_ST + st].d[ch] += we * (p1r[st].d[ch] - p2r[st].d[ch]);
                            }
                        }
                    }
                }
                if (use_pen_clk) {
                    Vec5* cpo = sc.C_pen_po.data();
                    Vec5* cpd = sc.C_pen_pd.data();
                    Vec5* cac = sc.C_pen_acc.data();
                    std::memset(cpo, 0, N_ST * sizeof(Vec5));
                    std::memset(cpd, 0, N_ST * sizeof(Vec5));
                    std::memset(cac, 0, N_ST * sizeof(Vec5));
                    for (int32_t pi = 0; pi < n_pen_tir; ++pi) {
                        const Vec5* sp = get_vs(pen_tir_list[pi]);
                        const double w0 = pen_tir_w[0][pi], w1 = pen_tir_w[1][pi], w2 = pen_tir_w[2][pi];
                        if (w0 > 0.0) for (int32_t st = 0; st < N_ST; ++st) v5_axpy(cpo[st], sp[st], w0);
                        if (w1 > 0.0) for (int32_t st = 0; st < N_ST; ++st) v5_axpy(cpd[st], sp[st], w1);
                        if (w2 > 0.0) for (int32_t st = 0; st < N_ST; ++st) v5_axpy(cac[st], sp[st], w2);
                    }
                }

                // Tiny 72-row C10 & scoring vectors
                Vec5* c10_ags = sc.C10_ag_stop.data();
                Vec5* c10_agr = sc.C10_ag_run.data();
                double* c10_agf = sc.C10_ag_stop_f.data();
                double* c10_fo = sc.C10_stop_f.data();
                std::memset(c10_agf, 0, size_t(N_AG) * N_YDL * sizeof(double));
                std::memset(c10_fo, 0, size_t(N_CLK_GRP) * N_YDL * sizeof(double));
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    const int32_t rg = ag_to_run_idx(ag);
                    for (int32_t iy = 0; iy < N_YDL; ++iy) {
                        const int32_t st10 = fm.sm.st_1st10[iy];
                        c10_ags[ag * N_YDL + iy] = C_s[ag * N_ST + st10];
                        if (rg >= 0) c10_agr[rg * N_YDL + iy] = C_r[rg * N_ST + st10];
                    }
                }
                // Opponent takeover 1st&10 (W_total only, exact t_rem = max(0, t_sec - k) matching clock_solver!)
                for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                    double* dst = c10_fo + g * N_YDL;
                    for (int32_t j = 0; j < meta.clk_nz[g]; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[g][j] <= 120) ? 120 : std::max(0, t_sec - meta.clk_k[g][j]);
                        double wk = meta.clk_w[g][j];
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            const double* row = ft->v_opp_1st10 + (size_t(tw.ti[r]) * N_TO + to_idx) * N_YDL;
                            double w = wk * tw.w[r];
                            for (int32_t iy = 0; iy < N_YDL; ++iy) dst[iy] += w * row[iy];
                        }
                    }
                }
                for (int32_t ag = 0; ag < N_AG; ++ag) {
                    double* dst = c10_agf + ag * N_YDL;
                    int32_t nz = exact_act_clk ? meta.ag_ex_nz[ag] : meta.ag_nz[ag];
                    const int32_t* ks = exact_act_clk ? meta.ag_ex_k[ag] : meta.ag_k[ag];
                    const double* ws_p = exact_act_clk ? meta.ag_ex_w[ag] : meta.ag_w[ag];
                    for (int32_t j = 0; j < nz; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - ks[j] <= 120) ? 120 : std::max(0, t_sec - ks[j]);
                        double wk = ws_p[j];
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            const double* row = ft->v_opp_1st10 + (size_t(tw.ti[r]) * N_TO + to_idx) * N_YDL;
                            double w = wk * tw.w[r];
                            for (int32_t iy = 0; iy < N_YDL; ++iy) dst[iy] += w * row[iy];
                        }
                    }
                }

                // Exact scoring terminal Vec5 vectors (carry exact t_rem into Et_viable!)
                Vec5 ctd_v[N_CLK_GRP], cfg_v[N_CLK_GRP], ctd_ag[N_AG];
                double csf_v[N_CLK_GRP] = {}, cp6_v[N_CLK_GRP] = {}, csf_ag[N_AG] = {};
                for (int32_t g = 0; g < N_CLK_GRP; ++g) {
                    v5_zero(ctd_v[g]); v5_zero(cfg_v[g]);
                    for (int32_t j = 0; j < meta.clk_nz[g]; ++j) {
                        int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[g][j] <= 120) ? 120 : std::max(0, t_sec - meta.clk_k[g][j]);
                        double wk = meta.clk_w[g][j];
                        v5_axpy(ctd_v[g], eval_ft_td(ta, to_idx), wk);
                        v5_axpy(cfg_v[g], eval_ft_fg(ta, to_idx), wk);
                        csf_v[g] += wk * eval_ft_saf(ta, to_idx);
                        cp6_v[g] += wk * eval_ft_p6(ta, to_idx);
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
                        csf_ag[ag] += wk * eval_ft_saf(ta, to_idx);
                    }
                }

                // Step B: yardline-only expected vectors
                for (int32_t iy = 0; iy < N_YDL; ++iy) {
                    // Exact match to clock_solver: E_dpi uses C10_stop[CG_PAS_BASE+1] (computed directly from vs at exact k!)
                    {
                        Vec5 dpi_acc = Vec5::zero();
                        const int32_t cg = CG_PAS_BASE + 1;
                        for (int32_t i = fm.dpi_iy_csr.offset[iy]; i < fm.dpi_iy_csr.offset[iy + 1]; ++i) {
                            const auto& e = fm.dpi_iy_csr.data[i];
                            if (e.kind != 1) continue;
                            const int32_t st10 = fm.sm.st_1st10[e.dst];
                            for (int32_t j = 0; j < meta.clk_nz[cg]; ++j) {
                                int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[cg][j] <= 120) ? 120 : std::max(0, std::min(t_prev_max, t_sec - meta.clk_k[cg][j]));
                                auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                for (int32_t r = 0; r < tw.n; ++r) v5_axpy(dpi_acc, get_vs(tw.ti[r])[st10], e.prob * meta.clk_w[cg][j] * tw.w[r]);
                            }
                        }
                        sc.E_dpi[iy] = dpi_acc;
                    }
                    sc.E_int[iy] = eval_compact_w(fm.int_iy_csr.data.data(), fm.int_iy_csr.offset[iy], fm.int_iy_csr.offset[iy + 1],
                                                  c10_fo + (CG_PAS_BASE + 8) * N_YDL, 0.0, 0.0);
                    sc.E_fum[0][iy] = eval_compact_w(fm.fum_iy_csr[0].data.data(), fm.fum_iy_csr[0].offset[iy], fm.fum_iy_csr[0].offset[iy + 1],
                                                     c10_fo + (CG_RUN_BASE + 3) * N_YDL, 0.0, cp6_v[CG_RUN_BASE + 3]);
                    sc.E_fum[1][iy] = eval_compact_w(fm.fum_iy_csr[1].data.data(), fm.fum_iy_csr[1].offset[iy], fm.fum_iy_csr[1].offset[iy + 1],
                                                     c10_fo + (CG_PAS_BASE + 9) * N_YDL, 0.0, cp6_v[CG_PAS_BASE + 9]);
                    sc.E_fg_blk[iy] = eval_compact_w(fm.fg_blk_iy_csr.data.data(), fm.fg_blk_iy_csr.offset[iy], fm.fg_blk_iy_csr.offset[iy + 1],
                                                     c10_fo + CG_FG * N_YDL, 0.0, cp6_v[CG_FG]);
                    // E_punt_live: mostly W_total, plus rare offense recovery (kind==0)
                    {
                        Vec5 pt_acc = Vec5::zero();
                        const int32_t cg = CG_PUNT;
                        for (int32_t i = fm.punt_iy_csr.offset[iy]; i < fm.punt_iy_csr.offset[iy + 1]; ++i) {
                            const auto& e = fm.punt_iy_csr.data[i];
                            if (e.kind == 3) v5_add_w(pt_acc, c10_fo[cg * N_YDL + e.dst], e.prob);
                            else if (e.kind == 9) v5_add_w(pt_acc, csf_v[cg], e.prob);
                            else if (e.kind == 10) v5_add_w(pt_acc, cp6_v[cg], e.prob);
                            else if (e.kind == 1) {
                                const int32_t st10 = fm.sm.st_1st10[e.dst];
                                for (int32_t j = 0; j < meta.clk_nz[cg]; ++j) {
                                    int32_t ta = (t_sec > 120 && t_sec - meta.clk_k[cg][j] <= 120) ? 120 : std::max(0, std::min(t_prev_max, t_sec - meta.clk_k[cg][j]));
                                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                                    for (int32_t r = 0; r < tw.n; ++r) v5_axpy(pt_acc, get_vs(tw.ti[r])[st10], e.prob * meta.clk_w[cg][j] * tw.w[r]);
                                }
                            }
                        }
                        sc.E_punt_live[iy] = pt_acc;
                    }
                }

                // Int touchback row (exact CG_PAS_BASE+7)
                auto int_tb_m1 = fm.sm.map_1st10(80);
                double e_int_tb = 0.0;
                for (int k = 0; k < int_tb_m1.n; ++k) e_int_tb += int_tb_m1.w[k] * c10_fo[(CG_PAS_BASE + 7) * N_YDL + int_tb_m1.iy[k]];

                // Kneel clock index
                const bool kn_2mw = (t_sec > 120 && t_sec - 2 <= 120);
                const int32_t ti_kn = kn_2mw ? 120 : ((t_sec <= 120) ? std::max(0, ti - 2) : ti_p1);
                const Vec5* kn_stp = get_vs(ti_kn);
                const Vec5* kn_run = kn_2mw ? kn_stp : get_vr(ti_kn);

                // Helper to evaluate MergedActionCSR + scalars -> Vec5
                auto eval_m_v5 = [&](const MergedActionCSR& csr, int32_t st, int32_t ydl, int32_t iy) -> Vec5 {
                    Vec5 v = eval_merged_v5(csr.data.data(), csr.offset[st], csr.offset[st + 1],
                                            oob_all_stop, p_oob_stop, p_oob_run,
                                            C_s, C_r, c10_ags, c10_agr, c10_agf);
                    const auto& s = csr.scalars[st];
                    if (s.w_rtd != 0.0) v5_axpy(v, ctd_v[(ydl <= 9) ? (CG_RUN_BASE + 2) : CG_RUN_TD_L], s.w_rtd);
                    if (s.w_ptd != 0.0) v5_axpy(v, ctd_v[(ydl <= 9) ? (CG_PAS_BASE + 2) : CG_PAS_TD_L], s.w_ptd);
                    for (int32_t g = 0; g < N_AG; ++g) {
                        if (s.w_td_ag[g] != 0.0) v5_axpy(v, ctd_ag[g], s.w_td_ag[g]);
                        if (s.w_saf_ag[g] != 0.0) v5_add_w(v, csf_ag[g], s.w_saf_ag[g]);
                    }
                    if (s.w_pp6 != 0.0) v5_add_w(v, cp6_v[CG_PAS_BASE + 6], s.w_pp6);
                    if (s.w_int_tb != 0.0) v5_add_w(v, e_int_tb, s.w_int_tb);
                    if (s.w_int_fld != 0.0) v5_add_w(v, sc.E_int[iy], s.w_int_fld);
                    if (s.w_rfum != 0.0) v5_add_w(v, sc.E_fum[0][iy], s.w_rfum);
                    if (s.w_pfum != 0.0) v5_add_w(v, sc.E_fum[1][iy], s.w_pfum);
                    if (s.w_dpi != 0.0) v5_axpy(v, sc.E_dpi[iy], s.w_dpi);
                    return v;
                };

                // Helper: BDB gain transition at exact clock offset k_clk (handles 2MW stop rule!)
                auto eval_bdb_gain = [&](int32_t ydl, int32_t dn, int32_t tg, int32_t gain, int32_t k_clk, bool want_stop) -> Vec5 {
                    const bool h2 = (t_sec > 120 && t_sec - k_clk <= 120);
                    const int32_t ta = h2 ? 120 : std::max(0, t_sec - k_clk);
                    const int32_t yn = ydl - gain;
                    if (yn <= 0) return eval_ft_td(ta, to_idx);
                    if (yn >= 100) return Vec5::w_only(eval_ft_saf(ta, to_idx));
                    if (gain >= tg) {
                        auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                        auto mr = fm.sm.map(yn, 1, std::min(yn, 10));
                        Vec5 acc = Vec5::zero();
                        const bool stp = (want_stop || h2 || ta == 0);
                        for (int32_t r = 0; r < tw.n; ++r) {
                            const Vec5* src = stp ? get_vs(tw.ti[r]) : get_vr(tw.ti[r]);
                            for (int k = 0; k < mr.n; ++k) v5_axpy(acc, src[mr.st[k]], tw.w[r] * mr.w[k]);
                        }
                        return acc;
                    }
                    if (dn >= 4) return Vec5::w_only(eval_ft_opp10(ta, to_idx, 100 - yn));
                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti - 1);
                    auto mr = fm.sm.map(yn, dn + 1, std::min(yn, tg - gain));
                    Vec5 acc = Vec5::zero();
                    const bool stp = (want_stop || h2 || ta == 0);
                    for (int32_t r = 0; r < tw.n; ++r) {
                        const Vec5* src = stp ? get_vs(tw.ti[r]) : get_vr(tw.ti[r]);
                        for (int k = 0; k < mr.n; ++k) v5_axpy(acc, src[mr.st[k]], tw.w[r] * mr.w[k]);
                    }
                    return acc;
                };

                // Exact post-penalty-state clock-restart delta matching MergedActionCSR (AG_ZERO / AG_EXT / AG_SHORT)
                auto pen_delta_v5 = [&](const CompactCSR& csr, int32_t st, int32_t ag_orig, const Vec5* C_pen, double wt, Vec5& out) {
                    if (wt <= 0.0) return;
                    for (int32_t i = csr.offset[st]; i < csr.offset[st + 1]; ++i) {
                        const auto& e = csr.data[i];
                        int32_t dst_st = -1;
                        if (e.kind == 0) dst_st = e.dst;
                        else if (e.kind == 1) dst_st = fm.sm.st_1st10[e.dst];
                        else continue;
                        v5_axpy(out, v5_sub(C_pen[dst_st], C_s[ag_orig * N_ST + dst_st]), wt * e.prob);
                    }
                };
                const bool use_runoff = (cfg->enable_10s_runoff != 0 && t_sec <= 60);

                // STEP 4A: evaluate all N_ST stopped states
                Vec5* vs_out = get_vs(ti);
                Vec5* vro_out = (t_sec <= 60) ? (sc.v_stop_ro.data() + size_t(ti) * N_ST) : nullptr;
                for (int32_t st = 0; st < N_ST; ++st) {
                    const int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = fm.st_iy[st];
                        const bool en_sl = use_slide && ydl >= 2 && ydl <= 15;
                        const bool en_d1 = use_slide && ydl == 1;
                        const bool has_stop1 = en_sl || en_d1;
                        const int32_t stop1_act = en_d1 ? 6 : 5;
                        const bool legal[N_ACT] = {true, true, ydl <= 60, true, ydl <= 95, en_sl, en_d1};

                    // Precompute exact 10s-runoff delta for scrimmage actions ONLY (run, pass, slide, dive1) at t_sec <= 60
                    // Uses exact ta_zero = t_prev_max matching AG_ZERO (kmap[0]) so p_ro * V_stop(ta_zero, fst) cancels identically!
                    Vec5 dp_ro = Vec5::zero();
                    bool has_dp_ro = false;
                    if (use_runoff && t_prev_max > 0) {
                        const double p_ro = inp->p_pre_grid[(qr * N_ST + st) * 3 + 1];
                        const int32_t ta_ro = std::max(0, t_sec - 10);
                        if (p_ro > 0.0 && ta_ro != t_prev_max) {
                            Vec5 vat = Vec5::zero(), var = Vec5::zero(), vsp = Vec5::zero();
                            for (int m = 0; m < meta.st_fs_n[st]; ++m) {
                                int32_t fst = meta.st_fs_st[st][m]; double fw = meta.st_fs_w[st][m];
                                v5_axpy(vat, get_vs(t_prev_max)[fst], fw);
                                v5_axpy(var, get_vs(ta_ro)[fst], fw);
                                if (!is_static && !no_cap && ot > 0) v5_axpy(vsp, vs_om1[size_t(t_prev_max) * N_ST + fst], fw);
                            }
                            Vec5 va = (!is_static && !no_cap && ot > 0 && v5_j(vsp, eff_lam, fg_viab) > v5_j(var, eff_lam, fg_viab)) ? vsp : var;
                            Vec5 vp = (vat.d[4] < va.d[4]) ? vat : va;
                            v5_axpy(dp_ro, v5_sub(vp, vat), p_ro);
                            has_dp_ro = true;
                        }
                    }

                    // Precompute pre-snap penalty Vec5 values for FG/Punt
                    Vec5 e_po = Vec5::zero(), e_pd = Vec5::zero();
                    for (int k = 0; k < meta.pen_o_n[st]; ++k) v5_axpy(e_po, C_s[AG_ZERO * N_ST + meta.pen_o_st[st][k]], meta.pen_o_w[st][k]);
                    if (meta.pen_d_10[st]) {
                        for (int k = 0; k < meta.pen_d_n[st]; ++k) v5_axpy(e_pd, c10_ags[AG_ZERO * N_YDL + meta.pen_d_st[st][k]], meta.pen_d_w[st][k]);
                    } else {
                        for (int k = 0; k < meta.pen_d_n[st]; ++k) v5_axpy(e_pd, C_s[AG_ZERO * N_ST + meta.pen_d_st[st][k]], meta.pen_d_w[st][k]);
                    }

                    // Special teams: FG, Punt, Kneel (defense box/concede invariant!)
                    Vec5 q_fg = Vec5::zero(), q_pt = Vec5::zero(), q_kn = Vec5::zero();
                    if (legal[2]) {
                        const double p_po = inp->fg_pen_rates[0], p_pd = inp->fg_pen_rates[1];
                        const double p_lv = std::max(0.0, 1.0 - p_po - p_pd);
                        const double mk = fm.fg_make_adj[0][iy], ms = 1.0 - mk;
                        const double bk = std::clamp(inp->fg_blk_rate[iy], 0.0, 1.0) * ms, nb = ms - bk;
                        double e_nb = 0.0;
                        for (int k = 0; k < meta.fg_miss_n[iy]; ++k) e_nb += meta.fg_miss_w[iy][k] * c10_fo[CG_FG * N_YDL + meta.fg_miss_iy[iy][k]];
                        q_fg = v5_lin2(e_po, p_po, e_pd, p_pd);
                        v5_axpy(q_fg, cfg_v[CG_FG], p_lv * mk);
                        v5_add_w(q_fg, e_nb, p_lv * nb);
                        v5_add_w(q_fg, sc.E_fg_blk[iy], p_lv * bk);
                    }
                    {
                        const double po_d = std::clamp(inp->punt_p_pen_off[iy], 0.0, 0.25);
                        const double pd_d = std::clamp(inp->punt_p_pen_def[iy], 0.0, 0.25);
                        const double p_lv = std::max(0.0, 1.0 - po_d - pd_d);
                        q_pt = v5_lin3(e_po, po_d, e_pd, pd_d, sc.E_punt_live[iy], p_lv);
                    }
                    if (legal[4]) {
                        for (int32_t i = fm.kneel_csr.offset[st]; i < fm.kneel_csr.offset[st + 1]; ++i) {
                            const auto& e = fm.kneel_csr.data[i];
                            if (e.kind == 4) v5_axpy(q_kn, kn_run[e.dst], e.prob);
                            else if (e.kind == 5) v5_axpy(q_kn, kn_run[fm.sm.st_1st10[e.dst]], e.prob);
                            else if (e.kind == 3) {
                                double wf = kn_2mw ? c10_agf[AG_SHORT * N_YDL + e.dst] : c10_fo[CG_KNEEL * N_YDL + e.dst];
                                v5_add_w(q_kn, wf, e.prob);
                            } else if (e.kind == 0) v5_axpy(q_kn, kn_stp[e.dst], e.prob);
                        }
                    }

                    const Vec5& rtd_v = ctd_v[(ydl <= 9) ? (CG_RUN_BASE + 2) : CG_RUN_TD_L];
                    const Vec5 sl_sp_v = has_stop1
                        ? (meta.sl_flp[st] ? Vec5::w_only(c10_agf[AG_SHORT * N_YDL + meta.sl_dst_iy[st]]) : C_r[ag_to_run_idx(AG_SHORT) * N_ST + meta.sl_dst_st[st]])
                        : Vec5::zero();

                    if (!is_nash) {
                        // Regime 0 (normal_box_marginal) OR Regime 2 (protect_sticks_bdb)
                        Vec5 q_run = eval_m_v5(fm.m0_run_csr[0][qr], st, ydl, iy);
                        Vec5 q_pas = eval_m_v5(fm.m0_pas_csr[0][qr], st, ydl, iy);
                        Vec5 q_sl = Vec5::zero();
                        if (use_pen_clk) {
                            const double pc = inp->p_pre_grid[(qr * N_ST + st) * 3 + 0];
                            const double po = inp->p_pre_grid[(qr * N_ST + st) * 3 + 1];
                            const double pd = inp->p_pre_grid[(qr * N_ST + st) * 3 + 2];
                            const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_RUN_BR;
                            const double* pb = fm.p_pas_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_PAS_BR;
                            const double p_dpi = inp->pen_dpi_pass_grid[iy];
                            Vec5 dp_pre = Vec5::zero(), dp_r = Vec5::zero(), dp_p = Vec5::zero();
                            pen_delta_v5(fm.pen_off_csr[0], st, AG_ZERO, sc.C_pen_po.data(), po, dp_pre);
                            pen_delta_v5(fm.pen_def_csr[0], st, AG_ZERO, sc.C_pen_pd.data(), pd, dp_pre);
                            pen_delta_v5(fm.pen_off_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc * rb[0], dp_r);
                            pen_delta_v5(fm.pen_def_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc * rb[1], dp_r);
                            pen_delta_v5(fm.pen_off_csr[2], st, AG_EXT,  sc.C_pen_acc.data(), pc * pb[0], dp_p);
                            pen_delta_v5(fm.pen_def_csr[2], st, AG_SHORT, sc.C_pen_acc.data(), pc * pb[1] * (1.0 - p_dpi), dp_p);
                            v5_axpy(q_run, dp_pre, 1.0); v5_axpy(q_run, dp_r, 1.0);
                            v5_axpy(q_pas, dp_pre, 1.0); v5_axpy(q_pas, dp_p, 1.0);
                        }
                        if (has_stop1) {
                            if (fm.has_sl_decel) {
                                const auto& sl_csr = fm.m0_sl_csr[0][qr];
                                q_sl = eval_m_v5(sl_csr, st, ydl, iy);
                                if (use_pen_clk) {
                                    const double pc = inp->p_pre_grid[(qr * N_ST + st) * 3 + 0];
                                    const double po = inp->p_pre_grid[(qr * N_ST + st) * 3 + 1];
                                    const double pd = inp->p_pre_grid[(qr * N_ST + st) * 3 + 2];
                                    const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + 3) * N_ST + st) * N_RUN_BR;
                                    Vec5 dp_pre = Vec5::zero(), dp_r = Vec5::zero();
                                    pen_delta_v5(fm.pen_off_csr[0], st, AG_ZERO, sc.C_pen_po.data(), po, dp_pre);
                                    pen_delta_v5(fm.pen_def_csr[0], st, AG_ZERO, sc.C_pen_pd.data(), pd, dp_pre);
                                    pen_delta_v5(fm.pen_off_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc * rb[0], dp_r);
                                    pen_delta_v5(fm.pen_def_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc * rb[1], dp_r);
                                    v5_axpy(q_sl, dp_pre, 1.0); v5_axpy(q_sl, dp_r, 1.0);
                                }
                                v5_axpy(q_sl, v5_sub(sl_sp_v, rtd_v), p_slide_stop * sl_csr.scalars[st].w_rtd);
                            } else {
                                q_sl = q_run;
                                v5_axpy(q_sl, v5_sub(sl_sp_v, rtd_v), p_slide_stop * fm.m0_run_csr[0][qr].scalars[st].w_rtd);
                            }
                        }

                        if (is_static) {
                            // Exact static script policy matching drive_pmf_engine.py
                            const bool emerg_fg = (t_sec <= 8) && (ydl <= 45);
                            const bool is_fg4 = (dn == 4) && (cfg->static_fg4_ydl >= 0) && (ydl <= cfg->static_fg4_ydl);
                            const bool in_kn = (cfg->static_kneel_y >= 0) && (ydl <= cfg->static_kneel_y) && (t_sec > cfg->static_kneel_t) && (dn < 4);
                            const bool kick_now = (cfg->static_kneel_y >= 0) && (ydl <= cfg->static_kneel_y) && (t_sec <= cfg->static_kneel_t);
                            const bool use_fg = (emerg_fg || is_fg4 || kick_now) && legal[2];
                            if (in_kn && legal[4]) {
                                vs_out[st] = q_kn;
                                if (vro_out) vro_out[st] = q_kn;
                            } else if (use_fg) {
                                vs_out[st] = q_fg;
                                if (vro_out) vro_out[st] = q_fg;
                            } else if (cfg->static_t_slide >= 0 && legal[5] && t_sec >= cfg->static_t_slide) {
                                vs_out[st] = q_sl;
                                if (vro_out) { Vec5 vr_s = q_sl; if (has_dp_ro) v5_axpy(vr_s, dp_ro, 1.0); vro_out[st] = vr_s; }
                            } else {
                                vs_out[st] = v5_lin2(q_pas, cfg->static_p_pass, q_run, 1.0 - cfg->static_p_pass);
                                if (vro_out) { Vec5 vr_s = vs_out[st]; if (has_dp_ro) v5_axpy(vr_s, dp_ro, 1.0); vro_out[st] = vr_s; }
                            }
                            if (capture_d0 || !q_buckets[qb_idx(ot, dt, ti)].empty()) {
                                for (const auto& qi : q_buckets[qb_idx(ot, dt, ti)]) {
                                    if (queries[qi.qi].st == st) {
                                        if (q_out_v5) v5_axpy(q_out_v5[qi.qi], vs_out[st], qi.w);
                                        if (qi.w > q_tmp_wmax[qi.qi]) {
                                            q_tmp_wmax[qi.qi] = qi.w;
                                            q_tmp_act[qi.qi] = in_kn ? 4 : (use_fg ? 2 : ((cfg->static_t_slide >= 0 && legal[5] && t_sec >= cfg->static_t_slide) ? 5 : (cfg->static_p_pass >= 0.5 ? 1 : 0)));
                                        }
                                    }
                                }
                            }
                        } else {
                            // Optimal offense maximizing J_lambda; if Regime 2 (BDB) and open-field (25 <= ydl <= bdb_ydl_max),
                            // solve the exact 4x3 zero-sum mixed Nash equilibrium on TRUE W_total (lambda_def = 0)!
                            // Inside red zone (ydl < 25), 2-high prevent shells do not exist -> fall back to empirical Mode 0.
                            Vec5 cand_v[N_ACT + 4];
                            int32_t cand_a[N_ACT + 4], nc = 0;
                            if (use_bdb && ydl >= 25 && ydl <= bdb_ydl_max) {
                                // Defense actions: 0=Protect-Sideline/Sticks, 1=Soft-Prevent-Shell, 2=Aggressive-Press/Blitz
                                // Offense concepts: 0=Quick-Sideline, 1=Middle-Intermediate, 2=Deep-Shot, 3=Run (empirical Mode 0)
                                Vec5 dm[4][3];
                                double M_bdb[12];
                                for (int32_t oi = 0; oi < 4; ++oi) {
                                    for (int32_t di = 0; di < 3; ++di) {
                                        Vec5 m_v = Vec5::zero();
                                        if (oi == 0) { // Quick-Sideline
                                            double pc = std::clamp(b_comp + (di == 1 ? 0.06 : (di == 0 ? -0.08 : -0.04)), 0.05, 0.88);
                                            double po = std::clamp(b_oob - (di == 0 ? d_oob : 0.0), 0.02, 0.95);
                                            int32_t gain = (di == 1) ? 7 : ((di == 0) ? 5 : 8);
                                            Vec5 vc = v5_lin2(eval_bdb_gain(ydl, dn, tg, gain, 5, true), po,
                                                              eval_bdb_gain(ydl, dn, tg, gain, 6, false), 1.0 - po);
                                            Vec5 vi = eval_bdb_gain(ydl, dn, tg, 0, 5, true);
                                            m_v = v5_lin2(vc, pc, vi, 1.0 - pc);
                                        } else if (oi == 1) { // Middle-Intermediate
                                            double pc = std::clamp(b_comp + (di == 0 ? d_sh : (di == 1 ? 0.05 : -0.07)), 0.05, 0.82);
                                            int32_t gain = 12 + ((di == 0) ? 3 : ((di == 1) ? -2 : 2));
                                            Vec5 vc = eval_bdb_gain(ydl, dn, tg, gain, 6, false);
                                            Vec5 vi = eval_bdb_gain(ydl, dn, tg, 0, 5, true);
                                            m_v = v5_lin2(vc, pc, vi, 1.0 - pc);
                                        } else if (oi == 2) { // Deep-Shot
                                            double pe = std::clamp(b_exp + (di == 2 ? (b_exp1 - b_exp) : (di == 0 ? 0.04 : -d_exp)), 0.05, 0.55);
                                            double ptd = 0.25 * pe;
                                            double pint = (di == 2) ? b_int1 : b_int2;
                                            double pinc = std::max(0.0, 1.0 - pe - pint);
                                            double ptot = pe + pint + pinc;
                                            if (ptot > 1.0) { double inv = 1.0 / ptot; ptd *= inv; pe *= inv; pint *= inv; pinc *= inv; }
                                            int32_t ta7 = (t_sec > 120 && t_sec - 7 <= 120) ? 120 : std::max(0, t_sec - 7);
                                            Vec5 v_td = eval_ft_td(ta7, to_idx);
                                            Vec5 v_big = eval_bdb_gain(ydl, dn, tg, 26, 7, false);
                                            Vec5 v_int = Vec5::w_only(eval_ft_opp10(ta7, to_idx, 100 - std::max(1, ydl - 26)));
                                            Vec5 v_inc = eval_bdb_gain(ydl, dn, tg, 0, 6, true);
                                            v5_axpy(m_v, v_td, ptd);
                                            v5_axpy(m_v, v_big, pe - ptd);
                                            v5_axpy(m_v, v_int, pint);
                                            v5_axpy(m_v, v_inc, pinc);
                                        } else { // BDB Run: real Mode 0 run transition (invariant across prevent shells)
                                            m_v = q_run;
                                        }
                                        dm[oi][di] = m_v;
                                        M_bdb[oi * 3 + di] = m_v.d[4]; // TRUE W_total (lambda_def = 0)!
                                    }
                                }
                                double veq_bdb = 0.0, peq_bdb[4] = {}, qeq_bdb[3] = {}, gap_bdb = 0.0;
                                solve_kl_zero_sum(M_bdb, 4, 3, nullptr, 0.0, 0, nullptr, veq_bdb, peq_bdb, qeq_bdb, gap_bdb);
                                if (gap_bdb > local_max_exp) local_max_exp = gap_bdb;
                                Vec5 bdb_mix[4];
                                Vec5 v_nash_bdb = Vec5::zero();
                                for (int32_t oi = 0; oi < 4; ++oi) {
                                    bdb_mix[oi] = v5_lin3(dm[oi][0], qeq_bdb[0], dm[oi][1], qeq_bdb[1], dm[oi][2], qeq_bdb[2]);
                                    if (peq_bdb[oi] > 0.0) v5_axpy(v_nash_bdb, bdb_mix[oi], peq_bdb[oi]);
                                }
                                if (std::abs(eff_lam) < 1e-12) {
                                    const int32_t top_a = (peq_bdb[3] >= std::max({peq_bdb[0], peq_bdb[1], peq_bdb[2]})) ? 0 : 1;
                                    cand_v[nc] = v_nash_bdb; cand_a[nc] = top_a; ++nc;
                                } else {
                                    for (int32_t oi = 0; oi < 4; ++oi) {
                                        cand_v[nc] = bdb_mix[oi]; cand_a[nc] = (oi == 3) ? 0 : 1; ++nc;
                                    }
                                }
                            } else {
                                cand_v[nc] = q_run; cand_a[nc] = 0; ++nc;
                                cand_v[nc] = q_pas; cand_a[nc] = 1; ++nc;
                            }
                            if (legal[2]) { cand_v[nc] = q_fg; cand_a[nc] = 2; ++nc; }
                            cand_v[nc] = q_pt; cand_a[nc] = 3; ++nc;
                            if (legal[4]) { cand_v[nc] = q_kn; cand_a[nc] = 4; ++nc; }
                            if (has_stop1) { cand_v[nc] = q_sl; cand_a[nc] = stop1_act; ++nc; }

                            int32_t bi = 0;
                            double bj = v5_j(cand_v[0], eff_lam, fg_viab);
                            for (int32_t c = 1; c < nc; ++c) {
                                double jc = v5_j(cand_v[c], eff_lam, fg_viab);
                                if (jc > bj) { bj = jc; bi = c; }
                            }
                            vs_out[st] = cand_v[bi];
                            if (vro_out) {
                                if (!has_dp_ro) {
                                    vro_out[st] = vs_out[st];
                                } else {
                                    Vec5 best_ro = cand_v[0];
                                    if (cand_a[0] == 0 || cand_a[0] == 1 || cand_a[0] == 5 || cand_a[0] == 6) {
                                        if (!(use_bdb && ydl >= 25 && ydl <= bdb_ydl_max) || cand_a[0] == 0) v5_axpy(best_ro, dp_ro, 1.0);
                                    }
                                    double best_j_ro = v5_j(best_ro, eff_lam, fg_viab);
                                    for (int32_t c = 1; c < nc; ++c) {
                                        Vec5 cv = cand_v[c];
                                        if (cand_a[c] == 0 || cand_a[c] == 1 || cand_a[c] == 5 || cand_a[c] == 6) {
                                            if (!(use_bdb && ydl >= 25 && ydl <= bdb_ydl_max) || cand_a[c] == 0) v5_axpy(cv, dp_ro, 1.0);
                                        }
                                        double jc = v5_j(cv, eff_lam, fg_viab);
                                        if (jc > best_j_ro) { best_j_ro = jc; best_ro = cv; }
                                    }
                                    vro_out[st] = best_ro;
                                }
                            }
                            for (const auto& qi : q_buckets[qb_idx(ot, dt, ti)]) {
                                if (queries[qi.qi].st == st) {
                                    if (q_out_v5) v5_axpy(q_out_v5[qi.qi], vs_out[st], qi.w);
                                    if (qi.w > q_tmp_wmax[qi.qi]) {
                                        q_tmp_wmax[qi.qi] = qi.w;
                                        q_tmp_act[qi.qi] = cand_a[bi];
                                    }
                                    if (q_out_act) {
                                        bool seen[N_ACT] = {};
                                        Vec5 best_by_a[N_ACT];
                                        double best_j_a[N_ACT];
                                        for (int32_t a = 0; a < N_ACT; ++a) best_j_a[a] = -1e30;
                                        for (int32_t c = 0; c < nc; ++c) {
                                            int32_t ac = cand_a[c];
                                            if (ac < 0 || ac >= N_ACT) continue;
                                            double jc = v5_j(cand_v[c], eff_lam, fg_viab);
                                            if (!seen[ac] || jc > best_j_a[ac]) {
                                                seen[ac] = true;
                                                best_j_a[ac] = jc;
                                                best_by_a[ac] = cand_v[c];
                                            }
                                        }
                                        for (int32_t a = 0; a < N_ACT; ++a) {
                                            if (!seen[a]) continue;
                                            const double wv = best_by_a[a].d[4];
                                            const double pv = best_by_a[a].d[0] + (fg_viab ? best_by_a[a].d[1] : 0.0);
                                            const size_t base = (size_t(qi.qi) * N_ACT + a) * 3;
                                            q_act_acc[base + 0] += qi.w * wv;
                                            q_act_acc[base + 1] += qi.w * pv;
                                            q_act_acc[base + 2] += qi.w * best_j_a[a];
                                            q_act_wsum[size_t(qi.qi) * N_ACT + a] += qi.w;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Regime 1: Nash box/concede (Mode 1 + optional concede_td)
                        Vec5 q_run[3], q_pas[3], q_sl[3];
                        const double pc_pre = inp->p_pre_grid[(qr * N_ST + st) * 3 + 0];
                        const double po_pre = inp->p_pre_grid[(qr * N_ST + st) * 3 + 1];
                        const double pd_pre = inp->p_pre_grid[(qr * N_ST + st) * 3 + 2];
                        const double p_dpi = inp->pen_dpi_pass_grid[iy];
                        Vec5 dp_pre = Vec5::zero();
                        if (use_pen_clk) {
                            pen_delta_v5(fm.pen_off_csr[0], st, AG_ZERO, sc.C_pen_po.data(), po_pre, dp_pre);
                            pen_delta_v5(fm.pen_def_csr[0], st, AG_ZERO, sc.C_pen_pd.data(), pd_pre, dp_pre);
                        }
                        for (int32_t bt = 0; bt < 3; ++bt) {
                            q_run[bt] = eval_m_v5(fm.m1_run_csr[0][qr][bt], st, ydl, iy);
                            q_pas[bt] = eval_m_v5(fm.m1_pas_csr[0][qr][bt], st, ydl, iy);
                            Vec5 dp_r = Vec5::zero(), dp_p = Vec5::zero();
                            if (use_pen_clk) {
                                const double* rb = fm.p_run_adj[0].data() + ((qr * N_BT + bt) * N_ST + st) * N_RUN_BR;
                                const double* pb = fm.p_pas_adj[0].data() + ((qr * N_BT + bt) * N_ST + st) * N_PAS_BR;
                                pen_delta_v5(fm.pen_off_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc_pre * rb[0], dp_r);
                                pen_delta_v5(fm.pen_def_csr[1], st, AG_EXT,  sc.C_pen_acc.data(), pc_pre * rb[1], dp_r);
                                pen_delta_v5(fm.pen_off_csr[2], st, AG_EXT,  sc.C_pen_acc.data(), pc_pre * pb[0], dp_p);
                                pen_delta_v5(fm.pen_def_csr[2], st, AG_SHORT, sc.C_pen_acc.data(), pc_pre * pb[1] * (1.0 - p_dpi), dp_p);
                                v5_axpy(q_run[bt], dp_pre, 1.0); v5_axpy(q_run[bt], dp_r, 1.0);
                                v5_axpy(q_pas[bt], dp_pre, 1.0); v5_axpy(q_pas[bt], dp_p, 1.0);
                            }
                            if (has_stop1) {
                                if (fm.has_sl_decel) {
                                    const auto& sl_csr = fm.m1_sl_csr[0][qr][bt];
                                    q_sl[bt] = eval_m_v5(sl_csr, st, ydl, iy);
                                    if (use_pen_clk) {
                                        v5_axpy(q_sl[bt], dp_pre, 1.0); v5_axpy(q_sl[bt], dp_r, 1.0);
                                    }
                                    v5_axpy(q_sl[bt], v5_sub(sl_sp_v, rtd_v), p_slide_stop * sl_csr.scalars[st].w_rtd);
                                } else {
                                    q_sl[bt] = q_run[bt];
                                    v5_axpy(q_sl[bt], v5_sub(sl_sp_v, rtd_v), p_slide_stop * fm.m1_run_csr[0][qr][bt].scalars[st].w_rtd);
                                }
                            }
                        }
                        const Vec5 q_run_c = v5_lin2(rtd_v, cfg->p_td_concede, q_run[1], 1.0 - cfg->p_td_concede);
                        const Vec5 q_pas_c = v5_lin2(rtd_v, cfg->p_td_concede, q_pas[1], 1.0 - cfg->p_td_concede);
                        const Vec5 q_sl_c = has_stop1
                            ? v5_lin2(v5_lin2(sl_sp_v, p_slide_stop, rtd_v, 1.0 - p_slide_stop), cfg->p_td_concede, q_sl[1], 1.0 - cfg->p_td_concede)
                            : Vec5::zero();
                        const double* q_emp = inp->p_box_grid + (qr * N_ST + st) * 3;

                        int32_t best_a = 0;
                        if (capture_d0) {
                            // Exact 2-player zero-sum KL-regularized Nash equilibrium at lambda = 0 on TRUE W_total!
                            int32_t leg_acts[N_ACT], m = 0;
                            double M[N_ACT * 3], mc[N_ACT];
                            for (int32_t a = 0; a < N_ACT; ++a) {
                                if (!legal[a]) continue;
                                int r = m++; leg_acts[r] = a;
                                if (a == 0) { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_run[b].d[4]; mc[r] = q_run_c.d[4]; }
                                else if (a == 1) { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_pas[b].d[4]; mc[r] = q_pas_c.d[4]; }
                                else if (a == 2) { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_fg.d[4]; mc[r] = q_fg.d[4]; }
                                else if (a == 3) { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_pt.d[4]; mc[r] = q_pt.d[4]; }
                                else if (a == 4) { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_kn.d[4]; mc[r] = q_kn.d[4]; }
                                else { for (int b = 0; b < 3; ++b) M[r * 3 + b] = q_sl[b].d[4]; mc[r] = q_sl_c.d[4]; }
                            }
                            double veq, peq[N_ACT] = {}, qeq[4] = {}, gap = 0.0;
                            solve_kl_zero_sum(M, m, 3, q_emp, cfg->lambda_kl, use_concede ? 1 : 0, mc, veq, peq, qeq, gap);
                            if (gap > local_max_exp) local_max_exp = gap;
                            // Store locked defense mix d*(0)
                            size_t sl = lock_out->slot(ot, dt, ti, st);
                            for (int b = 0; b < 4; ++b) lock_out->pi_def[sl * 4 + b] = float(qeq[b]);
                            // Propagate 5-channel Vec5 under equilibrium (pi_off, pi_def)!
                            Vec5 mix_v = Vec5::zero();
                            double best_p = -1.0;
                            for (int32_t r = 0; r < m; ++r) {
                                int32_t a = leg_acts[r];
                                double pa = peq[r];
                                if (pa > best_p) { best_p = pa; best_a = a; }
                                if (pa <= 0.0) continue;
                                Vec5 va = Vec5::zero();
                                if (a == 0) { va = v5_lin3(q_run[0], qeq[0], q_run[1], qeq[1], q_run[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(va, q_run_c, qeq[3]); }
                                else if (a == 1) { va = v5_lin3(q_pas[0], qeq[0], q_pas[1], qeq[1], q_pas[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(va, q_pas_c, qeq[3]); }
                                else if (a == 2) va = q_fg;
                                else if (a == 3) va = q_pt;
                                else if (a == 4) va = q_kn;
                                else { va = v5_lin3(q_sl[0], qeq[0], q_sl[1], qeq[1], q_sl[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(va, q_sl_c, qeq[3]); }
                                v5_axpy(mix_v, va, pa);
                            }
                            vs_out[st] = mix_v;
                            if (vro_out) {
                                if (!has_dp_ro) {
                                    vro_out[st] = mix_v;
                                } else {
                                    double ro_wt = 1.0 - (use_concede ? qeq[3] * cfg->p_td_concede : 0.0);
                                    Vec5 vr_ro = v5_lin3(q_run[0], qeq[0], q_run[1], qeq[1], q_run[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(vr_ro, q_run_c, qeq[3]);
                                    Vec5 vp_ro = v5_lin3(q_pas[0], qeq[0], q_pas[1], qeq[1], q_pas[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(vp_ro, q_pas_c, qeq[3]);
                                    v5_axpy(vr_ro, dp_ro, ro_wt); v5_axpy(vp_ro, dp_ro, ro_wt);
                                    Vec5 best_ro = vr_ro; double best_jr = v5_j(vr_ro, eff_lam, fg_viab);
                                    { double j = v5_j(vp_ro, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vp_ro; } }
                                    if (legal[2]) { double j = v5_j(q_fg, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_fg; } }
                                    { double j = v5_j(q_pt, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_pt; } }
                                    if (legal[4]) { double j = v5_j(q_kn, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_kn; } }
                                    if (has_stop1) {
                                        Vec5 vsl_ro = v5_lin3(q_sl[0], qeq[0], q_sl[1], qeq[1], q_sl[2], qeq[2]); if (qeq[3] > 0.0) v5_axpy(vsl_ro, q_sl_c, qeq[3]);
                                        v5_axpy(vsl_ro, dp_ro, ro_wt);
                                        double j = v5_j(vsl_ro, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vsl_ro; }
                                    }
                                    vro_out[st] = best_ro;
                                }
                            }
                        } else if (use_locked_d0) {
                            // Regime 2(a): defense locked to d*(0); offense maximizes UNCLIPPED J_lambda!
                            size_t sl = lock_in->slot(ot, dt, ti, st);
                            const double q0 = lock_in->pi_def[sl * 4 + 0];
                            const double q1 = lock_in->pi_def[sl * 4 + 1];
                            const double q2 = lock_in->pi_def[sl * 4 + 2];
                            const double q3 = lock_in->pi_def[sl * 4 + 3];
                            Vec5 vr = v5_lin3(q_run[0], q0, q_run[1], q1, q_run[2], q2); if (q3 > 0.0) v5_axpy(vr, q_run_c, q3);
                            Vec5 vp = v5_lin3(q_pas[0], q0, q_pas[1], q1, q_pas[2], q2); if (q3 > 0.0) v5_axpy(vp, q_pas_c, q3);
                            Vec5 vsl = Vec5::zero();
                            if (has_stop1) { vsl = v5_lin3(q_sl[0], q0, q_sl[1], q1, q_sl[2], q2); if (q3 > 0.0) v5_axpy(vsl, q_sl_c, q3); }
                            Vec5 best_v = vr; double best_j = v5_j(vr, eff_lam, fg_viab); best_a = 0;
                            double jp = v5_j(vp, eff_lam, fg_viab); if (jp > best_j) { best_j = jp; best_v = vp; best_a = 1; }
                            if (legal[2]) { double j = v5_j(q_fg, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_fg; best_a = 2; } }
                            { double j = v5_j(q_pt, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_pt; best_a = 3; } }
                            if (legal[4]) { double j = v5_j(q_kn, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_kn; best_a = 4; } }
                            if (has_stop1) { double j = v5_j(vsl, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = vsl; best_a = stop1_act; } }
                            vs_out[st] = best_v;
                            if (vro_out) {
                                if (!has_dp_ro) {
                                    vro_out[st] = best_v;
                                } else {
                                    double ro_wt = 1.0 - (use_concede ? q3 * cfg->p_td_concede : 0.0);
                                    v5_axpy(vr, dp_ro, ro_wt); v5_axpy(vp, dp_ro, ro_wt);
                                    Vec5 best_ro = vr; double best_jr = v5_j(vr, eff_lam, fg_viab);
                                    { double j = v5_j(vp, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vp; } }
                                    if (legal[2]) { double j = v5_j(q_fg, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_fg; } }
                                    { double j = v5_j(q_pt, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_pt; } }
                                    if (legal[4]) { double j = v5_j(q_kn, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_kn; } }
                                    if (has_stop1) { v5_axpy(vsl, dp_ro, ro_wt); double j = v5_j(vsl, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vsl; } }
                                    vro_out[st] = best_ro;
                                }
                            }
                        } else {
                            // Regime 2(b): Stackelberg d_BR(a) minimizing TRUE W_total (lambda_def = 0)!
                            Vec5 vr = eval_def_kl_br(q_run, use_concede, q_run_c, q_emp, cfg->lambda_kl, nullptr);
                            Vec5 vp = eval_def_kl_br(q_pas, use_concede, q_pas_c, q_emp, cfg->lambda_kl, nullptr);
                            Vec5 vsl = has_stop1 ? eval_def_kl_br(q_sl, use_concede, q_sl_c, q_emp, cfg->lambda_kl, nullptr) : Vec5::zero();
                            Vec5 best_v = vr; double best_j = v5_j(vr, eff_lam, fg_viab); best_a = 0;
                            double jp = v5_j(vp, eff_lam, fg_viab); if (jp > best_j) { best_j = jp; best_v = vp; best_a = 1; }
                            if (legal[2]) { double j = v5_j(q_fg, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_fg; best_a = 2; } }
                            { double j = v5_j(q_pt, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_pt; best_a = 3; } }
                            if (legal[4]) { double j = v5_j(q_kn, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = q_kn; best_a = 4; } }
                            if (has_stop1) { double j = v5_j(vsl, eff_lam, fg_viab); if (j > best_j) { best_j = j; best_v = vsl; best_a = stop1_act; } }
                            vs_out[st] = best_v;
                            if (vro_out) {
                                if (!has_dp_ro) {
                                    vro_out[st] = best_v;
                                } else {
                                    Vec5 qr_ro[3], qp_ro[3], qs_ro[3];
                                    for (int32_t bt = 0; bt < 3; ++bt) {
                                        qr_ro[bt] = q_run[bt]; v5_axpy(qr_ro[bt], dp_ro, 1.0);
                                        qp_ro[bt] = q_pas[bt]; v5_axpy(qp_ro[bt], dp_ro, 1.0);
                                        if (has_stop1) { qs_ro[bt] = q_sl[bt]; v5_axpy(qs_ro[bt], dp_ro, 1.0); }
                                    }
                                    Vec5 qrc_ro = v5_lin2(rtd_v, cfg->p_td_concede, qr_ro[1], 1.0 - cfg->p_td_concede);
                                    Vec5 qpc_ro = v5_lin2(rtd_v, cfg->p_td_concede, qp_ro[1], 1.0 - cfg->p_td_concede);
                                    Vec5 qsc_ro = has_stop1 ? v5_lin2(v5_lin2(sl_sp_v, p_slide_stop, rtd_v, 1.0 - p_slide_stop), cfg->p_td_concede, qs_ro[1], 1.0 - cfg->p_td_concede) : Vec5::zero();
                                    Vec5 vr_ro = eval_def_kl_br(qr_ro, use_concede, qrc_ro, q_emp, cfg->lambda_kl, nullptr);
                                    Vec5 vp_ro = eval_def_kl_br(qp_ro, use_concede, qpc_ro, q_emp, cfg->lambda_kl, nullptr);
                                    Vec5 vsl_ro = has_stop1 ? eval_def_kl_br(qs_ro, use_concede, qsc_ro, q_emp, cfg->lambda_kl, nullptr) : Vec5::zero();
                                    Vec5 best_ro = vr_ro; double best_jr = v5_j(vr_ro, eff_lam, fg_viab);
                                    { double j = v5_j(vp_ro, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vp_ro; } }
                                    if (legal[2]) { double j = v5_j(q_fg, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_fg; } }
                                    { double j = v5_j(q_pt, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_pt; } }
                                    if (legal[4]) { double j = v5_j(q_kn, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = q_kn; } }
                                    if (has_stop1) { double j = v5_j(vsl_ro, eff_lam, fg_viab); if (j > best_jr) { best_jr = j; best_ro = vsl_ro; } }
                                    vro_out[st] = best_ro;
                                }
                            }
                        }
                        for (const auto& qi : q_buckets[qb_idx(ot, dt, ti)]) {
                            if (queries[qi.qi].st == st) {
                                if (q_out_v5) v5_axpy(q_out_v5[qi.qi], vs_out[st], qi.w);
                                if (qi.w > q_tmp_wmax[qi.qi]) {
                                    q_tmp_wmax[qi.qi] = qi.w;
                                    q_tmp_act[qi.qi] = best_a;
                                }
                                if (q_out_act) {
                                    auto acc_r1 = [&](int32_t a, const Vec5& vv) {
                                        if (a < 0 || a >= N_ACT) return;
                                        const double wv = vv.d[4];
                                        const double pv = vv.d[0] + (fg_viab ? vv.d[1] : 0.0);
                                        const double jv = v5_j(vv, eff_lam, fg_viab);
                                        const size_t base = (size_t(qi.qi) * N_ACT + a) * 3;
                                        q_act_acc[base + 0] += qi.w * wv;
                                        q_act_acc[base + 1] += qi.w * pv;
                                        q_act_acc[base + 2] += qi.w * jv;
                                        q_act_wsum[size_t(qi.qi) * N_ACT + a] += qi.w;
                                    };
                                    if (capture_d0) {
                                        size_t sl = lock_out->slot(ot, dt, ti, st);
                                        const double q0 = lock_out->pi_def[sl * 4 + 0];
                                        const double q1 = lock_out->pi_def[sl * 4 + 1];
                                        const double q2 = lock_out->pi_def[sl * 4 + 2];
                                        const double q3 = lock_out->pi_def[sl * 4 + 3];
                                        Vec5 vr = v5_lin3(q_run[0], q0, q_run[1], q1, q_run[2], q2); if (q3 > 0.0) v5_axpy(vr, q_run_c, q3);
                                        Vec5 vp = v5_lin3(q_pas[0], q0, q_pas[1], q1, q_pas[2], q2); if (q3 > 0.0) v5_axpy(vp, q_pas_c, q3);
                                        acc_r1(0, vr); acc_r1(1, vp);
                                        if (legal[2]) acc_r1(2, q_fg);
                                        acc_r1(3, q_pt);
                                        if (legal[4]) acc_r1(4, q_kn);
                                        if (has_stop1) {
                                            Vec5 vsl = v5_lin3(q_sl[0], q0, q_sl[1], q1, q_sl[2], q2); if (q3 > 0.0) v5_axpy(vsl, q_sl_c, q3);
                                            acc_r1(stop1_act, vsl);
                                        }
                                    } else if (use_locked_d0) {
                                        size_t sl = lock_in->slot(ot, dt, ti, st);
                                        const double q0 = lock_in->pi_def[sl * 4 + 0];
                                        const double q1 = lock_in->pi_def[sl * 4 + 1];
                                        const double q2 = lock_in->pi_def[sl * 4 + 2];
                                        const double q3 = lock_in->pi_def[sl * 4 + 3];
                                        Vec5 vr = v5_lin3(q_run[0], q0, q_run[1], q1, q_run[2], q2); if (q3 > 0.0) v5_axpy(vr, q_run_c, q3);
                                        Vec5 vp = v5_lin3(q_pas[0], q0, q_pas[1], q1, q_pas[2], q2); if (q3 > 0.0) v5_axpy(vp, q_pas_c, q3);
                                        acc_r1(0, vr); acc_r1(1, vp);
                                        if (legal[2]) acc_r1(2, q_fg);
                                        acc_r1(3, q_pt);
                                        if (legal[4]) acc_r1(4, q_kn);
                                        if (has_stop1) {
                                            Vec5 vsl = v5_lin3(q_sl[0], q0, q_sl[1], q1, q_sl[2], q2); if (q3 > 0.0) v5_axpy(vsl, q_sl_c, q3);
                                            acc_r1(stop1_act, vsl);
                                        }
                                    } else {
                                        Vec5 vr = eval_def_kl_br(q_run, use_concede, q_run_c, q_emp, cfg->lambda_kl, nullptr);
                                        Vec5 vp = eval_def_kl_br(q_pas, use_concede, q_pas_c, q_emp, cfg->lambda_kl, nullptr);
                                        acc_r1(0, vr); acc_r1(1, vp);
                                        if (legal[2]) acc_r1(2, q_fg);
                                        acc_r1(3, q_pt);
                                        if (legal[4]) acc_r1(4, q_kn);
                                        if (has_stop1) {
                                            Vec5 vsl = eval_def_kl_br(q_sl, use_concede, q_sl_c, q_emp, cfg->lambda_kl, nullptr);
                                            acc_r1(stop1_act, vsl);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } // end st loop (Step 4A)

                // STEP 4B: Running-clock decisions (Exact 1s dead-clock through t<=120, 10s runoff <=60, off_to, def_to, spike)
                const int32_t t_bl = (t_sec > 120 && t_sec - 38 <= 120) ? 120 : std::max(0, t_sec - 38);
                const TiInterp tiw_bl = tsec_to_ti_weights(t_bl, dt_mode, ti);
                const bool oto_2mw = (t_sec > 120 && t_sec - off_delay <= 120);
                const int32_t t_oto = oto_2mw ? 120 : std::max(0, t_sec - off_delay);
                const TiInterp tiw_oto = tsec_to_ti_weights(t_oto, dt_mode, ti);
                const bool dto_2mw = (t_sec > 120 && t_sec - def_delay <= 120);
                const int32_t t_dto = dto_2mw ? 120 : std::max(0, t_sec - def_delay);
                const TiInterp tiw_dto = tsec_to_ti_weights(t_dto, dt_mode, ti);

                // Dead-clock knot/exact weights for current (qr, cb)
                int32_t dc_tir_list[DEAD_CLK_LEN], n_dc_tir = 0;
                double dc_tir_w[3][DEAD_CLK_LEN] = {};
                constexpr int32_t MAX_RO_K = 64;
                int32_t dc_k_list[MAX_RO_K], n_dc_k = 0, k_ta_arr[MAX_RO_K];
                double dc_wk_map[3][MAX_RO_K] = {};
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
                                    int32_t slot = -1;
                                    for (int32_t i = 0; i < n_dc_tir; ++i) if (dc_tir_list[i] == tw.ti[r]) { slot = i; break; }
                                    if (slot < 0) { slot = n_dc_tir; dc_tir_list[n_dc_tir++] = tw.ti[r]; }
                                    dc_tir_w[tm_m][slot] += wx * tw.w[r];
                                }
                            };
                            if (ta > 120) {
                                int32_t ta_lo = 120 + ((ta - 120) & ~7);
                                int32_t ta_hi = std::min(t_prev_max, ta_lo + 8);
                                if (ta_hi > 360) ta_hi = 360;
                                double frac = (ta_hi > ta_lo) ? (double(ta - ta_lo) / double(ta_hi - ta_lo)) : 0.0;
                                if (t_sec > 120 && ta_lo < 120) ta_lo = 120;
                                add_ta(ta_lo, wk * (1.0 - frac));
                                add_ta(ta_hi, wk * frac);
                            } else {
                                add_ta(ta, wk); // Exact 1s dead-clock resolution for ALL t_sec <= 120!
                            }
                        } else {
                            int32_t ke = t_sec - ta;
                            if (ke >= 0 && ke < MAX_RO_K) { dc_wk_map[tm_m][ke] += wk; k_used[ke] = true; }
                        }
                    }
                }
                if (use_runoff) {
                    for (int k = 0; k < MAX_RO_K; ++k) if (k_used[k]) {
                        dc_k_list[n_dc_k++] = k;
                        k_ta_arr[k] = std::max(0, t_sec - k);
                    }
                }
                int32_t sp_u_tir[DEAD_CLK_LEN], sp_u_flag[DEAD_CLK_LEN], n_sp_u = 0; double sp_u_w[DEAD_CLK_LEN] = {};
                for (int32_t j = 0; j < meta.sp_nz; ++j) {
                    int32_t k = meta.sp_k[j]; bool h2 = (t_sec > 120 && t_sec - k <= 120);
                    int32_t ta = h2 ? 120 : std::max(0, t_sec - k);
                    int32_t flg = (h2 || ta == 0) ? 0 : 1;
                    auto tw = tsec_to_ti_weights(ta, dt_mode, ti);
                    for (int32_t r = 0; r < tw.n; ++r) {
                        int32_t slot = -1;
                        for (int32_t i = 0; i < n_sp_u; ++i) if (sp_u_tir[i] == tw.ti[r] && sp_u_flag[i] == flg) { slot = i; break; }
                        if (slot < 0) { slot = n_sp_u; sp_u_tir[n_sp_u] = tw.ti[r]; sp_u_flag[n_sp_u] = flg; ++n_sp_u; }
                        sp_u_w[slot] += meta.sp_w[j] * tw.w[r];
                    }
                }

                Vec5* vr_out = get_vr(ti);
                for (int32_t st = 0; st < N_ST; ++st) {
                    Vec5 vt[3] = {Vec5::zero(), Vec5::zero(), Vec5::zero()};
                    if (!use_runoff) {
                        for (int32_t di = 0; di < n_dc_tir; ++di) {
                            const Vec5& src = get_vs(dc_tir_list[di])[st];
                            for (int tm_m = 0; tm_m < 3; ++tm_m) {
                                if (dc_tir_w[tm_m][di] > 0.0) v5_axpy(vt[tm_m], src, dc_tir_w[tm_m][di]);
                            }
                        }
                    } else {
                        for (int32_t ki = 0; ki < n_dc_k; ++ki) {
                            const int32_t k = dc_k_list[ki];
                            const int32_t ta = k_ta_arr[k];
                            const Vec5& ve = sc.v_stop_ro[size_t(ta) * N_ST + st];
                            for (int tm_m = 0; tm_m < 3; ++tm_m) {
                                if (dc_wk_map[tm_m][k] > 0.0) v5_axpy(vt[tm_m], ve, dc_wk_map[tm_m][k]);
                            }
                        }
                    }

                    if (is_static) {
                        const int32_t st_tm = std::clamp(cfg->static_tempo, 0, 2);
                        vr_out[st] = vt[st_tm];
                        continue;
                    }

                    // 38s exact bleed option
                    Vec5 v_bl = Vec5::zero();
                    for (int32_t r = 0; r < tiw_bl.n; ++r) v5_axpy(v_bl, get_vs(tiw_bl.ti[r])[st], tiw_bl.w[r]);
                    // off_to
                    Vec5 v_oto = Vec5::zero();
                    const bool has_oto = (ot > 0) && !no_cap;
                    if (has_oto) {
                        const Vec5* src_oto = oto_2mw ? vs_cur : vs_om1;
                        for (int32_t r = 0; r < tiw_oto.n; ++r) v5_axpy(v_oto, src_oto[size_t(tiw_oto.ti[r]) * N_ST + st], tiw_oto.w[r]);
                    }
                    // spike (down <= 3)
                    Vec5 v_sp = Vec5::zero();
                    const int32_t dn = inp->state_down[st], st_sp = meta.st_after_spike[st];
                    const bool has_sp = (dn <= 3) && !no_cap;
                    if (has_sp) {
                        for (int32_t si = 0; si < n_sp_u; ++si) {
                            int32_t dst_st = sp_u_flag[si] ? st_sp : st;
                            v5_axpy(v_sp, get_vs(sp_u_tir[si])[dst_st], sp_u_w[si]);
                        }
                    }

                    // Offense picks running-clock action maximizing UNCLIPPED J_lambda
                    // forced_tempo: -1=all, 0=normal, 1=hurry, 2=bleed (incl. bleed38)
                    Vec5 bh = Vec5::zero(); double bh_j = -1e18; int32_t bt = 0;
                    auto try_run = [&](const Vec5& cand, int32_t id) {
                        double j = v5_j(cand, eff_lam, fg_viab);
                        if (j > bh_j) { bh_j = j; bh = cand; bt = id; }
                    };
                    if (forced_tempo < 0 || forced_tempo == 0) try_run(vt[0], 0);
                    if (forced_tempo < 0 || forced_tempo == 1) try_run(vt[1], 1);
                    if (forced_tempo < 0 || forced_tempo == 2) { try_run(vt[2], 2); try_run(v_bl, 2); }
                    if (has_oto) try_run(v_oto, 3);
                    if (has_sp) try_run(v_sp, 4);

                    // Defense TO decision (minimizing TRUE W_total, NEVER J_lambda!)
                    uint8_t use_dto = 0;
                    Vec5 final_vr = bh;
                    if (dt > 0) {
                        Vec5 v_dto = Vec5::zero();
                        const Vec5* src_dto = dto_2mw ? vs_cur : vs_dm1;
                        for (int32_t r = 0; r < tiw_dto.n; ++r) v5_axpy(v_dto, src_dto[size_t(tiw_dto.ti[r]) * N_ST + st], tiw_dto.w[r]);
                        const bool pick_oto_on_def = has_oto && (v5_j(v_oto, eff_lam, fg_viab) > v5_j(v_dto, eff_lam, fg_viab));
                        Vec5 dopt = pick_oto_on_def ? v_oto : v_dto;
                        if (capture_d0) {
                            if (dopt.d[4] < bh.d[4]) {
                                final_vr = dopt;
                                use_dto = pick_oto_on_def ? 0 : 1;
                            }
                            lock_out->def_to[lock_out->slot(ot, dt, ti, st)] = use_dto;
                        } else if (use_locked_d0) {
                            uint8_t d0 = lock_in->def_to[lock_in->slot(ot, dt, ti, st)];
                            if (d0) { final_vr = dopt; use_dto = 1; }
                        } else {
                            if (dopt.d[4] < bh.d[4]) {
                                final_vr = dopt;
                                use_dto = pick_oto_on_def ? 0 : 1;
                            }
                        }
                    }
                    vr_out[st] = final_vr;
                    for (const auto& qi : q_buckets[qb_idx(ot, dt, ti)]) {
                        if (queries[qi.qi].st == st && qi.w >= q_tmp_wmax[qi.qi] - 1e-12) {
                            q_tmp_run[qi.qi] = bt;
                            q_tmp_dto[qi.qi] = int32_t(use_dto);
                        }
                    }
                } // end st loop (Step 4B)
            } // end ti loop
        } // end dt loop
    } // end ot loop

    if (q_best_act) for (int32_t qi = 0; qi < n_queries; ++qi) q_best_act[qi] = q_tmp_act[qi];
    if (q_best_run_act) for (int32_t qi = 0; qi < n_queries; ++qi) q_best_run_act[qi] = q_tmp_run[qi];
    if (q_def_to_flag) for (int32_t qi = 0; qi < n_queries; ++qi) q_def_to_flag[qi] = q_tmp_dto[qi];
    if (q_out_act) {
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            for (int32_t a = 0; a < N_ACT; ++a) {
                const size_t base = (size_t(qi) * N_ACT + a) * 3;
                const double ws = q_act_wsum[size_t(qi) * N_ACT + a];
                if (ws > 0.0) {
                    const double inv = 1.0 / ws;
                    q_out_act[base + 0] = q_act_acc[base + 0] * inv;
                    q_out_act[base + 1] = q_act_acc[base + 1] * inv;
                    q_out_act[base + 2] = q_act_acc[base + 2] * inv;
                } else {
                    q_out_act[base + 0] = -1.0;
                    q_out_act[base + 1] = -1.0;
                    q_out_act[base + 2] = nan_v;
                }
            }
        }
    }
    if (max_exploit_out && local_max_exp > *max_exploit_out) *max_exploit_out = local_max_exp;
}

} // namespace

#include "frontier_batch16f.hpp"

// ============================================================================
// Exported C-ABI Entry Points
// ============================================================================
extern "C" {

// Main Step 2/3 entry point: sweep an arbitrary lambda grid for ONE sd using OpenMP across lambdas!
// out_v5 shape: [n_lambdas * n_queries * 5] = [P_TD, P_FG, EW_viable, Et_viable, W_total]
int32_t run_frontier_band_grid_c(
    const SolverInputs* inp,
    const FrontierConfig* cfg,
    const FrozenSdTerminals* ft,
    const BdbParams* bdb,
    const double* lambda_grid,
    int32_t n_lambdas,
    const FrontierQuery* queries,
    int32_t n_queries,
    double* out_v5,
    int32_t* out_best_act,
    int32_t* out_best_run_act,
    int32_t* out_def_to_flag,
    double* cons_err_out,
    double* max_exploit_out
) {
    if (!inp || !cfg || !ft || !lambda_grid || n_lambdas <= 0 || !queries || n_queries <= 0 || !out_v5) return -1;
    const int32_t n_thr = (cfg->n_threads > 0) ? cfg->n_threads : 1;
#ifdef _OPENMP
    omp_set_num_threads(n_thr);
#endif
    // Build shared FP64 FactoredModel ONCE
    SolverConfig scfg{};
    scfg.solver_mode = (cfg->regime == 1) ? 1 : 0;
    scfg.dt_mode = cfg->dt_mode;
    scfg.t_max_sec = cfg->t_max_sec;
    scfg.enable_slide = cfg->enable_slide;
    scfg.enable_concede_td = cfg->enable_concede_td;
    scfg.enable_10s_runoff = cfg->enable_10s_runoff;
    scfg.pregame_wp = 0.5;
    scfg.lambda_kl = cfg->lambda_kl;
    scfg.p_td_concede = cfg->p_td_concede;
    FactoredModel fm;
    const bool use_b16f = (cfg->policy_mode != 5);
    fm.build(inp, &scfg, use_b16f);
    if (cons_err_out) *cons_err_out = fm.max_cons_err;

    FrontierMeta meta;
    meta.init(inp, fm, ft, cfg->dt_mode, cfg->t_max_sec);

    const int32_t max_ot = std::clamp(cfg->max_o_to, 0, 3);
    const int32_t max_dt = std::clamp(cfg->max_d_to, 0, 3);
    double global_exp = 0.0;

    // For Regime 1 defense_mode==0: compute locked d*(0) ONCE at lambda=0.0 first!
    LockedDefense0 locked_d0;
    const LockedDefense0* lock_ptr = nullptr;
    if (cfg->regime == 1 && cfg->defense_mode == 0) {
        locked_d0.allocate(meta.n_t, max_ot, max_dt);
        ThreadScratch ts0;
        std::vector<Vec5> dummy_q(n_queries);
        solve_single_drive_lambda(
            inp, fm, meta, ft, cfg, bdb, 0.0, 0,
            nullptr, &locked_d0,
            queries, n_queries, dummy_q.data(),
            nullptr, nullptr, nullptr, &global_exp, ts0
        );
        lock_ptr = &locked_d0;
    }

    if (use_b16f) {
        Batch16FScratch bsc;
        bsc.ensure(meta.n_t, max_dt);
        for (int32_t li0 = 0; li0 < n_lambdas; li0 += BATCH_LF) {
            const int32_t n_act = std::min(BATCH_LF, n_lambdas - li0);
            double lb[BATCH_LF] = {};
            for (int32_t b = 0; b < n_act; ++b) lb[b] = lambda_grid[li0 + b];
            for (int32_t b = n_act; b < BATCH_LF; ++b) lb[b] = lb[0];
            solve_single_drive_batch16f(
                inp, fm, meta, ft, cfg, bdb, lb, n_act, cfg->policy_mode, lock_ptr,
                queries, n_queries,
                out_v5 + size_t(li0) * n_queries * 5,
                out_best_act ? (out_best_act + size_t(li0) * n_queries) : nullptr,
                out_best_run_act ? (out_best_run_act + size_t(li0) * n_queries) : nullptr,
                out_def_to_flag ? (out_def_to_flag + size_t(li0) * n_queries) : nullptr,
                bsc
            );
        }
    } else {
        const int32_t pool_n = std::min(n_thr, n_lambdas);
        std::vector<ThreadScratch> scratches(pool_n);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(pool_n) reduction(max:global_exp)
        for (int32_t li = 0; li < n_lambdas; ++li) {
            int32_t tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            Vec5* dst = reinterpret_cast<Vec5*>(out_v5 + size_t(li) * n_queries * 5);
            int32_t* dst_a = out_best_act ? (out_best_act + size_t(li) * n_queries) : nullptr;
            int32_t* dst_r = out_best_run_act ? (out_best_run_act + size_t(li) * n_queries) : nullptr;
            int32_t* dst_d = out_def_to_flag ? (out_def_to_flag + size_t(li) * n_queries) : nullptr;
            double lexp = 0.0;
            solve_single_drive_lambda(
                inp, fm, meta, ft, cfg, bdb, lambda_grid[li], cfg->policy_mode,
                lock_ptr, nullptr,
                queries, n_queries, dst,
                dst_a, dst_r, dst_d, &lexp, scratches[tid]
            );
            if (lexp > global_exp) global_exp = lexp;
        }
    }

    if (max_exploit_out) *max_exploit_out = global_exp;
    double max_drift = 0.0;
    for (int32_t li = 0; li < n_lambdas; ++li)
        for (int32_t qi = 0; qi < n_queries; ++qi)
            v5_clamp_and_track(out_v5 + (size_t(li) * n_queries + qi) * 5, max_drift);
    g_last_frontier_max_raw_drift = max_drift;
    return 0;
}

double get_last_frontier_max_raw_drift_c() {
    return g_last_frontier_max_raw_drift;
}

// Strictly additive C-ABI helper for Study 4C:
// Evaluates FP64 single-drive frontier AND writes per-action (W_total, P_viable, J_lambda)
// for all N_ACT=7 actions (0=run, 1=pass, 2=fg, 3=punt, 4=kneel, 5=slide, 6=dive1).
// Illegal actions write W_total=-1.0, P_viable=-1.0, J_lambda=NaN.
// out_q_act shape: [n_lambdas * n_queries * 7 * 3]
int32_t run_frontier_band_grid_with_q_c(
    const SolverInputs* inp,
    const FrontierConfig* cfg,
    const FrozenSdTerminals* ft,
    const BdbParams* bdb,
    const double* lambda_grid,
    int32_t n_lambdas,
    const FrontierQuery* queries,
    int32_t n_queries,
    double* out_v5,
    double* out_q_act,
    int32_t* out_best_act,
    int32_t* out_best_run_act,
    int32_t* out_def_to_flag,
    double* cons_err_out,
    double* max_exploit_out
) {
    if (!inp || !cfg || !ft || !lambda_grid || n_lambdas <= 0 || !queries || n_queries <= 0 || !out_v5 || !out_q_act) return -1;
    const int32_t n_thr = (cfg->n_threads > 0) ? cfg->n_threads : 1;
#ifdef _OPENMP
    omp_set_num_threads(n_thr);
#endif
    SolverConfig scfg{};
    scfg.solver_mode = (cfg->regime == 1) ? 1 : 0;
    scfg.dt_mode = cfg->dt_mode;
    scfg.t_max_sec = cfg->t_max_sec;
    scfg.enable_slide = cfg->enable_slide;
    scfg.enable_concede_td = cfg->enable_concede_td;
    scfg.enable_10s_runoff = cfg->enable_10s_runoff;
    scfg.pregame_wp = 0.5;
    scfg.lambda_kl = cfg->lambda_kl;
    scfg.p_td_concede = cfg->p_td_concede;
    FactoredModel fm;
    fm.build(inp, &scfg, false);
    if (cons_err_out) *cons_err_out = fm.max_cons_err;

    FrontierMeta meta;
    meta.init(inp, fm, ft, cfg->dt_mode, cfg->t_max_sec);

    const int32_t max_ot = std::clamp(cfg->max_o_to, 0, 3);
    const int32_t max_dt = std::clamp(cfg->max_d_to, 0, 3);
    double global_exp = 0.0;

    LockedDefense0 locked_d0;
    const LockedDefense0* lock_ptr = nullptr;
    if (cfg->regime == 1 && cfg->defense_mode == 0) {
        locked_d0.allocate(meta.n_t, max_ot, max_dt);
        ThreadScratch ts0;
        std::vector<Vec5> dummy_q(n_queries);
        solve_single_drive_lambda(
            inp, fm, meta, ft, cfg, bdb, 0.0, 0,
            nullptr, &locked_d0,
            queries, n_queries, dummy_q.data(),
            nullptr, nullptr, nullptr, &global_exp, ts0
        );
        lock_ptr = &locked_d0;
    }

    const int32_t pool_n = std::min(n_thr, n_lambdas);
    std::vector<ThreadScratch> scratches(pool_n);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(pool_n) reduction(max:global_exp)
    for (int32_t li = 0; li < n_lambdas; ++li) {
        int32_t tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        Vec5* dst = reinterpret_cast<Vec5*>(out_v5 + size_t(li) * n_queries * 5);
        double* dst_q = out_q_act + size_t(li) * n_queries * N_ACT * 3;
        int32_t* dst_a = out_best_act ? (out_best_act + size_t(li) * n_queries) : nullptr;
        int32_t* dst_r = out_best_run_act ? (out_best_run_act + size_t(li) * n_queries) : nullptr;
        int32_t* dst_d = out_def_to_flag ? (out_def_to_flag + size_t(li) * n_queries) : nullptr;
        double lexp = 0.0;
        solve_single_drive_lambda(
            inp, fm, meta, ft, cfg, bdb, lambda_grid[li], cfg->policy_mode,
            lock_ptr, nullptr,
            queries, n_queries, dst,
            dst_a, dst_r, dst_d, &lexp, scratches[tid], dst_q
        );
        if (lexp > global_exp) global_exp = lexp;
    }

    if (max_exploit_out) *max_exploit_out = global_exp;
    double max_drift = 0.0;
    for (int32_t li = 0; li < n_lambdas; ++li)
        for (int32_t qi = 0; qi < n_queries; ++qi)
            v5_clamp_and_track(out_v5 + (size_t(li) * n_queries + qi) * 5, max_drift);
    g_last_frontier_max_raw_drift = max_drift;
    return 0;
}

// Equal-Capability Benchmark Evaluator (Step 4):
// Evaluates 7 policies in ONE call:
//   0: Bellman_Optimal (lambda=0)
//   1: EqualCap_HurryUp
//   2: EqualCap_NormalTempo
//   3: EqualCap_Bleed
//   4: EqualCap_ScoreFirst (lambda=+0.50)
//   5: StaticScript_NoTO_NoSpike (Naive fixed-play static script: cfg->static_*, default Hurry 90% pass, no kneel/punt)
//   6: NormalTempo_NoTO_NoSpike_NoSlide (Optimal play-calling, 4th-down, FG, punt, kneel at Normal tempo, o_to=0, no spike/slide)
// out_v5 shape: [7 * n_queries * 5]
int32_t eval_equal_cap_policies_c(
    const SolverInputs* inp,
    const FrontierConfig* cfg,
    const FrozenSdTerminals* ft,
    const BdbParams* bdb,
    const FrontierQuery* queries,
    int32_t n_queries,
    double* out_v5,
    int32_t* out_best_act,
    double* cons_err_out,
    double* max_exploit_out
) {
    if (!inp || !cfg || !ft || !queries || n_queries <= 0 || !out_v5) return -1;
    const int32_t n_pol = 7;
    const int32_t n_thr = std::min((cfg->n_threads > 0) ? cfg->n_threads : 1, n_pol);
#ifdef _OPENMP
    omp_set_num_threads(n_thr);
#endif
    SolverConfig scfg{};
    scfg.solver_mode = (cfg->regime == 1) ? 1 : 0;
    scfg.dt_mode = cfg->dt_mode;
    scfg.t_max_sec = cfg->t_max_sec;
    scfg.enable_slide = cfg->enable_slide;
    scfg.enable_concede_td = cfg->enable_concede_td;
    scfg.enable_10s_runoff = cfg->enable_10s_runoff;
    scfg.pregame_wp = 0.5;
    scfg.lambda_kl = cfg->lambda_kl;
    scfg.p_td_concede = cfg->p_td_concede;
    FactoredModel fm;
    fm.build(inp, &scfg, false);
    if (cons_err_out) *cons_err_out = fm.max_cons_err;

    FrontierMeta meta;
    meta.init(inp, fm, ft, cfg->dt_mode, cfg->t_max_sec);

    const int32_t max_ot = std::clamp(cfg->max_o_to, 0, 3);
    const int32_t max_dt = std::clamp(cfg->max_d_to, 0, 3);
    double global_exp = 0.0;

    LockedDefense0 locked_d0;
    const LockedDefense0* lock_ptr = nullptr;
    if (cfg->regime == 1 && cfg->defense_mode == 0) {
        locked_d0.allocate(meta.n_t, max_ot, max_dt);
        ThreadScratch ts0;
        std::vector<Vec5> dummy_q(n_queries);
        solve_single_drive_lambda(
            inp, fm, meta, ft, cfg, bdb, 0.0, 0,
            nullptr, &locked_d0,
            queries, n_queries, dummy_q.data(),
            nullptr, nullptr, nullptr, &global_exp, ts0
        );
        lock_ptr = &locked_d0;
    }

    std::vector<ThreadScratch> scratches(n_thr);
    static constexpr double POL_LAM[7] = {0.0, 0.0, 0.0, 0.0, 0.50, 0.0, 0.0};
    #pragma omp parallel for schedule(static, 1) num_threads(n_thr) reduction(max:global_exp)
    for (int32_t pi = 0; pi < n_pol; ++pi) {
        int32_t tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        Vec5* dst = reinterpret_cast<Vec5*>(out_v5 + size_t(pi) * n_queries * 5);
        int32_t* dst_a = out_best_act ? (out_best_act + size_t(pi) * n_queries) : nullptr;
        double lexp = 0.0;
        solve_single_drive_lambda(
            inp, fm, meta, ft, cfg, bdb, POL_LAM[pi], pi,
            lock_ptr, nullptr,
            queries, n_queries, dst,
            dst_a, nullptr, nullptr, &lexp, scratches[tid]
        );
        if (lexp > global_exp) global_exp = lexp;
    }
    if (max_exploit_out) *max_exploit_out = global_exp;
    double max_drift = 0.0;
    for (int32_t pi = 0; pi < n_pol; ++pi)
        for (int32_t qi = 0; qi < n_queries; ++qi)
            v5_clamp_and_track(out_v5 + (size_t(pi) * n_queries + qi) * 5, max_drift);
    g_last_frontier_max_raw_drift = max_drift;
    return 0;
}

// Generic finite-MDP 5-channel Lagrangian backward DP oracle kernel for LP verification!
// State space: t in [0..n_t-1] (0 is terminal), s in [0..n_st-1], a in [0..n_act-1].
// Transitions for (t>=1, s, a):
//   trans_p[( (t-1)*n_st*n_act + s*n_act + a ) * n_next + k]  (actually flat CSR for clean generality!)
//   Each transition entry k carries (kind, dst_s, dt_rem, prob, w_term):
//     kind == 0: continue to (dt_rem, dst_s)  (dt_rem strictly < t)
//     kind == 1: TD terminal at t_rem=dt_rem with W_post=w_term (always viable!)
//     kind == 2: FG terminal at t_rem=dt_rem with W_post=w_term (viable iff fg_is_viable!=0)
//     kind == 3: Non-score terminal with W_post=w_term
// Objective: maximize UNCLIPPED J_lambda = W_total + lambda * (P_TD + fg_is_viable * P_FG).
int32_t solve_toy_frontier_mdp_c(
    int32_t n_t,
    int32_t n_st,
    int32_t n_act,
    int32_t fg_is_viable,
    double v_end,
    const int32_t* sa_offset,  // [(n_t-1)*n_st*n_act + 1]
    const int32_t* e_kind,
    const int32_t* e_dst_s,
    const int32_t* e_t_rem,
    const double* e_prob,
    const double* e_w_term,
    const double* lambda_grid,
    int32_t n_lambdas,
    int32_t start_t,
    int32_t start_s,
    double* out_v5             // [n_lambdas * 5]
) {
    if (n_t < 2 || n_st < 1 || n_act < 1 || n_lambdas < 1) return -1;
    const bool fg_viab = (fg_is_viable != 0);
    std::vector<Vec5> V(size_t(n_t) * n_st);
    for (int32_t li = 0; li < n_lambdas; ++li) {
        const double lam = lambda_grid[li];
        for (int32_t s = 0; s < n_st; ++s) V[s] = Vec5::w_only(v_end);
        for (int32_t t = 1; t < n_t; ++t) {
            for (int32_t s = 0; s < n_st; ++s) {
                Vec5 best_v = Vec5::zero();
                double best_j = -1e30;
                for (int32_t a = 0; a < n_act; ++a) {
                    const int32_t idx = ((t - 1) * n_st + s) * n_act + a;
                    const int32_t i0 = sa_offset[idx], i1 = sa_offset[idx + 1];
                    if (i0 == i1) continue;
                    Vec5 q = Vec5::zero();
                    for (int32_t i = i0; i < i1; ++i) {
                        const double p = e_prob[i];
                        const int32_t k = e_kind[i];
                        if (k == 0) {
                            v5_axpy(q, V[size_t(e_t_rem[i]) * n_st + e_dst_s[i]], p);
                        } else if (k == 1) {
                            Vec5 vt = {{1.0, 0.0, e_w_term[i], double(e_t_rem[i]), e_w_term[i]}};
                            v5_axpy(q, vt, p);
                        } else if (k == 2) {
                            Vec5 vf = fg_viab
                                ? Vec5{{0.0, 1.0, e_w_term[i], double(e_t_rem[i]), e_w_term[i]}}
                                : Vec5{{0.0, 1.0, 0.0, 0.0, e_w_term[i]}};
                            v5_axpy(q, vf, p);
                        } else {
                            v5_add_w(q, e_w_term[i], p);
                        }
                    }
                    const double jq = v5_j(q, lam, fg_viab);
                    if (jq > best_j) { best_j = jq; best_v = q; }
                }
                V[size_t(t) * n_st + s] = best_v;
            }
        }
        const Vec5& res = V[size_t(start_t) * n_st + start_s];
        for (int ch = 0; ch < 5; ++ch) out_v5[size_t(li) * 5 + ch] = res.d[ch];
    }
    return 0;
}

} // extern "C"
