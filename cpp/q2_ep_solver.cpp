// Standalone Q2 End-of-Half Additive-EP Exact Bellman Solver (pure C-ABI).
// Zero modifications to cpp/clock_solver.cpp.
// Solves V_Q2_stop(t, o_to, d_to, st), V_Q2_run(t, o_to, d_to, st), and E_ko(t, o_to, d_to)
// maximizing expected net points scored before halftime on exact 1s grid t = 0..t_max.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int32_t N_TO = 16;
constexpr int32_t DEAD_CLK_LEN = 46;
constexpr int32_t ACT_FG = 2;
constexpr int32_t ACT_KNEEL = 4;
constexpr double NEG_INF = -1.0e9;
constexpr double V_CLAMP_ABS = 12.0;  // Safe outer numerical clamp; true Q2 EP lies strictly in [-10, +10]

inline int32_t get_cb(int32_t t_sec) {
    if (t_sec <= 60) return 0;
    if (t_sec <= 120) return 1;
    if (t_sec <= 300) return 2;
    if (t_sec <= 720) return 3;
    return 4;
}

struct CsrRef {
    int32_t act;
    int32_t cg;
    int32_t kind;  // 0=stay_stop, 1=stay_run, 2=opp_stop
    const int32_t* row_ptr;
    const int32_t* col;
    const double* val;
};

struct VecRef {
    int32_t act;
    int32_t cg;
    int32_t kind;  // 0=p_td, 1=p_saf, 2=p_opp_td, 3=p_fg
    const double* vec;
};

inline void eval_dead_clk_option(
    int32_t t_sec,
    int32_t ot,
    int32_t dt,
    int32_t u,
    int32_t st,
    int32_t n_st,
    int32_t t_max,
    int32_t tm_m,
    int32_t cb,
    bool use_runoff,
    const double* dead_clk_pmf,
    const double* p_pre_off_ro,
    const int32_t* st_fs_offset,
    const int32_t* st_fs_col,
    const double* st_fs_val,
    const double* v_stop_all,
    double& out_val
) {
    const int64_t stride_t = int64_t(N_TO) * n_st;
    const double* dpmf = dead_clk_pmf + (tm_m * 5 + cb) * DEAD_CLK_LEN;
    double dsum = 0.0;
    for (int32_t k = 0; k < DEAD_CLK_LEN; ++k) dsum += std::max(0.0, dpmf[k]);
    const double inv = (dsum > 0.0) ? (1.0 / dsum) : 1.0;
    const double p_ro = use_runoff ? p_pre_off_ro[st] : 0.0;
    double acc = 0.0;
    for (int32_t k = 0; k < DEAD_CLK_LEN; ++k) {
        const double wk = std::max(0.0, dpmf[k]) * inv;
        if (wk <= 1e-12) continue;
        const int32_t ta = (t_sec > 120 && t_sec - k <= 120) ? 120 : std::max(0, t_sec - k);
        const double vc = (ta == 0) ? 0.0 : v_stop_all[int64_t(ta) * stride_t + int64_t(u) * n_st + st];
        if (!use_runoff || ta > 60 || ta == 0 || p_ro <= 0.0) {
            acc += wk * vc;
        } else {
            const int32_t t_ro = std::max(0, ta - 10);
            const int32_t b0 = st_fs_offset[st];
            const int32_t b1 = st_fs_offset[st + 1];
            double vat = 0.0, var = 0.0, vsp = 0.0;
            const int32_t u_sp = (ot > 0) ? ((ot - 1) * 4 + dt) : u;
            for (int32_t p = b0; p < b1; ++p) {
                const int32_t fst = st_fs_col[p];
                const double fw = st_fs_val[p];
                vat += fw * v_stop_all[int64_t(ta) * stride_t + int64_t(u) * n_st + fst];
                if (t_ro > 0) {
                    var += fw * v_stop_all[int64_t(t_ro) * stride_t + int64_t(u) * n_st + fst];
                }
                if (ot > 0) {
                    vsp += fw * v_stop_all[int64_t(ta) * stride_t + int64_t(u_sp) * n_st + fst];
                }
            }
            const double off_choice = (ot > 0) ? std::max(var, vsp) : var;
            const double vp = std::min(vat, off_choice);
            acc += wk * (vc + p_ro * (vp - vat));
        }
    }
    if (tm_m == 2) {
        const int32_t t_bl = (t_sec > 120 && t_sec - 38 <= 120) ? 120 : std::max(0, t_sec - 38);
        const double v_bl = (t_bl == 0) ? 0.0 : v_stop_all[int64_t(t_bl) * stride_t + int64_t(u) * n_st + st];
        if (v_bl > acc) acc = v_bl;
    }
    (void)t_max;
    out_val = acc;
}

}  // namespace

extern "C" int32_t q2_solve_ep_c(
    int32_t n_st,
    int32_t n_ydl,
    int32_t t_max,
    int32_t n_cg,
    int32_t n_act,
    int32_t n_threads,
    const int32_t* state_ydl,
    const int32_t* state_down,
    const int32_t* st_1st10,
    const int32_t* st_after_spike,
    const int32_t* st_fs_offset,
    const int32_t* st_fs_col,
    const double* st_fs_val,
    const double* p_pre_off_ro,
    double exp_pat,
    int32_t saf_clk_sec,
    int32_t saf_n_m,
    const int32_t* saf_iy,
    const double* saf_w,
    int32_t n_ko_entries,
    const int32_t* ko_k,
    const int32_t* ko_iy,
    const double* ko_w,
    double ko_p_ret_td,
    int32_t ko_ret_td_sec,
    double ko_p_fum_lost,
    int32_t ko_fum_sec,
    int32_t ko_fum_n_m,
    const int32_t* ko_fum_iy,
    const double* ko_fum_w,
    const int32_t* cg_2pt_off,
    const int32_t* cg_2pt_k,
    const double* cg_2pt_w,
    const int32_t* cg_ex_off,
    const int32_t* cg_ex_k,
    const double* cg_ex_w,
    const double* dead_clk_pmf,
    const double* spike_clk_pmf,
    int32_t off_to_delay,
    int32_t def_to_delay,
    int32_t enable_10s_runoff,
    int32_t n_csr_blocks,
    const int32_t* blk_act,
    const int32_t* blk_cg,
    const int32_t* blk_kind,
    const int32_t* blk_col_off,
    const int32_t* row_ptr_all,
    const int32_t* col_all,
    const double* val_all,
    int32_t n_vec_blocks,
    const int32_t* vblk_act,
    const int32_t* vblk_cg,
    const int32_t* vblk_kind,
    const double* vec_all,
    double* out_v_stop,
    double* out_v_run,
    double* out_e_ko,
    double* out_max_cons_err,
    int32_t n_queries,
    const int32_t* q_t,
    const int32_t* q_oto,
    const int32_t* q_dto,
    const int32_t* q_st,
    double* out_q_v_stop,
    double* out_q_v_run,
    double* out_q_act,
    double* out_q_v_hurry,
    double* out_q_v_normal,
    double* out_q_v_bleed,
    double* out_q_v_off_to,
    double* out_q_v_spike,
    double* out_q_v_def_to
) {
    if (n_st <= 0 || n_ydl <= 0 || t_max <= 0 || n_cg <= 0 || n_act <= 0) return -1;

#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#endif

    // Organize CSR and vector blocks by action, separating ag0 (k==0 pre-snap penalty)
    std::vector<std::vector<CsrRef>> csr_pos(n_act);
    std::vector<std::vector<CsrRef>> csr_ag0(n_act);
    for (int32_t b = 0; b < n_csr_blocks; ++b) {
        CsrRef ref;
        ref.act = blk_act[b];
        ref.cg = blk_cg[b];
        ref.kind = blk_kind[b];
        ref.row_ptr = row_ptr_all + int64_t(b) * (n_st + 1);
        ref.col = col_all + blk_col_off[b];
        ref.val = val_all + blk_col_off[b];
        if (ref.cg == 0 && ref.kind == 0) {
            csr_ag0[ref.act].push_back(ref);
        } else {
            csr_pos[ref.act].push_back(ref);
        }
    }

    std::vector<std::vector<VecRef>> vec_by_act(n_act);
    for (int32_t b = 0; b < n_vec_blocks; ++b) {
        VecRef ref;
        ref.act = vblk_act[b];
        ref.cg = vblk_cg[b];
        ref.kind = vblk_kind[b];
        ref.vec = vec_all + int64_t(b) * n_st;
        vec_by_act[ref.act].push_back(ref);
    }

    // Check probability conservation across all (action, state)
    double max_cons_err = 0.0;
    for (int32_t a = 0; a < n_act; ++a) {
        std::vector<double> rsum(n_st, 0.0);
        for (const auto& cr : csr_pos[a]) {
            for (int32_t s = 0; s < n_st; ++s) {
                double acc = 0.0;
                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p];
                rsum[s] += acc;
            }
        }
        for (const auto& cr : csr_ag0[a]) {
            for (int32_t s = 0; s < n_st; ++s) {
                double acc = 0.0;
                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p];
                rsum[s] += acc;
            }
        }
        for (const auto& vr : vec_by_act[a]) {
            for (int32_t s = 0; s < n_st; ++s) rsum[s] += vr.vec[s];
        }
        for (int32_t s = 0; s < n_st; ++s) {
            if (a == ACT_KNEEL && state_ydl[s] > 95) continue;
            if (a == ACT_FG && state_ydl[s] > 60) continue;
            max_cons_err = std::max(max_cons_err, std::abs(rsum[s] - 1.0));
        }
    }
    if (out_max_cons_err != nullptr) *out_max_cons_err = max_cons_err;

    // Precompute normalized spike PMF nonzero entries
    int32_t sp_k[DEAD_CLK_LEN];
    double sp_w[DEAD_CLK_LEN];
    int32_t sp_nz = 0;
    {
        double ssum = 0.0;
        for (int32_t k = 0; k < DEAD_CLK_LEN; ++k) ssum += std::max(0.0, spike_clk_pmf[k]);
        const double inv = (ssum > 0.0) ? (1.0 / ssum) : 1.0;
        for (int32_t k = 0; k < DEAD_CLK_LEN; ++k) {
            const double w = std::max(0.0, spike_clk_pmf[k]) * inv;
            if (w > 1e-12) {
                sp_k[sp_nz] = k;
                sp_w[sp_nz] = w;
                sp_nz++;
            }
        }
    }

    // Allocate internal buffers if caller passed NULL
    const int64_t n_t = int64_t(t_max + 1);
    const int64_t stride_t = int64_t(N_TO) * n_st;
    std::vector<double> vs_own, vr_own, ko_own;
    double* v_stop_all = out_v_stop;
    double* v_run_all = out_v_run;
    double* e_ko_all = out_e_ko;
    if (v_stop_all == nullptr) {
        vs_own.assign(n_t * stride_t, 0.0);
        v_stop_all = vs_own.data();
    } else {
        std::memset(v_stop_all, 0, size_t(n_t * stride_t) * sizeof(double));
    }
    if (v_run_all == nullptr) {
        vr_own.assign(n_t * stride_t, 0.0);
        v_run_all = vr_own.data();
    } else {
        std::memset(v_run_all, 0, size_t(n_t * stride_t) * sizeof(double));
    }
    if (e_ko_all == nullptr) {
        ko_own.assign(n_t * N_TO, 0.0);
        e_ko_all = ko_own.data();
    } else {
        std::memset(e_ko_all, 0, size_t(n_t * N_TO) * sizeof(double));
    }

    const int32_t opp_u_tbl[N_TO] = {
        0, 4, 8, 12,
        1, 5, 9, 13,
        2, 6, 10, 14,
        3, 7, 11, 15
    };
    const double td_pts = 6.0 + exp_pat;
    const int32_t off_d = std::max(0, off_to_delay);
    const int32_t def_d = std::max(0, def_to_delay);

    // Scratch per-thread base_q[n_act * n_st] and v_cur[n_st], v_nxt[n_st]
    std::vector<double> base_q_buf(size_t(N_TO) * size_t(n_act) * size_t(n_st), 0.0);
    std::vector<double> v_tmp_buf(size_t(N_TO) * size_t(n_st), 0.0);
    std::vector<double> v_prev_buf(size_t(N_TO) * size_t(n_st), 0.0);

    // Backward induction in remaining time t = 1..t_max
    for (int32_t t = 1; t <= t_max; ++t) {
        const int32_t* cg_off = (t <= 20) ? cg_ex_off : cg_2pt_off;
        const int32_t* cg_k = (t <= 20) ? cg_ex_k : cg_2pt_k;
        const double* cg_w = (t <= 20) ? cg_ex_w : cg_2pt_w;

        // 1. V_stop[t, u, s]: compute k>0 part once per (u, a, s), then fixed-point on ag0 (k=0)
        #pragma omp parallel for schedule(static)
        for (int32_t u = 0; u < N_TO; ++u) {
            const int32_t ou = opp_u_tbl[u];
            double* bq_u = base_q_buf.data() + size_t(u) * size_t(n_act) * size_t(n_st);
            std::memset(bq_u, 0, size_t(n_act) * size_t(n_st) * sizeof(double));

            for (int32_t a = 0; a < n_act; ++a) {
                double* bqa = bq_u + size_t(a) * size_t(n_st);
                if (a == ACT_KNEEL) {
                    for (int32_t s = 0; s < n_st; ++s) {
                        if (state_ydl[s] > 95) bqa[s] = NEG_INF;
                    }
                } else if (a == ACT_FG) {
                    for (int32_t s = 0; s < n_st; ++s) {
                        if (state_ydl[s] > 60) bqa[s] = NEG_INF;
                    }
                }
                // CSR k > 0 blocks
                for (const auto& cr : csr_pos[a]) {
                    const int32_t c0 = cg_off[cr.cg];
                    const int32_t c1 = cg_off[cr.cg + 1];
                    for (int32_t j = c0; j < c1; ++j) {
                        const int32_t kj = (cr.cg == 0) ? cg_k[j] : std::max(1, cg_k[j]);
                        const double wj = cg_w[j];
                        if (wj <= 0.0) continue;
                        const bool hit_2mw = (cr.kind == 1 && t > 120 && t - kj <= 120);
                        const int32_t ta = hit_2mw ? 120 : std::max(0, t - kj);
                        if (ta == 0) continue;
                        if (cr.kind == 0) {
                            const double* src = v_stop_all + int64_t(ta) * stride_t + int64_t(u) * n_st;
                            for (int32_t s = 0; s < n_st; ++s) {
                                double acc = 0.0;
                                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[cr.col[p]];
                                bqa[s] += wj * acc;
                            }
                        } else if (cr.kind == 1) {
                            const double* src = (hit_2mw ? v_stop_all : v_run_all) + int64_t(ta) * stride_t + int64_t(u) * n_st;
                            for (int32_t s = 0; s < n_st; ++s) {
                                double acc = 0.0;
                                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[cr.col[p]];
                                bqa[s] += wj * acc;
                            }
                        } else {  // opp_stop: col is iy_o in 0..n_ydl-1
                            const double* src = v_stop_all + int64_t(ta) * stride_t + int64_t(ou) * n_st;
                            for (int32_t s = 0; s < n_st; ++s) {
                                double acc = 0.0;
                                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[st_1st10[cr.col[p]]];
                                bqa[s] -= wj * acc;
                            }
                        }
                    }
                }
                // Terminal payoff vectors (TD, safety, opp_td, fg_make)
                for (const auto& vr : vec_by_act[a]) {
                    const int32_t c0 = cg_off[vr.cg];
                    const int32_t c1 = cg_off[vr.cg + 1];
                    double ev = 0.0;
                    for (int32_t j = c0; j < c1; ++j) {
                        const int32_t kj = (vr.cg == 0) ? cg_k[j] : std::max(1, cg_k[j]);
                        const double wj = cg_w[j];
                        if (wj <= 0.0) continue;
                        const int32_t ta = std::max(0, t - kj);
                        if (vr.kind == 0) {  // TD
                            ev += wj * (td_pts + e_ko_all[int64_t(ta) * N_TO + u]);
                        } else if (vr.kind == 3) {  // FG make
                            ev += wj * (3.0 + e_ko_all[int64_t(ta) * N_TO + u]);
                        } else if (vr.kind == 2) {  // Opp TD
                            const int32_t ta_safe = (ta >= t) ? std::max(0, t - 1) : ta;
                            ev += wj * (-td_pts - e_ko_all[int64_t(ta_safe) * N_TO + ou]);
                        } else {  // Safety: -2 - V_stop(max(0, ta - saf_clk), opp_u, 60)
                            const int32_t t_fk = std::max(0, ta - saf_clk_sec);
                            double vsf = 0.0;
                            if (t_fk > 0) {
                                const double* src = v_stop_all + int64_t(t_fk) * stride_t + int64_t(ou) * n_st;
                                for (int32_t m = 0; m < saf_n_m; ++m) vsf += saf_w[m] * src[st_1st10[saf_iy[m]]];
                            }
                            ev += wj * (-2.0 - vsf);
                        }
                    }
                    for (int32_t s = 0; s < n_st; ++s) {
                        if (vr.vec[s] > 0.0) bqa[s] += vr.vec[s] * ev;
                    }
                }
            }

            // Fixed-point iteration for ag0 (k=0 pre-snap penalties); contraction < 0.08
            double* v_prev = v_prev_buf.data() + size_t(u) * size_t(n_st);
            double* v_cur = v_tmp_buf.data() + size_t(u) * size_t(n_st);
            const double* v_t_minus_1 = v_stop_all + int64_t(t - 1) * stride_t + int64_t(u) * n_st;
            std::memcpy(v_prev, v_t_minus_1, size_t(n_st) * sizeof(double));

            for (int32_t it = 0; it < 30; ++it) {
                for (int32_t s = 0; s < n_st; ++s) v_cur[s] = NEG_INF;
                for (int32_t a = 0; a < n_act; ++a) {
                    const double* bqa = bq_u + size_t(a) * size_t(n_st);
                    if (csr_ag0[a].empty()) {
                        for (int32_t s = 0; s < n_st; ++s) {
                            if (bqa[s] > v_cur[s]) v_cur[s] = bqa[s];
                        }
                    } else {
                        for (int32_t s = 0; s < n_st; ++s) {
                            double q = bqa[s];
                            if (q <= NEG_INF * 0.5) continue;
                            for (const auto& cr : csr_ag0[a]) {
                                for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) q += cr.val[p] * v_prev[cr.col[p]];
                            }
                            if (q > v_cur[s]) v_cur[s] = q;
                        }
                    }
                }
                double max_diff = 0.0;
                for (int32_t s = 0; s < n_st; ++s) {
                    const double vc = std::clamp(v_cur[s], -V_CLAMP_ABS, V_CLAMP_ABS);
                    max_diff = std::max(max_diff, std::abs(vc - v_prev[s]));
                    v_prev[s] = vc;
                }
                if (max_diff < 1e-13) break;
            }
            double* vs_dst = v_stop_all + int64_t(t) * stride_t + int64_t(u) * n_st;
            std::memcpy(vs_dst, v_prev, size_t(n_st) * sizeof(double));
        }

        // 2. V_run[t, u, s] (strictly reads v_stop_all[<= t - 1] since dead_clk k>=4, spike k>=1, to_delay>=2)
        const int32_t cb = get_cb(t);
        const bool use_runoff = (enable_10s_runoff != 0 && t <= 60);
        #pragma omp parallel for schedule(static)
        for (int32_t u = 0; u < N_TO; ++u) {
            const int32_t ot = u >> 2;
            const int32_t dt = u & 3;
            double* vr_dst = v_run_all + int64_t(t) * stride_t + int64_t(u) * n_st;
            const bool oto_2mw = (t > 120 && t - off_d <= 120);
            const int32_t t_oto = oto_2mw ? 120 : std::max(0, t - off_d);
            const int32_t u_oto = (oto_2mw ? ot : std::max(0, ot - 1)) * 4 + dt;
            const bool dto_2mw = (t > 120 && t - def_d <= 120);
            const int32_t t_dto = dto_2mw ? 120 : std::max(0, t - def_d);
            const int32_t u_dto = ot * 4 + (dto_2mw ? dt : std::max(0, dt - 1));

            for (int32_t s = 0; s < n_st; ++s) {
                double v_norm = 0.0, v_hurry = 0.0, v_bleed = 0.0;
                eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 0, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, v_norm);
                eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 1, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, v_hurry);
                eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 2, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, v_bleed);
                double bh = std::max({v_norm, v_hurry, v_bleed});
                double v_oto = -V_CLAMP_ABS;
                if (ot > 0) {
                    v_oto = (t_oto == 0) ? 0.0 : v_stop_all[int64_t(t_oto) * stride_t + int64_t(u_oto) * n_st + s];
                    if (v_oto > bh) bh = v_oto;
                }
                if (state_down[s] <= 3) {
                    double v_sp = 0.0;
                    const int32_t st_sp = st_after_spike[s];
                    for (int32_t j = 0; j < sp_nz; ++j) {
                        const int32_t kj = sp_k[j];
                        const bool h2 = (t > 120 && t - kj <= 120);
                        const int32_t ta = h2 ? 120 : std::max(0, t - kj);
                        if (ta > 0) {
                            const int32_t st_e = h2 ? s : st_sp;
                            v_sp += sp_w[j] * v_stop_all[int64_t(ta) * stride_t + int64_t(u) * n_st + st_e];
                        }
                    }
                    if (v_sp > bh) bh = v_sp;
                }
                double v_r = bh;
                if (dt > 0) {
                    const double v_dto = (t_dto == 0) ? 0.0 : v_stop_all[int64_t(t_dto) * stride_t + int64_t(u_dto) * n_st + s];
                    // Offense takes timeout before defense (off_to_delay = 2 < def_to_delay = 3)
                    const double dopt = (ot > 0 && v_oto > v_dto) ? v_oto : v_dto;
                    if (dopt < v_r) v_r = dopt;
                }
                vr_dst[s] = std::clamp(v_r, -V_CLAMP_ABS, V_CLAMP_ABS);
            }
        }

        // 3. E_ko[t, u] (expected net points from kicking team's perspective).
        // Must run AFTER V_stop[t, u, s] and V_run[t, u, s] because ko_k == 0 (touchbacks / OOB) reads v_stop_all[t].
        // Zero circularity: scrimmage terminal payoffs have kj >= 1 and ko_ret_td_sec >= 1.
        double* eko_t = e_ko_all + int64_t(t) * N_TO;
        for (int32_t u = 0; u < N_TO; ++u) {
            const int32_t ou = opp_u_tbl[u];
            double val = 0.0;
            for (int32_t e = 0; e < n_ko_entries; ++e) {
                const int32_t ta = std::max(0, t - ko_k[e]);
                if (ta > 0) {
                    const int32_t st_o = st_1st10[ko_iy[e]];
                    val -= ko_w[e] * v_stop_all[int64_t(ta) * stride_t + int64_t(ou) * n_st + st_o];
                }
            }
            if (ko_p_ret_td > 0.0) {
                const int32_t ta = std::max(0, t - std::max(1, ko_ret_td_sec));
                val += ko_p_ret_td * (-td_pts - e_ko_all[int64_t(ta) * N_TO + ou]);
            }
            if (ko_p_fum_lost > 0.0) {
                const int32_t ta = std::max(0, t - ko_fum_sec);
                if (ta > 0) {
                    double vf = 0.0;
                    for (int32_t m = 0; m < ko_fum_n_m; ++m) {
                        vf += ko_fum_w[m] * v_stop_all[int64_t(ta) * stride_t + int64_t(u) * n_st + st_1st10[ko_fum_iy[m]]];
                    }
                    val += ko_p_fum_lost * vf;
                }
            }
            eko_t[u] = std::clamp(val, -V_CLAMP_ABS, V_CLAMP_ABS);
        }
    }

    // 4. Optional batched query extraction (Q_act + V_run option decomposition)
    if (n_queries > 0) {
        #pragma omp parallel for schedule(static)
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            const int32_t t = std::clamp(q_t[qi], 0, t_max);
            const int32_t ot = std::clamp(q_oto[qi], 0, 3);
            const int32_t dt = std::clamp(q_dto[qi], 0, 3);
            const int32_t s = std::clamp(q_st[qi], 0, n_st - 1);
            const int32_t u = ot * 4 + dt;
            const int32_t ou = opp_u_tbl[u];
            const double vs = v_stop_all[int64_t(t) * stride_t + int64_t(u) * n_st + s];
            const double vr = v_run_all[int64_t(t) * stride_t + int64_t(u) * n_st + s];
            if (out_q_v_stop != nullptr) out_q_v_stop[qi] = vs;
            if (out_q_v_run != nullptr) out_q_v_run[qi] = vr;

            if (out_q_act != nullptr) {
                double* qo = out_q_act + int64_t(qi) * n_act;
                if (t == 0) {
                    for (int32_t a = 0; a < n_act; ++a) qo[a] = ((a == ACT_KNEEL && state_ydl[s] > 95) || (a == ACT_FG && state_ydl[s] > 60)) ? NEG_INF : 0.0;
                } else {
                    const int32_t* cg_off = (t <= 20) ? cg_ex_off : cg_2pt_off;
                    const int32_t* cg_k = (t <= 20) ? cg_ex_k : cg_2pt_k;
                    const double* cg_w = (t <= 20) ? cg_ex_w : cg_2pt_w;
                    const double* vs_t = v_stop_all + int64_t(t) * stride_t + int64_t(u) * n_st;
                    for (int32_t a = 0; a < n_act; ++a) {
                        if ((a == ACT_KNEEL && state_ydl[s] > 95) || (a == ACT_FG && state_ydl[s] > 60)) {
                            qo[a] = NEG_INF;
                            continue;
                        }
                        double q = 0.0;
                        for (const auto& cr : csr_pos[a]) {
                            const int32_t c0 = cg_off[cr.cg];
                            const int32_t c1 = cg_off[cr.cg + 1];
                            for (int32_t j = c0; j < c1; ++j) {
                                const int32_t kj = (cr.cg == 0) ? cg_k[j] : std::max(1, cg_k[j]);
                                const double wj = cg_w[j];
                                if (wj <= 0.0) continue;
                                const bool hit_2mw = (cr.kind == 1 && t > 120 && t - kj <= 120);
                                const int32_t ta = hit_2mw ? 120 : std::max(0, t - kj);
                                if (ta == 0) continue;
                                double acc = 0.0;
                                if (cr.kind == 0) {
                                    const double* src = v_stop_all + int64_t(ta) * stride_t + int64_t(u) * n_st;
                                    for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[cr.col[p]];
                                    q += wj * acc;
                                } else if (cr.kind == 1) {
                                    const double* src = (hit_2mw ? v_stop_all : v_run_all) + int64_t(ta) * stride_t + int64_t(u) * n_st;
                                    for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[cr.col[p]];
                                    q += wj * acc;
                                } else {
                                    const double* src = v_stop_all + int64_t(ta) * stride_t + int64_t(ou) * n_st;
                                    for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * src[st_1st10[cr.col[p]]];
                                    q -= wj * acc;
                                }
                            }
                        }
                        for (const auto& cr : csr_ag0[a]) {
                            double acc = 0.0;
                            for (int32_t p = cr.row_ptr[s]; p < cr.row_ptr[s + 1]; ++p) acc += cr.val[p] * vs_t[cr.col[p]];
                            q += acc;
                        }
                        for (const auto& vr_b : vec_by_act[a]) {
                            const double pv = vr_b.vec[s];
                            if (pv <= 0.0) continue;
                            const int32_t c0 = cg_off[vr_b.cg];
                            const int32_t c1 = cg_off[vr_b.cg + 1];
                            double ev = 0.0;
                            for (int32_t j = c0; j < c1; ++j) {
                                const int32_t kj = (vr_b.cg == 0) ? cg_k[j] : std::max(1, cg_k[j]);
                                const double wj = cg_w[j];
                                if (wj <= 0.0) continue;
                                const int32_t ta = std::max(0, t - kj);
                                if (vr_b.kind == 0) {
                                    ev += wj * (td_pts + e_ko_all[int64_t(ta) * N_TO + u]);
                                } else if (vr_b.kind == 3) {
                                    ev += wj * (3.0 + e_ko_all[int64_t(ta) * N_TO + u]);
                                } else if (vr_b.kind == 2) {
                                    const int32_t ta_safe = (ta >= t) ? std::max(0, t - 1) : ta;
                                    ev += wj * (-td_pts - e_ko_all[int64_t(ta_safe) * N_TO + ou]);
                                } else {
                                    const int32_t t_fk = std::max(0, ta - saf_clk_sec);
                                    double vsf = 0.0;
                                    if (t_fk > 0) {
                                        const double* src = v_stop_all + int64_t(t_fk) * stride_t + int64_t(ou) * n_st;
                                        for (int32_t m = 0; m < saf_n_m; ++m) vsf += saf_w[m] * src[st_1st10[saf_iy[m]]];
                                    }
                                    ev += wj * (-2.0 - vsf);
                                }
                            }
                            q += pv * ev;
                        }
                        qo[a] = q;
                    }
                }
            }

            if (out_q_v_hurry != nullptr || out_q_v_normal != nullptr || out_q_v_bleed != nullptr ||
                out_q_v_off_to != nullptr || out_q_v_spike != nullptr || out_q_v_def_to != nullptr) {
                if (t == 0) {
                    if (out_q_v_hurry) out_q_v_hurry[qi] = 0.0;
                    if (out_q_v_normal) out_q_v_normal[qi] = 0.0;
                    if (out_q_v_bleed) out_q_v_bleed[qi] = 0.0;
                    if (out_q_v_off_to) out_q_v_off_to[qi] = NEG_INF;
                    if (out_q_v_spike) out_q_v_spike[qi] = NEG_INF;
                    if (out_q_v_def_to) out_q_v_def_to[qi] = NEG_INF;
                } else {
                    const int32_t cb = get_cb(t);
                    const bool use_runoff = (enable_10s_runoff != 0 && t <= 60);
                    double vn = 0.0, vh = 0.0, vb = 0.0;
                    eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 0, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, vn);
                    eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 1, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, vh);
                    eval_dead_clk_option(t, ot, dt, u, s, n_st, t_max, 2, cb, use_runoff, dead_clk_pmf, p_pre_off_ro, st_fs_offset, st_fs_col, st_fs_val, v_stop_all, vb);
                    if (out_q_v_normal) out_q_v_normal[qi] = vn;
                    if (out_q_v_hurry) out_q_v_hurry[qi] = vh;
                    if (out_q_v_bleed) out_q_v_bleed[qi] = vb;
                    if (out_q_v_off_to) {
                        if (ot > 0) {
                            const bool oto_2mw = (t > 120 && t - off_d <= 120);
                            const int32_t t_oto = oto_2mw ? 120 : std::max(0, t - off_d);
                            const int32_t u_oto = (oto_2mw ? ot : (ot - 1)) * 4 + dt;
                            out_q_v_off_to[qi] = (t_oto == 0) ? 0.0 : v_stop_all[int64_t(t_oto) * stride_t + int64_t(u_oto) * n_st + s];
                        } else {
                            out_q_v_off_to[qi] = NEG_INF;
                        }
                    }
                    if (out_q_v_spike) {
                        if (state_down[s] <= 3) {
                            double v_sp = 0.0;
                            const int32_t st_sp = st_after_spike[s];
                            for (int32_t j = 0; j < sp_nz; ++j) {
                                const int32_t kj = sp_k[j];
                                const bool h2 = (t > 120 && t - kj <= 120);
                                const int32_t ta = h2 ? 120 : std::max(0, t - kj);
                                if (ta > 0) {
                                    const int32_t st_e = h2 ? s : st_sp;
                                    v_sp += sp_w[j] * v_stop_all[int64_t(ta) * stride_t + int64_t(u) * n_st + st_e];
                                }
                            }
                            out_q_v_spike[qi] = v_sp;
                        } else {
                            out_q_v_spike[qi] = NEG_INF;
                        }
                    }
                    if (out_q_v_def_to) {
                        if (dt > 0) {
                            const bool dto_2mw = (t > 120 && t - def_d <= 120);
                            const int32_t t_dto = dto_2mw ? 120 : std::max(0, t - def_d);
                            const int32_t u_dto = ot * 4 + (dto_2mw ? dt : (dt - 1));
                            out_q_v_def_to[qi] = (t_dto == 0) ? 0.0 : v_stop_all[int64_t(t_dto) * stride_t + int64_t(u_dto) * n_st + s];
                        } else {
                            out_q_v_def_to[qi] = NEG_INF;
                        }
                    }
                }
            }
        }
    }

    return 0;
}
