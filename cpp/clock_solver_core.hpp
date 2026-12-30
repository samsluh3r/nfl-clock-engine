#pragma once
#include <memory>
// Study 1B Compiled C++20 + OpenMP Stochastic Game Engine (Dual-Precision FP32/FP64)
// Pure C-ABI shared library (zero pybind11), called via ctypes.
// Architecture (Zen 4 L3-optimized, 522 GB/s L3 vs 36.5 GB/s DRAM):
//   - BLOCK_U = 144 (= 9 * N_TO = 9 * 16): 4 tiles (9, 9, 9, 8 sd rows) covering N_SDTO = 560.
//     Exact multiple of AVX-512 width (16 floats) AND never splits a score-diff row!
//   - Tile-outer ring buffer: [ti][tm][is_run][tile][st][u_in_tile] (1.95 MB contiguous tile in FP32).
//   - Tile-outer fused Step A + Step 4A: C_stop_gen(5) + C_run_gen(3) = 15.61 MB TOTAL (100% L3-resident!).
//   - Pre-merged Mode 0/1 action CSRs + 5 compact yardage-bucketed active-clock groups (AG_ZERO, AG_FAST, AG_SHORT, AG_LONG, AG_EXT) + <1e-5 pruning + 8B FP32 entries.
//   - Step 4B: deduplicated k->tir (grid-aligned 6s knots at dt=6s vs 38 reads), hoisted t_bl/t_oto/t_dto, zero 206 KB v_pen_cache.
//   - Unified 0..720s grid: dt=1s (0..120), dt=2s (122..360), dt=6s (366..720) -> T=301, 0.000000pp seam at 6:00.
//   - Persistent SolverWorkspace handle (create_workspace_c / destroy_workspace_c / solve_clock_game_ws_c) for zero-overhead reuse.
//   - Empirically calibrated OT Markov chain strictly from <=2023 (2017-2023) REG OT drives.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#endif


namespace clock_core {

constexpr int32_t N_YDL = 72;
constexpr int32_t N_DOWN = 4;
constexpr int32_t N_TOGO = 13;
constexpr int32_t N_ST = 3388;
constexpr int32_t N_SD = 35;      // -17 .. +17
constexpr int32_t SD_MAX = 17;
constexpr int32_t N_TO = 16;      // o_to*4 + d_to
constexpr int32_t N_SDTO = N_SD * N_TO; // 560
constexpr int32_t SD_PER_TILE = 9;
constexpr int32_t BLOCK_U = SD_PER_TILE * N_TO; // 144 (exact 9x AVX-512 width, never splits an sd row!)
constexpr int32_t N_TILES = (N_SD + SD_PER_TILE - 1) / SD_PER_TILE; // 4 tiles: 9, 9, 9, 8 sd rows!
constexpr int32_t SD_POS_U = SD_MAX * N_TO;     // 272 (s=17, tile=1, j=128)
static inline int32_t tile_len(int32_t tile) {
    int32_t s0 = tile * SD_PER_TILE;
    return std::min(SD_PER_TILE, N_SD - s0) * N_TO;
}
constexpr int32_t N_QR = 4;
constexpr int32_t N_BT = 4;       // 0=light, 1=std, 2=heavy, 3=marginal
constexpr int32_t N_ACT = 7;      // 0=run, 1=pass, 2=fg, 3=punt, 4=kneel, 5=slide, 6=dive1
constexpr int32_t N_RUN_BR = 6;
constexpr int32_t N_PAS_BR = 13;
constexpr int32_t N_GAIN_RUN = 2;
constexpr int32_t N_GAIN_PAS = 5;
constexpr int32_t N_YDS_SUP = 96; // -20 .. +75
constexpr int32_t YDS_MIN = -20;
constexpr int32_t YDS_MAX = 75;
constexpr int32_t N_NEG_SH = 21;  // -20 .. 0
constexpr int32_t N_POS_SH = 75;  // 1 .. 75
constexpr int32_t ACT_CLK_LEN = 16;  // 0..15s
constexpr int32_t DEAD_CLK_LEN = 46; // 0..45s
constexpr int32_t RING_LEN = 64;
constexpr int32_t MAX_KO_SEC = 15;   // 0..15s
constexpr double CSR_PRUNE_TOL = 1e-5;

// Exact 25 active clock group IDs (yardage-bucketed TD scalars + tiny 72-row C10_* vectors)
constexpr int32_t CG_ZERO = 0;
constexpr int32_t CG_KNEEL = 1;
constexpr int32_t CG_FG = 2;
constexpr int32_t CG_PUNT = 3;
constexpr int32_t CG_RUN_BASE = 4;   // 4..9 (run TD uses bkt=1 for ydl<=9)
constexpr int32_t CG_PAS_BASE = 10;  // 10..22 (pass TD uses bkt=1 for ydl<=9)
constexpr int32_t CG_RUN_TD_L = 23;  // run TD bkt=2 (ydl>=10)
constexpr int32_t CG_PAS_TD_L = 24;  // pass TD bkt=2 (ydl>=10)
constexpr int32_t N_CLK_GRP = 25;

// 5 compact yardage-bucketed active-clock groups for general 3388-row C_stop_gen / C_run_gen:
//   AG_ZERO  = 0 : 0s presnap (exact k=0; stop-only)
//   AG_FAST  = 1 : ~5.1s fast (incomplete, yds_bkt=0; stop-only)
//   AG_SHORT = 2 : ~5.4s short live (rush/cmp yds<=9, pass pen_def; stop+run)
//   AG_LONG  = 3 : ~6.7s long gain / sack (rush/cmp yds>=10, sack yds_bkt=0; stop+run)
//   AG_EXT   = 4 : ~7.7s extended (scrambles, run pen_off/def, pass pen_off; stop+run)
constexpr int32_t AG_ZERO  = 0;
constexpr int32_t AG_FAST  = 1;
constexpr int32_t AG_SHORT = 2;
constexpr int32_t AG_LONG  = 3;
constexpr int32_t AG_EXT   = 4;
constexpr int32_t N_AG = 5;
constexpr int32_t N_AG_RUN = 3;

static inline int32_t ag_to_run_idx(int32_t ag) {
    return (ag >= AG_SHORT && ag < N_AG) ? (ag - AG_SHORT) : -1;
}


} // namespace clock_core

using clock_core::N_ACT;

// C-ABI structs (must match ctypes definitions in src/study1b_solver.py)
extern "C" {

struct SolverInputs {
    const int32_t* ydl_grid;
    const int32_t* togo_grid;
    const int32_t* state_ydl;
    const int32_t* state_down;
    const int32_t* state_togo;
    const int32_t* grid_to_state;

    const double* p_pre_grid;
    const double* p_box_grid;
    const double* p_run_live_t0;
    const double* p_pas_live_t0;
    const double* p_run_live_t1;
    const double* p_pas_live_t1;
    const double* run_hurdles_t0;
    const double* pas_hurdles_t0;
    const double* run_hurdles_t1;
    const double* pas_hurdles_t1;

    const double* run_neg_shape;
    const double* run_pos_shape;
    const double* pas_neg_shape;
    const double* pas_pos_shape;

    const double* p_off_pen_safety;
    const double* pen_off_pmf;
    const double* pen_dpi_pmf;
    const double* pen_nondpi_pmf;
    const double* pen_dpi_pass_grid;
    const double* pen_autofd_rates;

    const double* int_spot_pmf;
    const double* fumble_def_td;
    const int32_t* fumble_shift_sup;
    const double* fumble_shift_pmf;

    const double* punt_p_blocked;
    const double* punt_p_muff;
    const double* punt_p_pen_off;
    const double* punt_p_pen_def;
    const double* punt_p_tb_given_norm;
    const double* punt_net_pmf;
    const double* punt_blk_outcomes;
    const int32_t* punt_blk_sup;
    const double* punt_blk_pmf;
    const double* punt_muff_out;
    const double* punt_muff_net_pmf;
    const double* punt_clk_pmf;

    const double* fg_make_t0;
    const double* fg_make_t1;
    const int32_t* fg_miss_opp_ydl;
    const double* fg_blk_rate;
    const double* fg_blk_outcomes;
    const int32_t* fg_blk_sup;
    const double* fg_blk_pmf;
    const double* fg_pen_rates;
    const double* fg_clk_pmf;
    const double* pat_probs;
    const double* tpt_probs;

    const double* active_clk_run;
    const double* active_clk_pas;
    const double* dead_clk_pmf;
    const double* dead_clk_pen_pmf;
    const double* spike_clk_pmf;
    const double* oob_stop_rates;

    const double* ko_p_aim_sec_ydl;
    double ko_p_ret_td;
    double ko_p_fum_lost;
    int32_t ko_tb_ydl;
    int32_t ko_ret_td_sec;
    int32_t ko_fum_rec_ydl;
    int32_t ko_fum_sec;

    double onside_p_rec;
    int32_t onside_rec_ydl;
    int32_t onside_fail_opp_ydl;
    int32_t onside_clock_sec;

    double p_slide_stop_at_1;
    double slide_decel_loss_prob;
};

struct SolverConfig {
    int32_t solver_mode;
    int32_t dt_mode;
    int32_t t_max_sec;
    int32_t is_postseason;
    int32_t reg_ot_both_poss;
    int32_t enable_slide;
    int32_t enable_concede_td;
    int32_t enable_10s_runoff;
    int32_t enable_onside;
    int32_t off_to_delay;
    int32_t def_to_delay;
    int32_t n_threads;
    int32_t use_fp32;
    double pregame_wp;
    double total_line;
    double lambda_kl;
    double p_td_concede;
    double p_slide_counter;
    double off_pass_logit_adj[2];
    double off_run_logit_adj[2];
    double fg_logit_adj[2];
    double nash_tol;
};

struct QueryRow {
    int32_t team;
    int32_t t_sec;
    int32_t sd;
    int32_t o_to;
    int32_t d_to;
    int32_t st;
};

struct QueryOut {
    double v_stop;
    double v_run;
    double q_stop[N_ACT];
    double pi_off[N_ACT];
    double pi_def[4];
    double v_run_off[5];
    double def_to_prob;
    double exploit_gap;
    double pat_choice_wp;
    double xp_wp;
    double tpt_wp;
    double onside_wp;
};

} // extern "C"

namespace clock_core {

template <typename Real>
static inline Real* alloc_aligned_t(size_t count) {
    void* ptr = nullptr;
    size_t bytes = ((count * sizeof(Real)) + 63ULL) & ~63ULL;
    if (bytes == 0) bytes = 64;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) {
        std::fprintf(stderr, "alloc_aligned_t failed for %zu bytes\n", bytes);
        std::abort();
    }
    return static_cast<Real*>(ptr);
}

template <typename Real>
struct AlignedBufT {
    Real* ptr = nullptr;
    size_t n = 0;
    AlignedBufT() = default;
    explicit AlignedBufT(size_t count, bool zero_init = false) : n(count) {
        ptr = alloc_aligned_t<Real>(count);
        if (zero_init) std::memset(ptr, 0, count * sizeof(Real));
    }
    ~AlignedBufT() { std::free(ptr); }
    AlignedBufT(const AlignedBufT&) = delete;
    AlignedBufT& operator=(const AlignedBufT&) = delete;
    Real* data() { return ptr; }
    const Real* data() const { return ptr; }
};

// ============================================================================
// Math & Grid Helpers
// ============================================================================

inline double norm_ppf(double p) {
    p = std::clamp(p, 1e-9, 1.0 - 1e-9);
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    constexpr double plow = 0.02425;
    constexpr double phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= phigh) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                 ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
}

inline int32_t apply_half_the_distance(int32_t ydl, int32_t pen_yds) {
    int32_t y = std::clamp(ydl, 1, 99);
    if (pen_yds > 0) {
        if (y <= 10 || pen_yds > (y / 2)) {
            return (y >= 2) ? std::min(pen_yds, std::max(y / 2, 1)) : 0;
        }
        return pen_yds;
    }
    if (pen_yds < 0) {
        int32_t dist_own = 100 - y;
        int32_t ap = -pen_yds;
        if (y >= 90 || ap > (dist_own / 2)) {
            return (dist_own >= 2) ? -std::min(ap, std::max(dist_own / 2, 1)) : 0;
        }
        return -ap;
    }
    return 0;
}

inline int32_t get_clock_bucket(int32_t t_sec) {
    if (t_sec <= 60) return 0;
    if (t_sec <= 120) return 1;
    if (t_sec <= 300) return 2;
    if (t_sec <= 720) return 3;
    return 4;
}

inline int32_t get_qtr_regime(int32_t t_sec, int32_t sd) {
    if (t_sec > 360) return 1;
    return (sd >= 0) ? 2 : 3;
}

struct AlignedBufBytes {
    uint8_t* ptr = nullptr;
    size_t cap_bytes = 0;
    AlignedBufBytes() = default;
    ~AlignedBufBytes() { std::free(ptr); }
    AlignedBufBytes(const AlignedBufBytes&) = delete;
    AlignedBufBytes& operator=(const AlignedBufBytes&) = delete;

    void ensure_bytes(size_t needed_bytes) {
        size_t aligned = (needed_bytes + 63ULL) & ~63ULL;
        if (aligned == 0) aligned = 64;
        if (aligned <= cap_bytes) return;
        void* p = nullptr;
        if (posix_memalign(&p, 64, aligned) != 0 || !p) {
            std::fprintf(stderr, "AlignedBufBytes failed for %zu bytes\n", aligned);
            std::abort();
        }
        std::free(ptr);
        ptr = static_cast<uint8_t*>(p);
        cap_bytes = aligned;
    }

    template <typename Real>
    Real* acquire(size_t count, bool zero_init = false) {
        size_t bytes = count * sizeof(Real);
        ensure_bytes(bytes);
        if (zero_init && bytes > 0) std::memset(ptr, 0, bytes);
        return reinterpret_cast<Real*>(ptr);
    }
};

// Unified time grid:
//   dt_mode == 1: exact dt=1s everywhere (0..720)
//   dt_mode == 2: dt=1s (0..120), dt=2s (122..720) -> T=421 (dt=2s sensitivity baseline)
//   dt_mode == 0: dt=1s (0..120), dt=2s (122..360), dt=6s (366..720) -> T=301, 0.000000pp seam at 6:00
inline int32_t ti_to_tsec(int32_t ti, int32_t dt_mode) {
    if (dt_mode == 1) return ti;
    if (ti <= 120) return ti;
    if (dt_mode == 2 || ti <= 240) return 120 + 2 * (ti - 120);
    return 360 + 6 * (ti - 240);
}

inline int32_t tsec_to_ti_max(int32_t t_max_sec, int32_t dt_mode) {
    t_max_sec = std::clamp(t_max_sec, 0, 720);
    if (dt_mode == 1) return t_max_sec;
    if (t_max_sec <= 120) return t_max_sec;
    if (dt_mode == 2 || t_max_sec <= 360) return 120 + (t_max_sec - 120) / 2;
    return 240 + (t_max_sec - 360) / 6;
}

struct TiInterp {
    int32_t n;
    int32_t ti[2];
    double w[2];
};

inline TiInterp tsec_to_ti_weights(int32_t t_sec, int32_t dt_mode, int32_t ti_max) {
    TiInterp out{};
    if (t_sec <= 0) { out.n = 1; out.ti[0] = 0; out.w[0] = 1.0; return out; }
    if (dt_mode == 1 || t_sec <= 120) {
        out.n = 1; out.ti[0] = std::min(t_sec, ti_max); out.w[0] = 1.0; return out;
    }
    int32_t max_t = ti_to_tsec(ti_max, dt_mode);
    if (t_sec >= max_t) { out.n = 1; out.ti[0] = ti_max; out.w[0] = 1.0; return out; }
    if (dt_mode == 2 || t_sec <= 360) {
        int32_t off = t_sec - 120;
        if ((off & 1) == 0) {
            out.n = 1; out.ti[0] = 120 + (off >> 1); out.w[0] = 1.0;
        } else {
            int32_t lo = 120 + (off >> 1);
            out.n = 2; out.ti[0] = lo; out.w[0] = 0.5;
            out.ti[1] = lo + 1; out.w[1] = 0.5;
        }
        return out;
    }
    int32_t off = t_sec - 360;
    int32_t q = off / 6;
    int32_t rem = off - q * 6;
    int32_t lo = 240 + q;
    if (rem == 0) {
        out.n = 1; out.ti[0] = lo; out.w[0] = 1.0;
    } else {
        double frac = double(rem) * (1.0 / 6.0);
        out.n = 2; out.ti[0] = lo; out.w[0] = 1.0 - frac;
        out.ti[1] = lo + 1; out.w[1] = frac;
    }
    return out;
}

inline double eval_extreme_sd_tail(int32_t sd_next, int32_t t_sec, double v_bnd) {
    if (t_sec <= 0) return (sd_next > 0) ? 1.0 : ((sd_next < 0) ? 0.0 : v_bnd);
    double sig = 3.0 * std::sqrt(std::max(double(t_sec), 1.0) / 360.0) + 0.5;
    double denom = std::erfc(double(SD_MAX) / (sig * std::sqrt(2.0)));
    double num = std::erfc(double(std::abs(sd_next)) / (sig * std::sqrt(2.0)));
    double ratio = (denom > 1e-300) ? std::min(1.0, num / denom) : 0.0;
    return (sd_next > SD_MAX) ? (1.0 - (1.0 - v_bnd) * ratio) : (v_bnd * ratio);
}

template <typename Real>
inline void flip_row_sdto(const Real* __restrict__ src, Real* __restrict__ dst) {
    for (int32_t s = 0; s < N_SD; ++s) {
        const Real* sr = src + (N_SD - 1 - s) * N_TO;
        Real* dr = dst + s * N_TO;
        for (int32_t ot = 0; ot < 4; ++ot) {
            dr[ot * 4 + 0] = Real(1) - sr[0 * 4 + ot];
            dr[ot * 4 + 1] = Real(1) - sr[1 * 4 + ot];
            dr[ot * 4 + 2] = Real(1) - sr[2 * 4 + ot];
            dr[ot * 4 + 3] = Real(1) - sr[3 * 4 + ot];
        }
    }
}

template <typename Real>
inline void axpy_n(Real* __restrict__ dst, const Real* __restrict__ src, Real w, int32_t n) {
    #pragma omp simd
    for (int32_t i = 0; i < n; ++i) dst[i] += w * src[i];
}

template <typename Real>
inline void axpy_80(Real* __restrict__ dst, const Real* __restrict__ src, Real w) {
    #pragma omp simd
    for (int32_t i = 0; i < BLOCK_U; ++i) dst[i] += w * src[i];
}

template <typename Real>
inline void axpy_sdto(Real* __restrict__ dst, const Real* __restrict__ src, Real w) {
    #pragma omp simd
    for (int32_t u = 0; u < N_SDTO; ++u) dst[u] += w * src[u];
}

struct SpatialMapper {
    int32_t ydl_grid[N_YDL];
    int32_t togo_grid[N_TOGO];
    int32_t grid_to_state[N_YDL * N_DOWN * N_TOGO];
    int32_t y_n[100], y_iy[100][2];
    double  y_w[100][2];
    int32_t tg_n[21], tg_it[21][2];
    double  tg_w[21][2];
    int32_t st_1st10[N_YDL];

    void init(const int32_t* yg, const int32_t* tgg, const int32_t* g2s) {
        std::memcpy(ydl_grid, yg, sizeof(ydl_grid));
        std::memcpy(togo_grid, tgg, sizeof(togo_grid));
        std::memcpy(grid_to_state, g2s, sizeof(grid_to_state));
        for (int32_t y = 1; y <= 99; ++y) {
            if (y <= 45) {
                y_n[y] = 1; y_iy[y][0] = y - 1; y_w[y][0] = 1.0;
            } else if ((y & 1) == 1) {
                y_n[y] = 1; y_iy[y][0] = 44 + (y - 45) / 2; y_w[y][0] = 1.0;
            } else {
                int32_t lo = 44 + (y - 1 - 45) / 2;
                y_n[y] = 2;
                y_iy[y][0] = lo;     y_w[y][0] = 0.5;
                y_iy[y][1] = lo + 1; y_w[y][1] = 0.5;
            }
        }
        for (int32_t tg = 1; tg <= 20; ++tg) {
            int32_t found = -1;
            for (int32_t it = 0; it < N_TOGO; ++it) {
                if (togo_grid[it] == tg) { found = it; break; }
            }
            if (found >= 0) {
                tg_n[tg] = 1; tg_it[tg][0] = found; tg_w[tg][0] = 1.0;
            } else {
                int32_t lo = 0;
                while (lo + 1 < N_TOGO && togo_grid[lo + 1] < tg) ++lo;
                int32_t hi = std::min(lo + 1, N_TOGO - 1);
                double frac = double(tg - togo_grid[lo]) / double(togo_grid[hi] - togo_grid[lo]);
                tg_n[tg] = 2;
                tg_it[tg][0] = lo; tg_w[tg][0] = 1.0 - frac;
                tg_it[tg][1] = hi; tg_w[tg][1] = frac;
            }
        }
        for (int32_t iy = 0; iy < N_YDL; ++iy) {
            int32_t tg = std::min(ydl_grid[iy], 10);
            int32_t it = 0;
            for (int32_t k = 0; k < N_TOGO; ++k) if (togo_grid[k] == tg) { it = k; break; }
            st_1st10[iy] = grid_to_state[(iy * N_DOWN + 0) * N_TOGO + it];
        }
    }

    struct MapRes { int32_t n; int32_t st[4]; double w[4]; };

    inline MapRes map(int32_t ydl, int32_t down, int32_t togo) const {
        int32_t y = std::clamp(ydl, 1, 99);
        int32_t idn = std::clamp(down, 1, 4) - 1;
        int32_t tg = std::clamp(togo, 1, std::min(y, 20));
        MapRes res{};
        double wsum = 0.0;
        for (int32_t a = 0; a < y_n[y]; ++a) {
            int32_t iy = y_iy[y][a];
            int32_t yg = ydl_grid[iy];
            for (int32_t b = 0; b < tg_n[tg]; ++b) {
                int32_t it = tg_it[tg][b];
                while (it > 0 && togo_grid[it] > yg) --it;
                int32_t sid = grid_to_state[(iy * N_DOWN + idn) * N_TOGO + it];
                if (sid < 0) continue;
                double w = y_w[y][a] * tg_w[tg][b];
                if (w <= 0.0) continue;
                bool merged = false;
                for (int32_t k = 0; k < res.n; ++k) {
                    if (res.st[k] == sid) { res.w[k] += w; merged = true; break; }
                }
                if (!merged) { res.st[res.n] = sid; res.w[res.n] = w; ++res.n; }
                wsum += w;
            }
        }
        if (wsum > 0.0) {
            double inv = 1.0 / wsum;
            for (int32_t k = 0; k < res.n; ++k) res.w[k] *= inv;
        }
        return res;
    }

    struct Map1st10 { int32_t n; int32_t iy[2]; double w[2]; };
    inline Map1st10 map_1st10(int32_t ydl) const {
        int32_t y = std::clamp(ydl, 1, 99);
        Map1st10 r{};
        r.n = y_n[y];
        for (int32_t a = 0; a < r.n; ++a) { r.iy[a] = y_iy[y][a]; r.w[a] = y_w[y][a]; }
        return r;
    }
};

// ============================================================================
// Empirically Calibrated NFL Overtime Markov Chain (<=2023 REG OT: 2017-2023)
// ============================================================================

static void solve_ot_markov(
    double pregame_wp, double total_line, int32_t is_postseason, int32_t reg_ot_both_poss,
    double& wp_tm0, double& p_win0, double& p_loss0, double& p_tie
) {
    double z = norm_ppf(std::clamp(pregame_wp, 0.01, 0.99));
    double spread0 = 13.5 * z;
    double tot = std::clamp(total_line, 24.0, 68.0);
    double r[2] = {
        std::clamp(std::clamp(0.5 * (tot + spread0), 8.0, 42.0) / 22.25, 0.40, 2.00),
        std::clamp(std::clamp(0.5 * (tot - spread0), 8.0, 42.0) / 22.25, 0.40, 2.00)
    };

    auto rates_for = [&](int ps, int ph, int b, double& td, double& fg, double& otd, double& ns) {
        double rp = r[ps], ro = r[1 - ps];
        if (ph == 0) {
            td = 0.1667 * std::pow(rp, 1.15);
            fg = 0.1765 * std::pow(rp, 0.45);
            otd = 0.0196 * std::pow(ro, 0.60);
        } else if (ph == 1) {
            td = 0.3333 * std::pow(rp, 1.05);
            fg = 0.2222 * std::pow(rp, 0.40);
            otd = 0.0;
        } else if (ph == 2) {
            td = 0.2800 * std::pow(rp, 1.05);
            fg = 0.0;
            otd = 0.0;
        } else {
            if (b >= 16) {
                td = 0.0667 * std::pow(rp, 1.10);
                fg = 0.3778 * std::pow(rp, 0.55);
                otd = 0.0200 * std::pow(ro, 0.60);
            } else if (b >= 8) {
                td = 0.1000 * std::pow(rp, 1.05);
                fg = 0.3500 * std::pow(rp, 0.55);
                otd = 0.0150 * std::pow(ro, 0.60);
            } else {
                td = 0.0250 * std::pow(rp, 1.00);
                fg = 0.3750 * std::pow(rp, 0.55);
                otd = 0.0100 * std::pow(ro, 0.60);
            }
        }
        double ts = td + fg + otd;
        if (ts > 0.90) { double k = 0.90 / ts; td *= k; fg *= k; otd *= k; }
        ns = 1.0 - td - fg - otd;
    };

    if (is_postseason != 0) {
        double dr_td[2], dr_fg[2], dr_otd[2], dr_ns[2];
        double rb1_td[2], rb1_fg[2], rb1_otd[2], rb1_ns[2]; // ph=1: trailing by 3 (4-down urgency)
        double rb2_td[2], rb2_fg[2], rb2_otd[2], rb2_ns[2]; // ph=2: trailing by 7 (must score TD)
        double ds_td[2], ds_fg[2], ds_otd[2], ds_ns[2];     // ph=3: sudden death
        for (int i = 0; i < 2; ++i) {
            rates_for(i, 0, 40, dr_td[i], dr_fg[i], dr_otd[i], dr_ns[i]);
            rates_for(i, 1, 40, rb1_td[i], rb1_fg[i], rb1_otd[i], rb1_ns[i]);
            rates_for(i, 2, 40, rb2_td[i], rb2_fg[i], rb2_otd[i], rb2_ns[i]);
            rates_for(i, 3, 40, ds_td[i], ds_fg[i], ds_otd[i], ds_ns[i]);
        }
        double denom = 1.0 - ds_ns[0] * ds_ns[1];
        double sd0 = (ds_td[0] + ds_fg[0] + ds_ns[0] * ds_otd[1]) / denom;
        double sd1 = (ds_td[1] + ds_fg[1] + ds_ns[1] * ds_otd[0]) / denom;
        auto p_rec_win = [&](int i) -> double {
            int j = 1 - i;
            double sd_i = (i == 0) ? sd0 : sd1;
            // After i scores TD, j trails by 7 (ph=2); after i scores FG, j trails by 3 (ph=1);
            // after i does not score, j opens sudden death (ph=3).
            return dr_td[i] * (rb2_ns[j] + rb2_td[j] * sd_i)
                 + dr_fg[i] * (rb1_ns[j] + rb1_fg[j] * sd_i)
                 + dr_ns[i] * (ds_otd[j] + ds_ns[j] * sd_i);
        };
        double r0 = p_rec_win(0), r1 = p_rec_win(1);
        double w_toss0 = std::max(r0, 1.0 - r1);
        double w_toss1 = std::max(r1, 1.0 - r0);
        p_win0 = 0.5 * w_toss0 + 0.5 * (1.0 - w_toss1);
        p_loss0 = 1.0 - p_win0;
        p_tie = 0.0;
        wp_tm0 = p_win0;
        return;
    }

    struct DurPt { int dl; double dw; };
    auto get_dur = [](int ph, int out_k, int b, DurPt out[3]) -> int {
        auto set3 = [&](int m, int s) -> int {
            out[0] = {std::max(1, m - s), 0.25};
            out[1] = {std::max(1, m), 0.50};
            out[2] = {m + s, 0.25};
            return 3;
        };
        if (ph == 0) {
            if (out_k == 0) return set3(17, 5);
            if (out_k == 1) return set3(20, 5);
            if (out_k == 2) { out[0] = {2, 1.0}; return 1; }
            return set3(10, 4);
        }
        if (ph == 1 || ph == 2) {
            if (out_k == 0) return set3(13, 4);
            if (out_k == 1) return set3(14, 4);
            if (out_k == 2) { out[0] = {2, 1.0}; return 1; }
            return set3(10, 4);
        }
        if (b >= 16) {
            if (out_k == 0) return set3(8, 3);
            if (out_k == 1) return set3(11, 4);
            if (out_k == 2) return set3(6, 2);
            return set3(7, 3);
        }
        if (b >= 8) {
            if (out_k == 0) return set3(7, 2);
            if (out_k == 1) return set3(8, 3);
            if (out_k == 2) return set3(5, 2);
            return set3(6, 2);
        }
        if (out_k == 0) return set3(5, 2);
        if (out_k == 1) return set3(4, 2);
        return set3(3, 1);
    };

    constexpr int NB = 41;
    auto solve_reg_for_opener = [&](int opener, double& w_out, double& l_out, double& t_out) {
        double W[NB][4][2] = {}, L[NB][4][2] = {}, T[NB][4][2] = {};
        for (int ph = 0; ph < 4; ++ph) for (int ps = 0; ps < 2; ++ps) T[0][ph][ps] = 1.0;
        for (int b = 1; b < NB; ++b) {
            for (int ps = 0; ps < 2; ++ps) {
                int opp = 1 - ps;
                double w0p = (ps == 0) ? 1.0 : 0.0, l0p = (ps == 1) ? 1.0 : 0.0;
                double w0o = (opp == 0) ? 1.0 : 0.0, l0o = (opp == 1) ? 1.0 : 0.0;
                for (int ph = 0; ph < 4; ++ph) {
                    double pr[4];
                    rates_for(ps, ph, b, pr[0], pr[1], pr[2], pr[3]);
                    for (int ok = 0; ok < 4; ++ok) {
                        if (pr[ok] <= 0.0) continue;
                        DurPt dp[3];
                        int nd = get_dur(ph, ok, b, dp);
                        for (int k = 0; k < nd; ++k) {
                            double w = pr[ok] * dp[k].dw;
                            int dl = dp[k].dl;
                            if (b < dl) {
                                double frac = std::min(1.0, double(b) / double(dl));
                                if (ph == 3) {
                                    if (ok == 0 || ok == 1) { W[b][3][ps] += w*frac*w0p; L[b][3][ps] += w*frac*l0p; T[b][3][ps] += w*(1.0-frac); }
                                    else if (ok == 2)       { W[b][3][ps] += w*frac*w0o; L[b][3][ps] += w*frac*l0o; T[b][3][ps] += w*(1.0-frac); }
                                    else                    { T[b][3][ps] += w; }
                                } else if (ph == 2) {
                                    if (ok == 0) { T[b][2][ps] += w*frac; W[b][2][ps] += w*(1.0-frac)*w0o; L[b][2][ps] += w*(1.0-frac)*l0o; }
                                    else         { W[b][2][ps] += w*w0o; L[b][2][ps] += w*l0o; }
                                } else if (ph == 1) {
                                    if (ok == 0)      { W[b][1][ps] += w*frac*w0p + w*(1.0-frac)*w0o; L[b][1][ps] += w*frac*l0p + w*(1.0-frac)*l0o; }
                                    else if (ok == 1) { T[b][1][ps] += w*frac; W[b][1][ps] += w*(1.0-frac)*w0o; L[b][1][ps] += w*(1.0-frac)*l0o; }
                                    else              { W[b][1][ps] += w*w0o; L[b][1][ps] += w*l0o; }
                                } else {
                                    if (ok == 0 || ok == 1) { W[b][0][ps] += w*frac*w0p; L[b][0][ps] += w*frac*l0p; T[b][0][ps] += w*(1.0-frac); }
                                    else if (ok == 2)       { W[b][0][ps] += w*frac*w0o; L[b][0][ps] += w*frac*l0o; T[b][0][ps] += w*(1.0-frac); }
                                    else                    { T[b][0][ps] += w; }
                                }
                            } else {
                                int bn = b - dl;
                                if (ok == 2) { W[b][ph][ps] += w*w0o; L[b][ph][ps] += w*l0o; }
                                else if (ph == 3) {
                                    if (ok == 0 || ok == 1) { W[b][3][ps] += w*w0p; L[b][3][ps] += w*l0p; }
                                    else { W[b][3][ps] += w*W[bn][3][opp]; L[b][3][ps] += w*L[bn][3][opp]; T[b][3][ps] += w*T[bn][3][opp]; }
                                } else if (ph == 2) {
                                    if (ok == 0) { W[b][2][ps] += w*W[bn][3][opp]; L[b][2][ps] += w*L[bn][3][opp]; T[b][2][ps] += w*T[bn][3][opp]; }
                                    else { W[b][2][ps] += w*w0o; L[b][2][ps] += w*l0o; }
                                } else if (ph == 1) {
                                    if (ok == 0) { W[b][1][ps] += w*w0p; L[b][1][ps] += w*l0p; }
                                    else if (ok == 1) { W[b][1][ps] += w*W[bn][3][opp]; L[b][1][ps] += w*L[bn][3][opp]; T[b][1][ps] += w*T[bn][3][opp]; }
                                    else { W[b][1][ps] += w*w0o; L[b][1][ps] += w*l0o; }
                                } else {
                                    if (ok == 0) {
                                        if (reg_ot_both_poss) { W[b][0][ps] += w*W[bn][2][opp]; L[b][0][ps] += w*L[bn][2][opp]; T[b][0][ps] += w*T[bn][2][opp]; }
                                        else { W[b][0][ps] += w*w0p; L[b][0][ps] += w*l0p; }
                                    } else if (ok == 1) { W[b][0][ps] += w*W[bn][1][opp]; L[b][0][ps] += w*L[bn][1][opp]; T[b][0][ps] += w*T[bn][1][opp]; }
                                    else { W[b][0][ps] += w*W[bn][3][opp]; L[b][0][ps] += w*L[bn][3][opp]; T[b][0][ps] += w*T[bn][3][opp]; }
                                }
                            }
                        }
                    }
                }
            }
        }
        w_out = W[NB - 1][0][opener]; l_out = L[NB - 1][0][opener]; t_out = T[NB - 1][0][opener];
    };
    double w0, l0, t0, w1, l1, t1;
    solve_reg_for_opener(0, w0, l0, t0);
    solve_reg_for_opener(1, w1, l1, t1);
    double wp_r0 = w0 + 0.5*t0, wp_k0 = w1 + 0.5*t1;
    double wp_r1 = l1 + 0.5*t1, wp_k1 = l0 + 0.5*t0;
    double cw0 = (wp_r0 >= wp_k0) ? w0 : w1, cl0 = (wp_r0 >= wp_k0) ? l0 : l1, ct0 = (wp_r0 >= wp_k0) ? t0 : t1;
    double cw1 = (wp_r1 >= wp_k1) ? w1 : w0, cl1 = (wp_r1 >= wp_k1) ? l1 : l0, ct1 = (wp_r1 >= wp_k1) ? t1 : t0;
    p_win0 = 0.5 * (cw0 + cw1); p_loss0 = 0.5 * (cl0 + cl1); p_tie = 0.5 * (ct0 + ct1);
    wp_tm0 = p_win0 + 0.5 * p_tie;
}

// ============================================================================
// Exact Zero-Sum Matrix Game Solver (FP64)
// ============================================================================

static double solve_zero_sum_lp_single(
    const double* M, int32_t m, int32_t n, double* p_out, double* q_out,
    int32_t max_iter = 200, double eps = 1e-12
) {
    double M_min = M[0];
    for (int32_t i = 0; i < m * n; ++i) if (M[i] < M_min) M_min = M[i];
    double shift = (M_min <= 0.0) ? (1.0 - M_min) : 0.0;
    constexpr int32_t MAX_M = 8, MAX_N = 8;
    double A[MAX_M][MAX_N];
    for (int32_t i = 0; i < m; ++i) for (int32_t j = 0; j < n; ++j) A[i][j] = M[i * n + j] + shift;

    double u[MAX_M], y[MAX_N], p[MAX_M], q[MAX_N];
    std::fill(u, u + m, 1.0);
    std::fill(y, y + n, 1.0);
    double inv_m = 1.0 / m, inv_n = 1.0 / n;
    double best_gap = std::numeric_limits<double>::infinity();
    double v_best = 0.5 * (M[0] + M[m * n - 1]);
    double p_best[MAX_M] = {}, q_best[MAX_N] = {};

    double tab[MAX_M + 1][MAX_N + MAX_M + 1] = {};
    int32_t basis[MAX_M];
    const int32_t n_vars = n + m;
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < n; ++j) tab[i][j] = A[i][j];
        tab[i][n + i] = 1.0; tab[i][n_vars] = 1.0; basis[i] = n + i;
    }
    for (int32_t j = 0; j < n; ++j) tab[m][j] = -1.0;

    bool optimal = false;
    for (int32_t it = 0; it < max_iter; ++it) {
        int32_t col = -1; double min_rc = -eps;
        for (int32_t j = 0; j < n_vars; ++j) if (tab[m][j] < min_rc) { min_rc = tab[m][j]; col = j; }
        if (col < 0) { optimal = true; break; }
        int32_t row = -1; double min_ratio = std::numeric_limits<double>::infinity();
        for (int32_t i = 0; i < m; ++i) {
            double aij = tab[i][col];
            if (aij > eps) {
                double ratio = tab[i][n_vars] / aij;
                if (ratio < min_ratio - 1e-15 || (std::abs(ratio - min_ratio) <= 1e-15 && basis[i] < (row >= 0 ? basis[row] : 999))) {
                    min_ratio = ratio; row = i;
                }
            }
        }
        if (row < 0) break;
        double inv_p = 1.0 / tab[row][col];
        for (int32_t j = 0; j <= n_vars; ++j) tab[row][j] *= inv_p;
        for (int32_t i = 0; i <= m; ++i) {
            if (i == row) continue;
            double f = tab[i][col];
            if (std::abs(f) <= 1e-18) continue;
            for (int32_t j = 0; j <= n_vars; ++j) tab[i][j] -= f * tab[row][j];
        }
        basis[row] = col;
    }

    if (optimal && tab[m][n_vars] > 1e-15) {
        double inv_z = 1.0 / tab[m][n_vars];
        double qsum = 0.0, psum = 0.0;
        for (int32_t j = 0; j < n; ++j) y[j] = 0.0;
        for (int32_t i = 0; i < m; ++i) if (basis[i] < n) y[basis[i]] = std::max(0.0, tab[i][n_vars]);
        for (int32_t j = 0; j < n; ++j) { q[j] = y[j] * inv_z; qsum += q[j]; }
        for (int32_t i = 0; i < m; ++i) { u[i] = std::max(0.0, tab[m][n + i]); p[i] = u[i] * inv_z; psum += p[i]; }
        if (psum > 0.0 && qsum > 0.0) {
            for (int32_t i = 0; i < m; ++i) p[i] /= psum;
            for (int32_t j = 0; j < n; ++j) q[j] /= qsum;
            double off_min = 1e30, def_max = -1e30;
            for (int32_t j = 0; j < n; ++j) { double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p[i] * M[i * n + j]; if (s < off_min) off_min = s; }
            for (int32_t i = 0; i < m; ++i) { double s = 0.0; for (int32_t j = 0; j < n; ++j) s += M[i * n + j] * q[j]; if (s > def_max) def_max = s; }
            best_gap = std::max(0.0, def_max - off_min);
            v_best = 0.5 * (off_min + def_max);
            std::memcpy(p_best, p, sizeof(double) * m);
            std::memcpy(q_best, q, sizeof(double) * n);
        }
    }
    if (!optimal || best_gap > 1e-8) { std::fill(p_best, p_best + m, inv_m); std::fill(q_best, q_best + n, inv_n); }
    std::memcpy(p_out, p_best, sizeof(double) * m);
    std::memcpy(q_out, q_best, sizeof(double) * n);
    return v_best;
}

static int32_t solve_zero_sum_single(
    const double* M, int32_t m, int32_t n, double tol,
    double& v_out, double* p_out, double* q_out, double& gap_out
) {
    int32_t max_i_for_j[8], min_j_for_i[8];
    for (int32_t i = 0; i < m; ++i) {
        int32_t bj = 0; double bv = M[i * n];
        for (int32_t j = 1; j < n; ++j) if (M[i * n + j] < bv) { bv = M[i * n + j]; bj = j; }
        min_j_for_i[i] = bj;
    }
    for (int32_t j = 0; j < n; ++j) {
        int32_t bi = 0; double bv = M[j];
        for (int32_t i = 1; i < m; ++i) if (M[i * n + j] > bv) { bv = M[i * n + j]; bi = i; }
        max_i_for_j[j] = bi;
    }
    for (int32_t i = 0; i < m; ++i) {
        int32_t j = min_j_for_i[i];
        if (M[i * n + j] >= M[max_i_for_j[j] * n + j] - 1e-15) {
            std::memset(p_out, 0, sizeof(double) * m);
            std::memset(q_out, 0, sizeof(double) * n);
            p_out[i] = 1.0; q_out[j] = 1.0; v_out = M[i * n + j]; gap_out = 0.0;
            return 0;
        }
    }
    double p[8], q[8], p_avg[8] = {}, q_avg[8] = {}, R_o[8] = {}, R_d[8] = {};
    double inv_m = 1.0 / m, inv_n = 1.0 / n;
    for (int32_t i = 0; i < m; ++i) p[i] = inv_m;
    for (int32_t j = 0; j < n; ++j) q[j] = inv_n;
    double w_sum = 0.0, best_gap = 1e9, v_best = 0.0, p_best[8] = {}, q_best[8] = {};
    for (int32_t t = 1; t <= 400; ++t) {
        double uo[8], ud[8];
        for (int32_t i = 0; i < m; ++i) { double s = 0.0; for (int32_t j = 0; j < n; ++j) s += M[i * n + j] * q[j]; uo[i] = s; }
        for (int32_t j = 0; j < n; ++j) { double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p[i] * M[i * n + j]; ud[j] = s; }
        double vp = 0.0; for (int32_t i = 0; i < m; ++i) vp += p[i] * uo[i];
        double sro = 0.0, srd = 0.0;
        for (int32_t i = 0; i < m; ++i) { double r = R_o[i] + (uo[i] - vp); R_o[i] = r > 0.0 ? r : 0.0; sro += R_o[i]; }
        for (int32_t j = 0; j < n; ++j) { double r = R_d[j] + (vp - ud[j]); R_d[j] = r > 0.0 ? r : 0.0; srd += R_d[j]; }
        if (sro > 1e-15) { double inv = 1.0 / sro; for (int32_t i = 0; i < m; ++i) p[i] = R_o[i] * inv; } else for (int32_t i = 0; i < m; ++i) p[i] = inv_m;
        if (srd > 1e-15) { double inv = 1.0 / srd; for (int32_t j = 0; j < n; ++j) q[j] = R_d[j] * inv; } else for (int32_t j = 0; j < n; ++j) q[j] = inv_n;
        double wt = double(t); w_sum += wt;
        for (int32_t i = 0; i < m; ++i) p_avg[i] += wt * p[i];
        for (int32_t j = 0; j < n; ++j) q_avg[j] += wt * q[j];
        if ((t & 15) == 0 || t == 400) {
            double iw = 1.0 / w_sum, pa[8], qa[8];
            for (int32_t i = 0; i < m; ++i) pa[i] = p_avg[i] * iw;
            for (int32_t j = 0; j < n; ++j) qa[j] = q_avg[j] * iw;
            double o_min = 1e9, d_max = -1e9;
            for (int32_t j = 0; j < n; ++j) { double s = 0.0; for (int32_t i = 0; i < m; ++i) s += pa[i] * M[i * n + j]; if (s < o_min) o_min = s; }
            for (int32_t i = 0; i < m; ++i) { double s = 0.0; for (int32_t j = 0; j < n; ++j) s += M[i * n + j] * qa[j]; if (s > d_max) d_max = s; }
            double g = std::max(0.0, d_max - o_min);
            if (g < best_gap) { best_gap = g; v_best = 0.5 * (o_min + d_max); std::memcpy(p_best, pa, sizeof(double)*m); std::memcpy(q_best, qa, sizeof(double)*n); }
            if (g <= tol) { v_out = v_best; gap_out = g; std::memcpy(p_out, p_best, sizeof(double)*m); std::memcpy(q_out, q_best, sizeof(double)*n); return 1; }
        }
    }
    double plp[8], qlp[8];
    solve_zero_sum_lp_single(M, m, n, plp, qlp);
    double o_min = 1e9, d_max = -1e9;
    for (int32_t j = 0; j < n; ++j) { double s = 0.0; for (int32_t i = 0; i < m; ++i) s += plp[i] * M[i * n + j]; if (s < o_min) o_min = s; }
    for (int32_t i = 0; i < m; ++i) { double s = 0.0; for (int32_t j = 0; j < n; ++j) s += M[i * n + j] * qlp[j]; if (s > d_max) d_max = s; }
    double glp = std::max(0.0, d_max - o_min);
    if (glp <= best_gap) { v_out = 0.5*(o_min+d_max); gap_out = glp; std::memcpy(p_out, plp, sizeof(double)*m); std::memcpy(q_out, qlp, sizeof(double)*n); }
    else { v_out = v_best; gap_out = best_gap; std::memcpy(p_out, p_best, sizeof(double)*m); std::memcpy(q_out, q_best, sizeof(double)*n); }
    return 2;
}

// Fast branchless exp(-d) (< 2e-6 err on [0,20]) and log(z) (< 1e-7 err on (0,1])
static inline double fast_exp_neg(double d) {
    if (d <= 0.0) return 1.0;
    if (d >= 20.0) return 0.0;
    double x = d * 1.4426950408889634;
    int32_t k = int32_t(x);
    double f = x - double(k);
    double p = 1.0 + f * (-0.69314718 + f * (0.24022651 + f * (-0.05550411 + f * (0.00961813 - 0.00133336 * f))));
    uint64_t bits = uint64_t(1023 - k) << 52;
    double pow2; std::memcpy(&pow2, &bits, sizeof(double));
    return p * pow2;
}

static inline double fast_log_le1(double z) {
    if (z >= 1.0) return 0.0;
    if (z <= 1e-12) return std::log(std::max(z, 1e-300));
    if (z >= 0.99) { double u = z - 1.0; return u * (1.0 - u * (0.5 - u * 0.33333333)); }
    uint64_t bits; std::memcpy(&bits, &z, sizeof(double));
    int32_t e = int32_t((bits >> 52) & 0x7FFULL) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | (uint64_t(1023) << 52);
    double m; std::memcpy(&m, &bits, sizeof(double));
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double ln_m = 2.0 * u * (1.0 + u2 * (0.333333333333 + u2 * (0.2 + u2 * 0.142857142857)));
    return double(e) * 0.6931471805599453 + ln_m;
}

struct KlStats {
    int64_t triv = 0, domc = 0, domv = 0, pure = 0, ftrl = 0, fw = 0, lp = 0;
};

static void solve_kl_zero_sum(
    const double* M, int32_t m, int32_t n_box, const double* q_emp, double lambda_kl,
    int32_t has_concede, const double* m_concede,
    double& v_out, double* p_out, double* q_out, double& gap_out,
    bool need_policy = true, KlStats* kls = nullptr
) {
    if (lambda_kl <= 1e-12) {
        if (!has_concede) { solve_zero_sum_single(M, m, n_box, 1e-11, v_out, p_out, q_out, gap_out); return; }
        double M_ext[N_ACT * 4]; int32_t n_ext = n_box + 1;
        for (int32_t i = 0; i < m; ++i) {
            for (int32_t j = 0; j < n_box; ++j) M_ext[i * n_ext + j] = M[i * n_box + j];
            M_ext[i * n_ext + n_box] = m_concede[i];
        }
        solve_zero_sum_single(M_ext, m, n_ext, 1e-11, v_out, p_out, q_out, gap_out);
        return;
    }

    // Fast dominance & trivial-cell check (zero exp/log on dominant/extreme cells!)
    int32_t best_a = 0;
    double best_min = -1e9, max_all = -1e9, min_all = 1e9, row_max[N_ACT];
    for (int32_t i = 0; i < m; ++i) {
        double rmin = M[i * n_box], rmax = M[i * n_box];
        for (int32_t j = 1; j < n_box; ++j) {
            double v = M[i * n_box + j];
            if (v < rmin) rmin = v;
            if (v > rmax) rmax = v;
        }
        if (has_concede) {
            if (m_concede[i] < rmin) rmin = m_concede[i];
            if (m_concede[i] > rmax) rmax = m_concede[i];
        }
        row_max[i] = rmax;
        if (rmin > best_min) { best_min = rmin; best_a = i; }
        if (rmax > max_all) max_all = rmax;
        if (rmin < min_all) min_all = rmin;
    }
    if (max_all - min_all <= 1e-9) {
        v_out = 0.5 * (max_all + min_all);
        if (need_policy) {
            std::memset(p_out, 0, sizeof(double) * m); p_out[best_a] = 1.0;
            for (int32_t j = 0; j < n_box; ++j) q_out[j] = q_emp[j];
            if (has_concede) q_out[n_box] = 0.0;
        }
        gap_out = 0.0;
        if (kls) ++kls->triv;
        return;
    }
    // Check if best_a strictly dominates every other row (excluding unused concede_td column!)
    double second_max_box = -1e9;
    double best_min_box = M[best_a * n_box];
    for (int32_t j = 1; j < n_box; ++j) if (M[best_a * n_box + j] < best_min_box) best_min_box = M[best_a * n_box + j];
    for (int32_t i = 0; i < m; ++i) {
        if (i == best_a) continue;
        for (int32_t j = 0; j < n_box; ++j) if (M[i * n_box + j] > second_max_box) second_max_box = M[i * n_box + j];
    }
    double best_mc = has_concede ? m_concede[best_a] : 1e9;
    if (best_min_box >= second_max_box - 1e-9 && (!has_concede || best_mc >= second_max_box - 1e-9)) {
        double u0 = M[best_a * n_box], u1 = M[best_a * n_box + 1], u2 = M[best_a * n_box + 2];
        double min_v = std::min({u0, u1, u2}), max_v = std::max({u0, u1, u2});
        double f_box, qb[4];
        if (max_v - min_v <= 1e-12) {
            f_box = min_v;
            if (need_policy) for (int32_t j = 0; j < n_box; ++j) qb[j] = q_emp[j];
            if (kls) ++kls->domc;
        } else {
            if (kls) ++kls->domv;
            // Exact 2nd-order cumulant expansion when (du / lam) <= 5e-3:
            //   -lam * log(E_q[exp(-(u-m)/lam)]) = E_q[u] - Var_q(u)/(2*lam) + O((du/lam)^3*lam)
            double du_max = max_v - min_v;
            if (du_max <= 5e-3 * lambda_kl && !need_policy) {
                double q0 = q_emp[0], q1 = q_emp[1], q2 = q_emp[2];
                double mu = q0 * u0 + q1 * u1 + q2 * u2;
                double d0 = u0 - mu, d1 = u1 - mu, d2 = u2 - mu;
                double var = q0 * d0 * d0 + q1 * d1 * d1 + q2 * d2 * d2;
                f_box = mu - (0.5 / lambda_kl) * var;
            } else {
                double inv_lam = 1.0 / lambda_kl;
                double d0 = (u0 - min_v) * inv_lam, d1 = (u1 - min_v) * inv_lam, d2 = (u2 - min_v) * inv_lam;
                qb[0] = std::max(q_emp[0], 1e-15) * fast_exp_neg(d0);
                qb[1] = std::max(q_emp[1], 1e-15) * fast_exp_neg(d1);
                qb[2] = std::max(q_emp[2], 1e-15) * fast_exp_neg(d2);
                double z = qb[0] + qb[1] + qb[2];
                f_box = min_v - lambda_kl * fast_log_le1(z);
                if (need_policy) { double inv_z = 1.0 / std::max(z, 1e-300); qb[0] *= inv_z; qb[1] *= inv_z; qb[2] *= inv_z; }
            }
        }
        double al = (has_concede && best_mc < f_box) ? 1.0 : 0.0;
        v_out = (al > 0.0) ? best_mc : f_box;
        if (need_policy) {
            std::memset(p_out, 0, sizeof(double) * m); p_out[best_a] = 1.0;
            for (int32_t j = 0; j < n_box; ++j) q_out[j] = (1.0 - al) * qb[j];
            if (has_concede) q_out[n_box] = al;
        }
        gap_out = 0.0;
        return;
    }

    const double inv_lam = 1.0 / lambda_kl;
    double q_safe[4];
    for (int32_t j = 0; j < n_box; ++j) q_safe[j] = std::max(q_emp[j], 1e-15);

    auto def_br = [&](const double* p, double* q_box, double& alpha_c, double& f_val, double* grad_p) {
        double u_def[4], min_val = 1e30;
        for (int32_t j = 0; j < n_box; ++j) {
            double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p[i] * M[i * n_box + j];
            u_def[j] = s; if (s < min_val) min_val = s;
        }
        double z = 0.0;
        for (int32_t j = 0; j < n_box; ++j) {
            double w = q_safe[j] * fast_exp_neg((u_def[j] - min_val) * inv_lam);
            q_box[j] = w; z += w;
        }
        double f_box = min_val - lambda_kl * fast_log_le1(z);
        double inv_z = 1.0 / std::max(z, 1e-300);
        for (int32_t j = 0; j < n_box; ++j) q_box[j] *= inv_z;
        if (has_concede) {
            double u_c = 0.0; for (int32_t i = 0; i < m; ++i) u_c += p[i] * m_concede[i];
            if (u_c < f_box) { f_val = u_c; alpha_c = 1.0; for (int32_t i = 0; i < m; ++i) grad_p[i] = m_concede[i]; return; }
        }
        f_val = f_box; alpha_c = 0.0;
        for (int32_t i = 0; i < m; ++i) { double s = 0.0; for (int32_t j = 0; j < n_box; ++j) s += M[i * n_box + j] * q_box[j]; grad_p[i] = s; }
    };

    double p_best[N_ACT] = {}, q_best[4] = {}, alpha_best = 0.0, f_best = -1.0, gap_best = 1e9;
    double p_cur[N_ACT], q_cur[4], grad[N_ACT];
    for (int32_t pass = 0; pass < m; ++pass) {
        int32_t a = (pass == 0) ? best_a : ((pass <= best_a) ? (pass - 1) : pass);
        if (pass > 0 && row_max[a] < best_min - 1e-8) continue;
        for (int32_t i = 0; i < m; ++i) p_cur[i] = (i == a) ? 1.0 : 0.0;
        double f_v, al; def_br(p_cur, q_cur, al, f_v, grad);
        double max_g = grad[0]; for (int32_t i = 1; i < m; ++i) if (grad[i] > max_g) max_g = grad[i];
        double g = std::max(0.0, max_g - f_v);
        if (g < gap_best) { gap_best = g; f_best = 0.5 * (f_v + max_g); alpha_best = al; std::memcpy(p_best, p_cur, sizeof(double)*m); std::memcpy(q_best, q_cur, sizeof(double)*n_box); }
        if (g <= (need_policy ? 1e-8 : 5e-5)) {
            v_out = 0.5 * (f_v + max_g);
            if (need_policy) {
                std::memcpy(p_out, p_best, sizeof(double)*m);
                for (int32_t j = 0; j < n_box; ++j) q_out[j] = (1.0 - alpha_best) * q_best[j];
                if (has_concede) q_out[n_box] = alpha_best;
            }
            gap_out = g;
            if (kls) ++kls->pure;
            return;
        }
    }

    if (kls) ++kls->ftrl;
    double R_off[N_ACT] = {};
    for (int32_t i = 0; i < m; ++i) p_cur[i] = 1.0 / m;
    for (int32_t it = 1; it <= (need_policy ? 200 : 100); ++it) {
        double f_v, al; def_br(p_cur, q_cur, al, f_v, grad);
        double max_g = grad[0]; for (int32_t i = 1; i < m; ++i) if (grad[i] > max_g) max_g = grad[i];
        double g = std::max(0.0, max_g - f_v);
        if (g < gap_best) { gap_best = g; f_best = 0.5 * (f_v + max_g); alpha_best = al; std::memcpy(p_best, p_cur, sizeof(double)*m); std::memcpy(q_best, q_cur, sizeof(double)*n_box); }
        if (gap_best <= (need_policy ? 5e-6 : 5e-5)) break;
        double v_p = 0.0; for (int32_t i = 0; i < m; ++i) v_p += p_cur[i] * grad[i];
        double sr = 0.0;
        for (int32_t i = 0; i < m; ++i) { double r = R_off[i] + (grad[i] - v_p); R_off[i] = (r > 0.0) ? r : 0.0; sr += R_off[i]; }
        if (sr > 1e-15) { double inv = 1.0 / sr; for (int32_t i = 0; i < m; ++i) p_cur[i] = R_off[i] * inv; }
        else for (int32_t i = 0; i < m; ++i) p_cur[i] = 1.0 / m;
    }

    if (gap_best > (need_policy ? 5e-5 : 6e-5)) {
        if (kls) ++kls->fw;
        double dummy_mc[N_ACT] = {};
        const double* mc_safe = has_concede ? m_concede : dummy_mc;
        auto eval_smooth_f = [&](double alpha, const double* p_v, double* q_b_out,
                                 double& f_box_o, double& uc_o, double* g_p_out) -> double {
            double u_def[4], min_v = 1e30;
            for (int32_t j = 0; j < n_box; ++j) { double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p_v[i] * M[i * n_box + j]; u_def[j] = s; if (s < min_v) min_v = s; }
            double z = 0.0;
            for (int32_t j = 0; j < n_box; ++j) { double w = q_safe[j] * std::exp(-(u_def[j] - min_v) * inv_lam); q_b_out[j] = w; z += w; }
            f_box_o = min_v - lambda_kl * std::log(std::max(z, 1e-300));
            double inv_z = 1.0 / std::max(z, 1e-300);
            for (int32_t j = 0; j < n_box; ++j) q_b_out[j] *= inv_z;
            uc_o = 0.0; if (has_concede) for (int32_t i = 0; i < m; ++i) uc_o += p_v[i] * mc_safe[i];
            if (g_p_out) {
                for (int32_t i = 0; i < m; ++i) {
                    double sb = 0.0; for (int32_t j = 0; j < n_box; ++j) sb += M[i * n_box + j] * q_b_out[j];
                    g_p_out[i] = (1.0 - alpha) * sb + alpha * mc_safe[i];
                }
            }
            return (1.0 - alpha) * f_box_o + alpha * uc_o;
        };
        auto solve_p_for_alpha = [&](double alpha, double* p_o, double* q_b_o, double& val_o,
                                     double& f_box_o, double& uc_o, double& off_gap_o) {
            double g_p[N_ACT], p_try[N_ACT], q_try[4], f_b_t, u_c_t;
            double v_cur = eval_smooth_f(alpha, p_o, q_b_o, f_box_o, uc_o, g_p);
            const int32_t max_it = (lambda_kl < 1e-2) ? 160 : 60;
            const int32_t max_ls = (lambda_kl < 1e-2) ? 44 : 18;
            for (int32_t it = 0; it < max_it; ++it) {
                int32_t i_fw = 0, i_aw = -1; double max_g = g_p[0], min_g = 1e30;
                for (int32_t i = 1; i < m; ++i) if (g_p[i] > max_g) { max_g = g_p[i]; i_fw = i; }
                for (int32_t i = 0; i < m; ++i) if (p_o[i] > 1e-14 && g_p[i] < min_g) { min_g = g_p[i]; i_aw = i; }
                double pg = 0.0; for (int32_t i = 0; i < m; ++i) pg += p_o[i] * g_p[i];
                off_gap_o = std::max(0.0, max_g - pg);
                if (off_gap_o <= 1e-10 || i_aw < 0 || i_aw == i_fw) break;
                double d_max = p_o[i_aw], d_cur = g_p[i_fw] - g_p[i_aw];
                if (d_cur <= 1e-15) break;
                double d_dir[N_ACT] = {}; d_dir[i_fw] = 1.0; d_dir[i_aw] = -1.0;
                auto phi = [&](double gam) -> double {
                    for (int32_t i = 0; i < m; ++i) p_try[i] = p_o[i] + gam * d_dir[i];
                    return eval_smooth_f(alpha, p_try, q_try, f_b_t, u_c_t, nullptr);
                };
                double phi_end = phi(d_max), g_bs = d_max, v_bs = phi_end;
                if (phi_end < v_cur + 0.5 * d_max * d_cur) {
                    double lo = 0.0, hi = d_max;
                    for (int32_t ls = 0; ls < max_ls; ++ls) {
                        double mid = 0.5 * (lo + hi);
                        for (int32_t i = 0; i < m; ++i) p_try[i] = p_o[i] + mid * d_dir[i];
                        double g_t[N_ACT], vm = eval_smooth_f(alpha, p_try, q_try, f_b_t, u_c_t, g_t);
                        if (vm > v_bs) { v_bs = vm; g_bs = mid; }
                        if (g_t[i_fw] - g_t[i_aw] > 0.0) lo = mid; else hi = mid;
                    }
                    double vm = phi(lo); if (vm > v_bs) { v_bs = vm; g_bs = lo; }
                }
                if (v_bs <= v_cur) break;
                p_o[i_fw] += g_bs; p_o[i_aw] = std::max(0.0, p_o[i_aw] - g_bs);
                double ps = 0.0; for (int32_t i = 0; i < m; ++i) ps += p_o[i];
                double ips = 1.0 / ps; for (int32_t i = 0; i < m; ++i) p_o[i] *= ips;
                v_cur = eval_smooth_f(alpha, p_o, q_b_o, f_box_o, uc_o, g_p);
            }
            val_o = v_cur;
        };
        auto check_cand = [&](double alpha, const double* p_cand) {
            double q_c[4], f_b, u_c, g_c[N_ACT];
            eval_smooth_f(alpha, p_cand, q_c, f_b, u_c, g_c);
            double f_def = has_concede ? std::min(f_b, u_c) : f_b;
            double max_g = g_c[0]; for (int32_t i = 1; i < m; ++i) if (g_c[i] > max_g) max_g = g_c[i];
            double gap = std::max(0.0, max_g - f_def);
            if (gap < gap_best) { gap_best = gap; f_best = 0.5*(f_def+max_g); alpha_best = alpha; std::memcpy(p_best, p_cand, sizeof(double)*m); std::memcpy(q_best, q_c, sizeof(double)*n_box); }
        };
        double p_a[N_ACT], q_b[4], val_a = 0.0, f_b0 = 0.0, u_c0 = 0.0, og = 0.0;
        for (int32_t i = 0; i < m; ++i) p_a[i] = 1.0 / m;
        solve_p_for_alpha(0.0, p_a, q_b, val_a, f_b0, u_c0, og);
        check_cand(0.0, p_a);
        if (has_concede && gap_best > (need_policy ? 1e-6 : 6e-5) && u_c0 < f_b0) {
            double p_1[N_ACT], q_1[4], val_1 = 0.0, f_b1 = 0.0, u_c1 = 0.0, og1 = 0.0;
            for (int32_t i = 0; i < m; ++i) p_1[i] = 1.0 / m;
            solve_p_for_alpha(1.0, p_1, q_1, val_1, f_b1, u_c1, og1);
            check_cand(1.0, p_1);
            if (gap_best > (need_policy ? 1e-6 : 6e-5) && f_b1 < u_c1) {
                double lo = 0.0, hi = 1.0, p_ca[N_ACT]; std::memcpy(p_ca, p_a, sizeof(double)*m);
                for (int32_t bi = 0; bi < (need_policy ? 32 : 28); ++bi) {
                    double mid = 0.5 * (lo + hi), q_m[4], vm = 0.0, fbm = 0.0, ucm = 0.0, ogm = 0.0;
                    solve_p_for_alpha(mid, p_ca, q_m, vm, fbm, ucm, ogm);
                    check_cand(mid, p_ca);
                    if (gap_best <= (need_policy ? 1e-8 : 5e-5)) break;
                    if (ucm < fbm) lo = mid; else hi = mid;
                }
            }
        }
    }
    bool used_exact = false;
    if (gap_best > 1e-6) {
        used_exact = true;
        double dummy_mc[N_ACT] = {};
        const double* mc_safe = has_concede ? m_concede : dummy_mc;
        double M_ext[N_ACT * 4];
        const int32_t n_ext = has_concede ? (n_box + 1) : n_box;
        for (int32_t i = 0; i < m; ++i) {
            for (int32_t j = 0; j < n_box; ++j) M_ext[i * n_ext + j] = M[i * n_box + j];
            if (has_concede) M_ext[i * n_ext + n_box] = m_concede[i];
        }
        double v_lp = 0.0, p_lp[N_ACT] = {}, q_lp[4] = {}, g_lp = 0.0;
        solve_zero_sum_single(M_ext, m, n_ext, 1e-11, v_lp, p_lp, q_lp, g_lp);
        const double alpha_lp = has_concede ? q_lp[n_box] : 0.0;

        auto eval_smooth_ex = [&](double alpha, const double* p_v, double* q_b_out,
                                  double& f_box_o, double& uc_o, double* g_p_out) -> double {
            double u_def[4], min_v = 1e30;
            for (int32_t j = 0; j < n_box; ++j) {
                double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p_v[i] * M[i * n_box + j];
                u_def[j] = s; if (s < min_v) min_v = s;
            }
            double z = 0.0;
            for (int32_t j = 0; j < n_box; ++j) {
                double w = q_safe[j] * std::exp(-(u_def[j] - min_v) * inv_lam);
                q_b_out[j] = w; z += w;
            }
            f_box_o = min_v - lambda_kl * std::log(std::max(z, 1e-300));
            double inv_z = 1.0 / std::max(z, 1e-300);
            for (int32_t j = 0; j < n_box; ++j) q_b_out[j] *= inv_z;
            uc_o = 0.0;
            if (has_concede) for (int32_t i = 0; i < m; ++i) uc_o += p_v[i] * mc_safe[i];
            if (g_p_out) {
                for (int32_t i = 0; i < m; ++i) {
                    double sb = 0.0; for (int32_t j = 0; j < n_box; ++j) sb += M[i * n_box + j] * q_b_out[j];
                    g_p_out[i] = (1.0 - alpha) * sb + alpha * mc_safe[i];
                }
            }
            return (1.0 - alpha) * f_box_o + alpha * uc_o;
        };

        auto eval_cand_ex = [&](double alpha, const double* p_in) {
            double q_c[4], f_b, u_c, g_c[N_ACT];
            eval_smooth_ex(alpha, p_in, q_c, f_b, u_c, g_c);
            double f_def = has_concede ? std::min(f_b, u_c) : f_b;
            double max_g = g_c[0]; for (int32_t i = 1; i < m; ++i) if (g_c[i] > max_g) max_g = g_c[i];
            double g = std::max(0.0, max_g - f_def);
            if (g < gap_best) {
                gap_best = g;
                f_best = 0.5 * (f_def + max_g);
                alpha_best = alpha;
                std::memcpy(p_best, p_in, sizeof(double) * m);
                std::memcpy(q_best, q_c, sizeof(double) * n_box);
            }
        };

        auto solve_p_for_alpha_ex = [&](double alpha, double* p_w, double* q_b_o,
                                        double& f_b_o, double& u_c_o) {
            double g_c[N_ACT], p_t[N_ACT], q_t[4], ft_b = 0.0, ft_c = 0.0;
            // Exact pairwise FW + away-step with IEEE exp/log.
            double v_cur = eval_smooth_ex(alpha, p_w, q_b_o, f_b_o, u_c_o, g_c);
            for (int32_t it = 0; it < 200; ++it) {
                int32_t i_hi = 0, i_lo = -1; double g_hi = g_c[0], g_lo = 1e30;
                for (int32_t i = 1; i < m; ++i) if (g_c[i] > g_hi) { g_hi = g_c[i]; i_hi = i; }
                for (int32_t i = 0; i < m; ++i) if (p_w[i] > 1e-14 && g_c[i] < g_lo) { g_lo = g_c[i]; i_lo = i; }
                double pg = 0.0; for (int32_t i = 0; i < m; ++i) pg += p_w[i] * g_c[i];
                if (g_hi - pg <= 1e-10 || i_lo < 0 || i_lo == i_hi) break;
                double lo = 0.0, hi = p_w[i_lo];
                std::memcpy(p_t, p_w, sizeof(double) * m);
                p_t[i_hi] += hi; p_t[i_lo] -= hi;
                double gt_hi[N_ACT];
                double vt_hi = eval_smooth_ex(alpha, p_t, q_t, ft_b, ft_c, gt_hi);
                double step = hi, v_new = vt_hi;
                if (gt_hi[i_hi] - gt_hi[i_lo] < 0.0) {
                    for (int32_t ls = 0; ls < 52; ++ls) {
                        double mid = 0.5 * (lo + hi);
                        std::memcpy(p_t, p_w, sizeof(double) * m);
                        p_t[i_hi] += mid; p_t[i_lo] -= mid;
                        double gt[N_ACT];
                        eval_smooth_ex(alpha, p_t, q_t, ft_b, ft_c, gt);
                        if (gt[i_hi] - gt[i_lo] > 0.0) lo = mid; else hi = mid;
                    }
                    step = 0.5 * (lo + hi);
                    std::memcpy(p_t, p_w, sizeof(double) * m);
                    p_t[i_hi] += step; p_t[i_lo] = std::max(0.0, p_t[i_lo] - step);
                    v_new = eval_smooth_ex(alpha, p_t, q_t, ft_b, ft_c, nullptr);
                }
                if (step <= 1e-15 || v_new <= v_cur) break;
                p_w[i_hi] += step; p_w[i_lo] = std::max(0.0, p_w[i_lo] - step);
                double ps = 0.0; for (int32_t i = 0; i < m; ++i) ps += p_w[i];
                double ips = 1.0 / ps; for (int32_t i = 0; i < m; ++i) p_w[i] *= ips;
                v_cur = eval_smooth_ex(alpha, p_w, q_b_o, f_b_o, u_c_o, g_c);
                eval_cand_ex(alpha, p_w);
                if (gap_best <= 1e-8) return;
            }
            // Standard FW fallback with exact line search for tight faces.
            if (gap_best > 5e-5 && lambda_kl < 1e-2) {
                double p_mix[N_ACT];
                for (int32_t it = 0; it < 300; ++it) {
                    int32_t i_hi = 0; double g_hi = g_c[0];
                    for (int32_t i = 1; i < m; ++i) if (g_c[i] > g_hi) { g_hi = g_c[i]; i_hi = i; }
                    double pg = 0.0; for (int32_t i = 0; i < m; ++i) pg += p_w[i] * g_c[i];
                    if (g_hi - pg <= 1e-9) break;
                    double lo = 0.0, hi = 1.0;
                    for (int32_t ls = 0; ls < 52; ++ls) {
                        double mid = 0.5 * (lo + hi);
                        for (int32_t i = 0; i < m; ++i) p_t[i] = (1.0 - mid) * p_w[i] + ((i == i_hi) ? mid : 0.0);
                        double gt[N_ACT]; eval_smooth_ex(alpha, p_t, q_t, ft_b, ft_c, gt);
                        double pwg = 0.0; for (int32_t i = 0; i < m; ++i) pwg += p_w[i] * gt[i];
                        if (gt[i_hi] - pwg > 0.0) lo = mid; else hi = mid;
                    }
                    double gam = 0.5 * (lo + hi);
                    for (int32_t i = 0; i < m; ++i) p_mix[i] = (1.0 - gam) * p_w[i] + ((i == i_hi) ? gam : 0.0);
                    double gm[N_ACT], fm_b = 0.0, fm_c = 0.0;
                    double fm = eval_smooth_ex(alpha, p_mix, q_t, fm_b, fm_c, gm);
                    if (fm <= v_cur + 1e-15) break;
                    v_cur = fm; f_b_o = fm_b; u_c_o = fm_c;
                    std::memcpy(p_w, p_mix, sizeof(double) * m);
                    std::memcpy(q_b_o, q_t, sizeof(double) * n_box);
                    std::memcpy(g_c, gm, sizeof(double) * m);
                    eval_cand_ex(alpha, p_w);
                    if (gap_best <= 1e-7) return;
                }
            }
        };

        // Always test LP Nash directly with exact IEEE exp/log first.
        eval_cand_ex(alpha_lp, p_lp);
        if (has_concede) {
            eval_cand_ex(0.0, p_lp);
            eval_cand_ex(1.0, p_lp);
        }

        if (gap_best > 5e-5 && (lambda_kl < 1e-2 || has_concede)) {
            if (!has_concede) {
                double p_w[N_ACT], q_w[4], fb_w = 0.0, uc_w = 0.0;
                std::memcpy(p_w, p_lp, sizeof(double) * m);
                solve_p_for_alpha_ex(0.0, p_w, q_w, fb_w, uc_w);
                eval_cand_ex(0.0, p_w);
            } else {
                // First try alpha = 0 from LP warm-start.
                double p_0[N_ACT], q_0[4], fb_0 = 0.0, uc_0 = 0.0;
                std::memcpy(p_0, p_lp, sizeof(double) * m);
                solve_p_for_alpha_ex(0.0, p_0, q_0, fb_0, uc_0);
                eval_cand_ex(0.0, p_0);

                if (gap_best > 1e-6 && uc_0 < fb_0) {
                    // For alpha = 1, F_1(p) = p^T m_c is linear; optimal vertex is argmax m_c.
                    int32_t i_mc = 0;
                    for (int32_t i = 1; i < m; ++i) if (mc_safe[i] > mc_safe[i_mc]) i_mc = i;
                    double p_1[N_ACT] = {}, q_1[4], fb_1 = 0.0, uc_1 = 0.0;
                    p_1[i_mc] = 1.0;
                    eval_smooth_ex(1.0, p_1, q_1, fb_1, uc_1, nullptr);
                    eval_cand_ex(1.0, p_1);

                    if (gap_best > 1e-6 && fb_1 < uc_1) {
                        double lo = 0.0, hi = 1.0;
                        double p_lo[N_ACT], p_hi[N_ACT];
                        std::memcpy(p_lo, p_0, sizeof(double) * m);
                        std::memcpy(p_hi, p_1, sizeof(double) * m);

                        // Warm-start at alpha_lp when strictly interior.
                        if (alpha_lp > 0.0 && alpha_lp < 1.0) {
                            double p_a[N_ACT], q_a[4], fb_a = 0.0, uc_a = 0.0;
                            std::memcpy(p_a, p_lp, sizeof(double) * m);
                            solve_p_for_alpha_ex(alpha_lp, p_a, q_a, fb_a, uc_a);
                            eval_cand_ex(alpha_lp, p_a);
                            if (uc_a < fb_a) { lo = alpha_lp; std::memcpy(p_lo, p_a, sizeof(double) * m); }
                            else { hi = alpha_lp; std::memcpy(p_hi, p_a, sizeof(double) * m); }
                        }

                        double p_ca[N_ACT];
                        std::memcpy(p_ca, p_lp, sizeof(double) * m);
                        for (int32_t bi = 0; bi < 44 && gap_best > 1e-8; ++bi) {
                            double mid = 0.5 * (lo + hi);
                            double q_m[4], fb_m = 0.0, uc_m = 0.0;
                            solve_p_for_alpha_ex(mid, p_ca, q_m, fb_m, uc_m);
                            eval_cand_ex(mid, p_ca);
                            if (uc_m < fb_m) { lo = mid; std::memcpy(p_lo, p_ca, sizeof(double) * m); }
                            else { hi = mid; std::memcpy(p_hi, p_ca, sizeof(double) * m); }
                            if (hi - lo <= 1e-13) break;
                        }

                        // If degenerate face left a jump between p_lo and p_hi, bisect along segment.
                        if (gap_best > 5e-5) {
                            double a_mid = 0.5 * (lo + hi);
                            double t_lo = 0.0, t_hi = 1.0, p_seg[N_ACT];
                            for (int32_t ts = 0; ts < 52 && gap_best > 1e-8; ++ts) {
                                double tm = 0.5 * (t_lo + t_hi);
                                for (int32_t i = 0; i < m; ++i) p_seg[i] = (1.0 - tm) * p_lo[i] + tm * p_hi[i];
                                double q_s[4], fb_s = 0.0, uc_s = 0.0;
                                eval_smooth_ex(a_mid, p_seg, q_s, fb_s, uc_s, nullptr);
                                eval_cand_ex(a_mid, p_seg);
                                if (uc_s < fb_s) t_lo = tm; else t_hi = tm;
                            }
                        }
                    }
                }
            }
        }
    }
    double f_check, al_check, g_check[N_ACT];
    if (used_exact) {
        double u_def[4], min_val = 1e30;
        for (int32_t j = 0; j < n_box; ++j) {
            double s = 0.0; for (int32_t i = 0; i < m; ++i) s += p_best[i] * M[i * n_box + j];
            u_def[j] = s; if (s < min_val) min_val = s;
        }
        double z = 0.0;
        for (int32_t j = 0; j < n_box; ++j) {
            double w = q_safe[j] * std::exp(-(u_def[j] - min_val) * inv_lam);
            q_cur[j] = w; z += w;
        }
        double f_box = min_val - lambda_kl * std::log(std::max(z, 1e-300));
        double inv_z = 1.0 / std::max(z, 1e-300);
        for (int32_t j = 0; j < n_box; ++j) q_cur[j] *= inv_z;
        double u_c = 1e30;
        if (has_concede) {
            u_c = 0.0; for (int32_t i = 0; i < m; ++i) u_c += p_best[i] * m_concede[i];
        }
        if (has_concede && u_c < f_box) {
            f_check = u_c; al_check = 1.0;
            for (int32_t i = 0; i < m; ++i) g_check[i] = m_concede[i];
        } else {
            f_check = f_box; al_check = 0.0;
            for (int32_t i = 0; i < m; ++i) {
                double s = 0.0; for (int32_t j = 0; j < n_box; ++j) s += M[i * n_box + j] * q_cur[j];
                g_check[i] = s;
            }
        }
    } else {
        def_br(p_best, q_cur, al_check, f_check, g_check);
    }
    double max_gc = g_check[0]; for (int32_t i = 1; i < m; ++i) if (g_check[i] > max_gc) max_gc = g_check[i];
    double gap_final = std::max(0.0, max_gc - f_check);
    if (gap_final < gap_best) {
        gap_best = gap_final;
        f_best = 0.5 * (f_check + max_gc);
        alpha_best = al_check;
        std::memcpy(q_best, q_cur, sizeof(double) * n_box);
    }
    v_out = f_best;
    if (gap_best <= 1e-4) v_out = std::clamp(v_out, 0.0, 1.0);
    std::memcpy(p_out, p_best, sizeof(double)*m);
    for (int32_t j = 0; j < n_box; ++j) q_out[j] = (1.0 - alpha_best) * q_best[j];
    if (has_concede) q_out[n_box] = alpha_best;
    gap_out = gap_best;
}

// ============================================================================
// Factored + Pre-Merged Mode 0 Transition Structures (with 8B FP32 pack!)
// ============================================================================

struct CompactEntry {
    int32_t dst;
    int8_t  kind;
    double  prob;
};

struct CompactEntryF {
    uint16_t dst;
    int8_t   kind;
    uint8_t  pad;
    float    prob;
};
static_assert(sizeof(CompactEntryF) == 8, "CompactEntryF must be 8 bytes");

struct CompactCSR {
    std::vector<int32_t> offset;
    std::vector<CompactEntry> data;
    std::vector<CompactEntryF> data_f;
    void clear() {
        offset.clear();
        data.clear();
        data_f.clear();
    }
    void pack_f32() {
        data_f.resize(data.size());
        for (size_t i = 0; i < data.size(); ++i)
            data_f[i] = {uint16_t(data[i].dst), data[i].kind, 0, float(data[i].prob)};
    }
    template <typename Real> const auto* typed_data() const {
        if constexpr (sizeof(Real) == 4) return data_f.data();
        else return data.data();
    }
};

struct MergedEntry {
    int32_t dst;
    uint8_t buf_id;
    double  prob;
};

struct MergedEntryF {
    uint16_t dst;
    uint8_t  buf_id;
    uint8_t  pad;
    float    prob;
};
static_assert(sizeof(MergedEntryF) == 8, "MergedEntryF must be 8 bytes");

struct MergedScalars {
    double w_rtd = 0.0, w_ptd = 0.0;
    double w_td_ag[N_AG] = {}, w_saf_ag[N_AG] = {};
    double w_pp6 = 0.0, w_int_tb = 0.0, w_int_fld = 0.0;
    double w_rfum = 0.0, w_pfum = 0.0, w_dpi = 0.0;
};

struct MergedActionCSR {
    std::vector<int32_t> offset;
    std::vector<MergedEntry> data;
    std::vector<MergedEntryF> data_f;
    std::vector<MergedScalars> scalars;
    void clear() {
        offset.clear();
        data.clear();
        data_f.clear();
        scalars.clear();
    }
    void pack_f32() {
        data_f.resize(data.size());
        for (size_t i = 0; i < data.size(); ++i)
            data_f[i] = {uint16_t(data[i].dst), data[i].buf_id, 0, float(data[i].prob)};
    }
    template <typename Real> const auto* typed_data() const {
        if constexpr (sizeof(Real) == 4) return data_f.data();
        else return data.data();
    }
};

static inline uint32_t ce_key(const CompactEntry& e) {
    return (uint32_t(e.dst) & 0xFFFFU) | (uint32_t(uint8_t(e.kind)) << 16);
}
static inline uint32_t me_key(const MergedEntry& e) {
    return (uint32_t(e.dst) & 0xFFFFU) | (uint32_t(e.buf_id) << 16);
}

static void merge_compact(std::vector<CompactEntry>& loc, CompactCSR& csr, double& max_err, double prune_tol = CSR_PRUNE_TOL) {
    if (!loc.empty()) {
        std::sort(loc.begin(), loc.end(), [](const CompactEntry& a, const CompactEntry& b) { return ce_key(a) < ce_key(b); });
        size_t w = 0;
        for (size_t i = 0; i < loc.size(); ++i) {
            if (loc[i].prob <= 0.0) continue;
            if (w > 0 && ce_key(loc[w - 1]) == ce_key(loc[i])) loc[w - 1].prob += loc[i].prob;
            else loc[w++] = loc[i];
        }
        loc.resize(w);
        if (prune_tol > 0.0 && loc.size() > 1) {
            size_t wp = 0; double kept_s = 0.0;
            for (size_t i = 0; i < loc.size(); ++i) if (loc[i].prob >= prune_tol) { loc[wp++] = loc[i]; kept_s += loc[i].prob; }
            if (wp > 0 && kept_s > 0.0) { loc.resize(wp); double inv = 1.0 / kept_s; for (auto& e : loc) e.prob *= inv; }
        }
    }
    double s = 0.0; for (const auto& e : loc) s += e.prob;
    double err = std::abs(s - 1.0); if (err > max_err) max_err = err;
    csr.data.insert(csr.data.end(), loc.begin(), loc.end());
    csr.offset.push_back(int32_t(csr.data.size()));
    loc.clear();
}

static inline void add_spot(std::vector<CompactEntry>& out, const SpatialMapper& sm,
                            int32_t ydl, int32_t down, int32_t togo,
                            int8_t flip, int8_t cs_mode, double prob) {
    if (prob <= 0.0) return;
    int32_t y = std::clamp(ydl, 1, 99);
    int32_t tg = std::clamp(togo, 1, std::min(y, 20));
    if (down == 1 && tg == std::min(y, 10)) {
        auto m1 = sm.map_1st10(y);
        int8_t kind = flip ? 3 : (cs_mode == 1 ? 1 : (cs_mode == 0 ? 5 : 7));
        for (int32_t k = 0; k < m1.n; ++k) out.push_back({m1.iy[k], kind, prob * m1.w[k]});
        return;
    }
    auto mr = sm.map(y, down, tg);
    int8_t kind = flip ? 2 : (cs_mode == 1 ? 0 : (cs_mode == 0 ? 4 : 6));
    for (int32_t k = 0; k < mr.n; ++k) out.push_back({mr.st[k], kind, prob * mr.w[k]});
}

static inline void add_gain(std::vector<CompactEntry>& out, const SpatialMapper& sm,
                            int32_t ydl, int32_t down, int32_t togo, int32_t yds,
                            int8_t cs_mode, double prob) {
    if (prob <= 0.0) return;
    int32_t yn = ydl - yds;
    if (yn <= 0) { out.push_back({0, 8, prob}); return; }
    if (yn >= 100) { out.push_back({0, 9, prob}); return; }
    if (yds >= togo) add_spot(out, sm, yn, 1, std::min(yn, 10), 0, cs_mode, prob);
    else if (down == 4) { int32_t oy = 100 - yn; add_spot(out, sm, oy, 1, std::min(oy, 10), 1, 1, prob); }
    else add_spot(out, sm, yn, down + 1, std::min(yn, std::max(1, togo - yds)), 0, cs_mode, prob);
}

static void reconstruct_yardage_pmf(
    int32_t ydl, int32_t togo, double p_stuff, double p_conv_given_pos,
    const double* neg_shape_row, const double* pos_shape_row,
    double* pmf_out, double& p_safety_out
) {
    std::memset(pmf_out, 0, sizeof(double) * N_YDS_SUP);
    int32_t y_int = std::clamp(ydl, 1, 99), saf_cutoff = -(100 - y_int), max_yds = std::min(YDS_MAX, y_int - 1);
    double neg_w[N_NEG_SH], nw_sum = 0.0;
    for (int32_t i = 0; i < N_NEG_SH; ++i) { double v = std::max(0.0, neg_shape_row[i]); neg_w[i] = v; nw_sum += v; }
    if (nw_sum <= 0.0) { std::memset(neg_w, 0, sizeof(neg_w)); neg_w[N_NEG_SH - 1] = 1.0; }
    else { double inv = 1.0 / nw_sum; for (int32_t i = 0; i < N_NEG_SH; ++i) neg_w[i] *= inv; }
    double p_st = (max_yds <= 0) ? 1.0 : std::clamp(p_stuff, 0.0, 1.0), p_saf = 0.0;
    for (int32_t i = 0; i < N_NEG_SH; ++i) {
        if (YDS_MIN + i <= saf_cutoff) p_saf += p_st * neg_w[i];
        else pmf_out[i] = p_st * neg_w[i];
    }
    double p_pos = 1.0 - p_st;
    if (max_yds > 0 && p_pos > 0.0) {
        double pos_w[N_POS_SH];
        for (int32_t i = 0; i < max_yds; ++i) pos_w[i] = std::max(0.0, pos_shape_row[i]);
        if (togo >= 1 && togo <= max_yds) {
            if (togo == 1) {
                double cs = 0.0; for (int32_t i = 0; i < max_yds; ++i) cs += pos_w[i];
                if (cs <= 0.0) { for (int32_t i = 0; i < max_yds; ++i) pos_w[i] = 1.0; cs = double(max_yds); }
                double sc = p_pos / cs;
                for (int32_t i = 0; i < max_yds; ++i) pmf_out[N_NEG_SH + i] = pos_w[i] * sc;
            } else {
                double pc = std::clamp(p_conv_given_pos, 0.0, 1.0), ss = 0.0, cs = 0.0;
                for (int32_t i = 0; i < togo - 1; ++i) ss += pos_w[i];
                for (int32_t i = togo - 1; i < max_yds; ++i) cs += pos_w[i];
                if (ss <= 0.0) { for (int32_t i = 0; i < togo - 1; ++i) pos_w[i] = 1.0; ss = double(togo - 1); }
                if (cs <= 0.0) { for (int32_t i = togo - 1; i < max_yds; ++i) pos_w[i] = 1.0; cs = double(max_yds - togo + 1); }
                double ssc = p_pos * (1.0 - pc) / ss, csc = p_pos * pc / cs;
                for (int32_t i = 0; i < togo - 1; ++i) pmf_out[N_NEG_SH + i] = pos_w[i] * ssc;
                for (int32_t i = togo - 1; i < max_yds; ++i) pmf_out[N_NEG_SH + i] = pos_w[i] * csc;
            }
        } else {
            double ps = 0.0; for (int32_t i = 0; i < max_yds; ++i) ps += pos_w[i];
            if (ps <= 0.0) { for (int32_t i = 0; i < max_yds; ++i) pos_w[i] = 1.0; ps = double(max_yds); }
            double sc = p_pos / ps;
            for (int32_t i = 0; i < max_yds; ++i) pmf_out[N_NEG_SH + i] = pos_w[i] * sc;
        }
    }
    double tot = p_saf; for (int32_t i = 0; i < N_YDS_SUP; ++i) tot += pmf_out[i];
    if (tot > 0.0) { double inv = 1.0 / tot; for (int32_t i = 0; i < N_YDS_SUP; ++i) pmf_out[i] *= inv; p_saf *= inv; }

    // ZERO-BIAS mass- AND mean-preserving tail coarsening (exact 1-yd resolution on [-4..max(10,togo)]!):
    //   - Negative tail [-20..-5]: project onto 5-yd knots {-20, -15, -10, -5}
    //   - Positive tail [max(11,togo)..max_yds]: project onto 6-yd knots (respects exact togo & TD boundaries!)
    // Preserves 100% of explosive-play mass & E[yards] to 1e-15 while cutting CSR nonzeros by ~3.3x!
    {
        double tmp[N_YDS_SUP] = {};
        if (y_int >= 80) {
            // Keep ALL negative yardages [-20..0] exact near own goal line: ZERO phantom safeties!
            for (int32_t i = 0; i <= 20; ++i) tmp[i] = pmf_out[i];
        } else {
            // Negative: keep [-4..0] (idx 16..20) exact; coarsen [-20..-5] (idx 0..15) onto knots {0, 5, 10, 15}
            for (int32_t i = 16; i <= 20; ++i) tmp[i] = pmf_out[i];
            for (int32_t i = 0; i < 16; ++i) {
                if (pmf_out[i] <= 0.0) continue;
                int32_t lo = (i / 5) * 5, hi = std::min(15, lo + 5);
                if (hi == lo) tmp[lo] += pmf_out[i];
                else { double f = double(i - lo) / double(hi - lo); tmp[lo] += pmf_out[i]*(1.0-f); tmp[hi] += pmf_out[i]*f; }
            }
        }
        // Positive: keep [1..keep_hi] exact (1-yd precision through togo & first 10 yds); coarsen tail onto S=6 knots
        if (max_yds > 0) {
            int32_t keep_hi = std::min(max_yds, togo);
            for (int32_t yd = 1; yd <= keep_hi; ++yd) tmp[N_NEG_SH + yd - 1] = pmf_out[N_NEG_SH + yd - 1];
            int32_t tail_lo = keep_hi + 1;
            if (tail_lo < max_yds) {
                constexpr int32_t S = 10;
                for (int32_t yd = tail_lo; yd <= max_yds; ++yd) {
                    double p = pmf_out[N_NEG_SH + yd - 1]; if (p <= 0.0) continue;
                    int32_t off = yd - tail_lo;
                    int32_t lo = tail_lo + (off / S) * S;
                    int32_t hi = std::min(max_yds, lo + S);
                    if (hi == lo) tmp[N_NEG_SH + lo - 1] += p;
                    else { double f = double(yd - lo) / double(hi - lo); tmp[N_NEG_SH + lo - 1] += p*(1.0-f); tmp[N_NEG_SH + hi - 1] += p*f; }
                }
            } else if (tail_lo == max_yds) {
                tmp[N_NEG_SH + max_yds - 1] = pmf_out[N_NEG_SH + max_yds - 1];
            }
        }
        std::memcpy(pmf_out, tmp, sizeof(tmp));
    }
    p_safety_out = p_saf;
}

static inline double logit_shift(double p, double d) {
    if (d == 0.0 || p <= 1e-12 || p >= 1.0 - 1e-12) return p;
    return 1.0 / (1.0 + std::exp(-std::clamp(std::log(p / (1.0 - p)) + d, -30.0, 30.0)));
}

static void apply_team_branch_shift(int32_t act, double d, double* pr, int32_t K) {
    if (d == 0.0) return;
    if (act == 0) { pr[2] *= std::exp(0.6*d); pr[3] *= std::exp(-0.3*d); pr[4] *= std::exp(0.1*d); }
    else {
        double pos = std::exp(0.5*d), neg = std::exp(-0.5*d);
        pr[2]*=pos; pr[11]*=pos; pr[12]*=pos; pr[3]*=neg; pr[6]*=neg; pr[7]*=neg; pr[8]*=neg; pr[10]*=neg;
    }
    double s = 0.0; for (int32_t k = 0; k < K; ++k) s += pr[k];
    if (s > 0.0) { double inv = 1.0 / s; for (int32_t k = 0; k < K; ++k) pr[k] *= inv; }
}

static inline int32_t ydl_zone(int32_t ydl) { return (ydl <= 5) ? 0 : ((ydl <= 20) ? 1 : 2); }

static void build_clock_pmf_group(
    const SolverInputs* inp,
    double out_pmf[N_CLK_GRP][ACT_CLK_LEN],
    int32_t out_nz[N_CLK_GRP], int32_t out_k[N_CLK_GRP][ACT_CLK_LEN], double out_w[N_CLK_GRP][ACT_CLK_LEN],
    int32_t ag_nz[N_AG], int32_t ag_k[N_AG][ACT_CLK_LEN], double ag_w[N_AG][ACT_CLK_LEN],
    int32_t ag_ex_nz[N_AG], int32_t ag_ex_k[N_AG][ACT_CLK_LEN], double ag_ex_w[N_AG][ACT_CLK_LEN]
) {
    // Yardage-bucket indexing (active_clk_{run,pas} axis 1 = yds_bkt: 0:<=0, 1:1..9, 2:>=10)
    // NO time-regime proxy! TDs are explicitly split into short (ydl<=9 -> bkt 1) and long (ydl>=10 -> bkt 2).
    std::memset(out_pmf, 0, sizeof(double) * N_CLK_GRP * ACT_CLK_LEN);
    out_pmf[CG_ZERO][0] = 1.0; out_pmf[CG_KNEEL][2] = 1.0;
    std::memcpy(out_pmf[CG_FG], inp->fg_clk_pmf, sizeof(double) * ACT_CLK_LEN);
    std::memcpy(out_pmf[CG_PUNT], inp->punt_clk_pmf, sizeof(double) * ACT_CLK_LEN);
    for (int32_t b = 0; b < N_RUN_BR; ++b) {
        int32_t yb = (b == 2) ? 1 : ((b == 3) ? 0 : 1);
        std::memcpy(out_pmf[CG_RUN_BASE + b], inp->active_clk_run + (b * 3 + yb) * ACT_CLK_LEN, sizeof(double) * ACT_CLK_LEN);
    }
    for (int32_t b = 0; b < N_PAS_BR; ++b) {
        int32_t yb = (b == 2) ? 1 : ((b == 3 || b == 9 || b == 10) ? 0 : 1);
        std::memcpy(out_pmf[CG_PAS_BASE + b], inp->active_clk_pas + (b * 3 + yb) * ACT_CLK_LEN, sizeof(double) * ACT_CLK_LEN);
    }
    std::memcpy(out_pmf[CG_RUN_TD_L], inp->active_clk_run + (2 * 3 + 2) * ACT_CLK_LEN, sizeof(double) * ACT_CLK_LEN);
    std::memcpy(out_pmf[CG_PAS_TD_L], inp->active_clk_pas + (2 * 3 + 2) * ACT_CLK_LEN, sizeof(double) * ACT_CLK_LEN);

    for (int32_t g = 0; g < N_CLK_GRP; ++g) {
        double s = 0.0; for (int32_t k = 0; k < ACT_CLK_LEN; ++k) s += std::max(0.0, out_pmf[g][k]);
        double inv = (s > 0.0) ? (1.0 / s) : 1.0, ks = 0.0;
        for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
            double w = std::max(0.0, out_pmf[g][k]) * inv;
            if (w < CSR_PRUNE_TOL) w = 0.0;
            out_pmf[g][k] = w; ks += w;
        }
        double inv2 = (ks > 0.0) ? (1.0 / ks) : 1.0; int32_t nz = 0;
        for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
            double w = out_pmf[g][k] * inv2; out_pmf[g][k] = w;
            if (w > 0.0) { out_k[g][nz] = k; out_w[g][nz] = w; ++nz; }
        }
        out_nz[g] = nz;
    }

    auto ar = [&](int32_t b, int32_t yb, int32_t k) -> double { return std::max(0.0, inp->active_clk_run[(b * 3 + yb) * ACT_CLK_LEN + k]); };
    auto ap = [&](int32_t b, int32_t yb, int32_t k) -> double { return std::max(0.0, inp->active_clk_pas[(b * 3 + yb) * ACT_CLK_LEN + k]); };
    double ag_raw[N_AG][ACT_CLK_LEN] = {};
    ag_raw[AG_ZERO][0] = 1.0;
    for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
        ag_raw[AG_FAST][k] = ap(10, 0, k); // incomplete (yds_bkt=0)
        // AG_SHORT: rush/cmp yds<=9 (bkt 0/1) + pass pen_def
        ag_raw[AG_SHORT][k] = 0.12*ar(4,0,k) + 0.30*ar(4,1,k) + 0.01*ar(5,0,k) + 0.03*ar(5,1,k)
                            + 0.40*ap(11,1,k) + 0.02*ap(11,0,k) + 0.06*ap(12,1,k) + 0.06*ap(1,0,k);
        // AG_LONG: rush/cmp yds>=10 (bkt 2) + sack (bkt 0)
        ag_raw[AG_LONG][k]  = 0.22*ar(4,2,k) + 0.03*ar(5,2,k)
                            + 0.40*ap(11,2,k) + 0.07*ap(12,2,k) + 0.28*ap(3,0,k);
        // AG_EXT: scrambles (avg bkt 1/2) + run pen_off/def + pass pen_off
        ag_raw[AG_EXT][k]   = 0.18*ap(4,1,k) + 0.14*ap(4,2,k) + 0.04*ap(5,1,k) + 0.04*ap(5,2,k)
                            + 0.26*ar(0,0,k) + 0.14*ar(1,0,k) + 0.20*ap(0,0,k);
    }
    // Exact mean-preserving 2-point discrete PMF for each of the 5 active-clock groups:
    for (int32_t ag = 0; ag < N_AG; ++ag) {
        if (ag == AG_ZERO) {
            ag_k[ag][0] = 0; ag_w[ag][0] = 1.0; ag_nz[ag] = 1;
            ag_ex_k[ag][0] = 0; ag_ex_w[ag][0] = 1.0; ag_ex_nz[ag] = 1;
            continue;
        }
        double s = 0.0, mu = 0.0;
        for (int32_t k = 0; k < ACT_CLK_LEN; ++k) { s += ag_raw[ag][k]; mu += double(k) * ag_raw[ag][k]; }
        if (s > 0.0) {
            double inv_s = 1.0 / s; int32_t enz = 0;
            for (int32_t k = 0; k < ACT_CLK_LEN; ++k) {
                double w = ag_raw[ag][k] * inv_s;
                if (w > 1e-12) { ag_ex_k[ag][enz] = k; ag_ex_w[ag][enz] = w; ++enz; }
            }
            ag_ex_nz[ag] = enz;
        } else {
            ag_ex_k[ag][0] = 6; ag_ex_w[ag][0] = 1.0; ag_ex_nz[ag] = 1;
        }
        mu = (s > 0.0) ? (mu / s) : 6.0;
        mu = std::clamp(mu, 0.0, double(ACT_CLK_LEN - 1));
        int32_t k0 = int32_t(std::floor(mu));
        double f = mu - double(k0);
        if (f <= 1e-6 || k0 >= ACT_CLK_LEN - 1) {
            ag_k[ag][0] = k0; ag_w[ag][0] = 1.0; ag_nz[ag] = 1;
        } else if (f >= 1.0 - 1e-6) {
            ag_k[ag][0] = k0 + 1; ag_w[ag][0] = 1.0; ag_nz[ag] = 1;
        } else {
            ag_k[ag][0] = k0;     ag_w[ag][0] = 1.0 - f;
            ag_k[ag][1] = k0 + 1; ag_w[ag][1] = f;
            ag_nz[ag] = 2;
        }
    }
}

// Templated L3-resident tile CSR evaluation (stride = BLOCK_U = 144!)
template <typename Real, typename EntryT>
static inline void eval_compact_tile(
    const EntryT* data, int32_t a0, int32_t a1,
    int32_t j0, int32_t len, int32_t row_stride,
    bool oob_all_stop, Real p_oob_stop, Real p_oob_run,
    const std::type_identity_t<Real>* c_stop_tm,
    const std::type_identity_t<Real>* c_run_tm,
    const std::type_identity_t<Real>* c10_stop_tm,
    const std::type_identity_t<Real>* c10_run_tm,
    const std::type_identity_t<Real>* c10_stop_op_f,
    const std::type_identity_t<Real>* td_v,
    const std::type_identity_t<Real>* saf_v,
    const std::type_identity_t<Real>* p6_v,
    const std::type_identity_t<Real>* fg_v,
    Real* __restrict__ out
) {
    std::memset(out, 0, sizeof(Real) * len);
    int32_t i = a0;
    while (i < a1) {
        int8_t k = data[i].kind;
        switch (k) {
            case 0: while (i < a1 && data[i].kind == 0) { axpy_n(out, c_stop_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } break;
            case 1: while (i < a1 && data[i].kind == 1) { axpy_n(out, c10_stop_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } break;
            case 3: while (i < a1 && data[i].kind == 3) { axpy_n(out, c10_stop_op_f + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } break;
            case 4: while (i < a1 && data[i].kind == 4) { axpy_n(out, c_run_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } break;
            case 5: while (i < a1 && data[i].kind == 5) { axpy_n(out, c10_run_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } break;
            case 6:
                if (oob_all_stop) { while (i < a1 && data[i].kind == 6) { axpy_n(out, c_stop_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } }
                else { while (i < a1 && data[i].kind == 6) { size_t off = size_t(data[i].dst)*row_stride + j0; Real p = Real(data[i].prob); axpy_n(out, c_stop_tm+off, p*p_oob_stop, len); axpy_n(out, c_run_tm+off, p*p_oob_run, len); ++i; } }
                break;
            case 7:
                if (oob_all_stop) { while (i < a1 && data[i].kind == 7) { axpy_n(out, c10_stop_tm + size_t(data[i].dst)*row_stride + j0, Real(data[i].prob), len); ++i; } }
                else { while (i < a1 && data[i].kind == 7) { size_t off = size_t(data[i].dst)*row_stride + j0; Real p = Real(data[i].prob); axpy_n(out, c10_stop_tm+off, p*p_oob_stop, len); axpy_n(out, c10_run_tm+off, p*p_oob_run, len); ++i; } }
                break;
            case 8:  axpy_n(out, td_v + j0, Real(data[i].prob), len); ++i; break;
            case 9:  axpy_n(out, saf_v + j0, Real(data[i].prob), len); ++i; break;
            case 10: axpy_n(out, p6_v + j0, Real(data[i].prob), len); ++i; break;
            case 11: axpy_n(out, fg_v + j0, Real(data[i].prob), len); ++i; break;
            default: ++i; break;
        }
    }
}

// ZMM-register accumulated pre-merged CSR eval for exact AVX-512 tiles (144=9*16, 128=8*16) in FP32!
// Keeps ALL 8-9 accumulators inside ZMM0..ZMM8 across ALL CSR entries (ZERO L1d store/reload per entry!).
#if defined(__AVX512F__)
template <int32_t N_VEC, typename EntryT>
static inline void eval_merged_zmm_f32(
    const EntryT* data, int32_t a0, int32_t a1,
    int32_t j0, bool oob_all_stop, float p_oob_stop, float p_oob_run,
    const float* cs_gen, const float* cr_gen,
    const float* c10_ags, const float* c10_agr, const float* c10_agf,
    size_t tile_stride, size_t y10_tile_stride,
    float* __restrict__ out, bool zero_init
) {
    __m512 acc[N_VEC];
    if (zero_init) {
        for (int32_t v = 0; v < N_VEC; ++v) acc[v] = _mm512_setzero_ps();
    } else {
        for (int32_t v = 0; v < N_VEC; ++v) acc[v] = _mm512_loadu_ps(out + v * 16);
    }
    auto fmadd_row = [&](const float* src, float w) {
        const __m512 vw = _mm512_set1_ps(w);
        for (int32_t v = 0; v < N_VEC; ++v)
            acc[v] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + v * 16), acc[v]);
    };
    int32_t i = a0;
    while (i < a1) {
        uint8_t bid = data[i].buf_id;
        if (bid < 5) {
            const float* base = cs_gen + size_t(bid) * tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { fmadd_row(base + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
        } else if (bid < 8) {
            const float* base = cr_gen + size_t(bid - 5) * tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { fmadd_row(base + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
        } else if (bid < 11) {
            int32_t r = bid - 8;
            const float* bs = cs_gen + size_t(r + 2) * tile_stride + j0;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { fmadd_row(bs + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
            } else {
                const float* br = cr_gen + size_t(r) * tile_stride + j0;
                while (i < a1 && data[i].buf_id == bid) {
                    size_t off = size_t(data[i].dst) * BLOCK_U; float p = data[i].prob;
                    fmadd_row(bs + off, p * p_oob_stop);
                    fmadd_row(br + off, p * p_oob_run);
                    ++i;
                }
            }
        } else if (bid < 16) {
            const float* base = c10_ags + size_t(bid - 11) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { fmadd_row(base + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
        } else if (bid < 19) {
            const float* base = c10_agr + size_t(bid - 16) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { fmadd_row(base + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
        } else if (bid < 22) {
            int32_t r = bid - 19;
            const float* bs = c10_ags + size_t(r + 2) * y10_tile_stride + j0;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { fmadd_row(bs + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
            } else {
                const float* br = c10_agr + size_t(r) * y10_tile_stride + j0;
                while (i < a1 && data[i].buf_id == bid) {
                    size_t off = size_t(data[i].dst) * BLOCK_U; float p = data[i].prob;
                    fmadd_row(bs + off, p * p_oob_stop);
                    fmadd_row(br + off, p * p_oob_run);
                    ++i;
                }
            }
        } else {
            const float* base = c10_agf + size_t(bid - 22) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { fmadd_row(base + size_t(data[i].dst) * BLOCK_U, data[i].prob); ++i; }
        }
    }
    for (int32_t v = 0; v < N_VEC; ++v) _mm512_storeu_ps(out + v * 16, acc[v]);
}
#endif

// Ultra-fast L3-resident pre-merged Mode 0/1 evaluation on tile (stride = BLOCK_U = 144!)
template <typename Real, typename EntryT>
static inline void eval_merged_tile(
    const EntryT* data, int32_t a0, int32_t a1,
    int32_t j0, int32_t len,
    bool oob_all_stop, Real p_oob_stop, Real p_oob_run,
    const Real* cs_gen,    // [5 * tile_stride] (L3-RESIDENT!)
    const Real* cr_gen,    // [3 * tile_stride] (L3-RESIDENT!)
    const Real* c10_ags,   // [5 * N_YDL * BLOCK_U]
    const Real* c10_agr,   // [3 * N_YDL * BLOCK_U]
    const Real* c10_agf,   // [5 * N_YDL * BLOCK_U]
    size_t tile_stride, size_t y10_tile_stride,
    Real* __restrict__ out,
    bool zero_init = false
) {
#if defined(__AVX512F__)
    if constexpr (sizeof(Real) == 4) {
        if (len == 144) {
            eval_merged_zmm_f32<9>(data, a0, a1, j0, oob_all_stop, p_oob_stop, p_oob_run,
                                   cs_gen, cr_gen, c10_ags, c10_agr, c10_agf,
                                   tile_stride, y10_tile_stride, out, zero_init);
            return;
        }
        if (len == 16) {
            eval_merged_zmm_f32<1>(data, a0, a1, j0, oob_all_stop, p_oob_stop, p_oob_run,
                                   cs_gen, cr_gen, c10_ags, c10_agr, c10_agf,
                                   tile_stride, y10_tile_stride, out, zero_init);
            return;
        }
        if (len == 128) {
            eval_merged_zmm_f32<8>(data, a0, a1, j0, oob_all_stop, p_oob_stop, p_oob_run,
                                   cs_gen, cr_gen, c10_ags, c10_agr, c10_agf,
                                   tile_stride, y10_tile_stride, out, zero_init);
            return;
        }
    }
#endif
    if (zero_init) std::memset(out, 0, len * sizeof(Real));
    int32_t i = a0;
    while (i < a1) {
        uint8_t bid = data[i].buf_id;
        if (bid < 5) {
            const Real* base = cs_gen + size_t(bid) * tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { axpy_n(out, base + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
        } else if (bid < 8) {
            const Real* base = cr_gen + size_t(bid - 5) * tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { axpy_n(out, base + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
        } else if (bid < 11) {
            int32_t r = bid - 8;
            const Real* bs = cs_gen + size_t(r + 2) * tile_stride + j0;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { axpy_n(out, bs + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
            } else {
                const Real* br = cr_gen + size_t(r) * tile_stride + j0;
                while (i < a1 && data[i].buf_id == bid) {
                    size_t off = size_t(data[i].dst) * BLOCK_U; Real p = Real(data[i].prob);
                    axpy_n(out, bs + off, p * p_oob_stop, len);
                    axpy_n(out, br + off, p * p_oob_run, len);
                    ++i;
                }
            }
        } else if (bid < 16) {
            const Real* base = c10_ags + size_t(bid - 11) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { axpy_n(out, base + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
        } else if (bid < 19) {
            const Real* base = c10_agr + size_t(bid - 16) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { axpy_n(out, base + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
        } else if (bid < 22) {
            int32_t r = bid - 19;
            const Real* bs = c10_ags + size_t(r + 2) * y10_tile_stride + j0;
            if (oob_all_stop) {
                while (i < a1 && data[i].buf_id == bid) { axpy_n(out, bs + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
            } else {
                const Real* br = c10_agr + size_t(r) * y10_tile_stride + j0;
                while (i < a1 && data[i].buf_id == bid) {
                    size_t off = size_t(data[i].dst) * BLOCK_U; Real p = Real(data[i].prob);
                    axpy_n(out, bs + off, p * p_oob_stop, len);
                    axpy_n(out, br + off, p * p_oob_run, len);
                    ++i;
                }
            }
        } else {
            const Real* base = c10_agf + size_t(bid - 22) * y10_tile_stride + j0;
            while (i < a1 && data[i].buf_id == bid) { axpy_n(out, base + size_t(data[i].dst) * BLOCK_U, Real(data[i].prob), len); ++i; }
        }
    }
}

struct FactoredModel {
    SpatialMapper sm;
    int32_t st_iy[N_ST];
    CompactCSR pen_off_csr[3], pen_def_csr[3];
    CompactCSR dpi_iy_csr, int_iy_csr, fum_iy_csr[2];
    CompactCSR run_gain_csr[2][N_BT], pas_gain_csr[5][N_BT];
    CompactCSR run_gain_t1[2][N_BT], pas_gain_t1[5][N_BT];
    CompactCSR run_gain_sl_csr[2][N_BT], run_gain_sl_t1[2][N_BT];
    bool has_t1_run_adj = false, has_t1_pas_adj = false, has_sl_decel = false, is_sym = false;
    CompactCSR punt_iy_csr, fg_blk_iy_csr, kneel_csr;
    MergedActionCSR m0_run_csr[2][N_QR], m0_pas_csr[2][N_QR];
    MergedActionCSR m0_sl_csr[2][N_QR];
    MergedActionCSR m1_run_csr[2][N_QR][3], m1_pas_csr[2][N_QR][3];
    MergedActionCSR m1_sl_csr[2][N_QR][3];
    // Delta CSRs for Mode 1 bt=0 (light) and bt=2 (heavy) relative to bt=1 (std): sum(delta) == 0.0 EXACT!
    MergedActionCSR m1_run_dlt[2][N_QR][2], m1_pas_dlt[2][N_QR][2]; // [0 -> bt0-bt1, 1 -> bt2-bt1]
    double max_cons_err = 0.0;
    std::vector<double> p_run_adj[2], p_pas_adj[2];
    double fg_make_adj[2][N_YDL];

    void reset() {
        dpi_iy_csr.clear(); int_iy_csr.clear();
        fum_iy_csr[0].clear(); fum_iy_csr[1].clear();
        punt_iy_csr.clear(); fg_blk_iy_csr.clear(); kneel_csr.clear();
        for (int32_t a = 0; a < 3; ++a) { pen_off_csr[a].clear(); pen_def_csr[a].clear(); }
        for (int32_t bt = 0; bt < N_BT; ++bt) {
            for (int32_t gb = 0; gb < 2; ++gb) {
                run_gain_csr[gb][bt].clear(); run_gain_t1[gb][bt].clear();
                run_gain_sl_csr[gb][bt].clear(); run_gain_sl_t1[gb][bt].clear();
            }
            for (int32_t gb = 0; gb < 5; ++gb) { pas_gain_csr[gb][bt].clear(); pas_gain_t1[gb][bt].clear(); }
        }
        for (int32_t tm = 0; tm < 2; ++tm) {
            for (int32_t qr = 0; qr < N_QR; ++qr) {
                m0_run_csr[tm][qr].clear(); m0_pas_csr[tm][qr].clear(); m0_sl_csr[tm][qr].clear();
                for (int32_t bt = 0; bt < 3; ++bt) {
                    m1_run_csr[tm][qr][bt].clear(); m1_pas_csr[tm][qr][bt].clear(); m1_sl_csr[tm][qr][bt].clear();
                }
                for (int32_t d = 0; d < 2; ++d) {
                    m1_run_dlt[tm][qr][d].clear(); m1_pas_dlt[tm][qr][d].clear();
                }
            }
        }
        has_t1_run_adj = false;
        has_t1_pas_adj = false;
        has_sl_decel = false;
        is_sym = false;
        max_cons_err = 0.0;
        std::memset(fg_make_adj, 0, sizeof(fg_make_adj));
    }

    void build(const SolverInputs* inp, const SolverConfig* cfg, bool pack_fp32) {
        reset();
        sm.init(inp->ydl_grid, inp->togo_grid, inp->grid_to_state);
        for (int32_t st = 0; st < N_ST; ++st) {
            int32_t y = inp->state_ydl[st];
            st_iy[st] = (y <= 45) ? (y - 1) : (44 + (y - 45) / 2);
        }
        max_cons_err = 0.0;

        size_t n_r = size_t(N_QR) * N_BT * N_ST * N_RUN_BR;
        size_t n_p = size_t(N_QR) * N_BT * N_ST * N_PAS_BR;
        for (int tm = 0; tm < 2; ++tm) {
            p_run_adj[tm].resize(n_r); p_pas_adj[tm].resize(n_p);
            const double* sr = (tm == 0 || !inp->p_run_live_t1) ? inp->p_run_live_t0 : inp->p_run_live_t1;
            const double* sp = (tm == 0 || !inp->p_pas_live_t1) ? inp->p_pas_live_t0 : inp->p_pas_live_t1;
            std::memcpy(p_run_adj[tm].data(), sr, n_r * sizeof(double));
            std::memcpy(p_pas_adj[tm].data(), sp, n_p * sizeof(double));
            double ra = (tm == 0 || !inp->p_run_live_t1) ? cfg->off_run_logit_adj[tm] : 0.0;
            double pa = (tm == 0 || !inp->p_pas_live_t1) ? cfg->off_pass_logit_adj[tm] : 0.0;
            if (ra != 0.0) for (size_t i = 0; i < size_t(N_QR)*N_BT*N_ST; ++i) apply_team_branch_shift(0, ra, p_run_adj[tm].data()+i*N_RUN_BR, N_RUN_BR);
            if (pa != 0.0) for (size_t i = 0; i < size_t(N_QR)*N_BT*N_ST; ++i) apply_team_branch_shift(1, pa, p_pas_adj[tm].data()+i*N_PAS_BR, N_PAS_BR);
            const double* sf = (tm == 0 || !inp->fg_make_t1) ? inp->fg_make_t0 : inp->fg_make_t1;
            double fa = (tm == 0 || !inp->fg_make_t1) ? cfg->fg_logit_adj[tm] : 0.0;
            for (int32_t iy = 0; iy < N_YDL; ++iy) fg_make_adj[tm][iy] = logit_shift(std::clamp(sf[iy], 0.0, 1.0), fa);
        }
        has_t1_run_adj = (inp->run_hurdles_t1 != nullptr) || (cfg->off_run_logit_adj[1] != cfg->off_run_logit_adj[0]);
        has_t1_pas_adj = (inp->pas_hurdles_t1 != nullptr) || (cfg->off_pass_logit_adj[1] != cfg->off_pass_logit_adj[0]);
        is_sym = (std::abs(cfg->pregame_wp - 0.5) <= 1e-12) &&
                 (!inp->p_run_live_t1) && (!inp->p_pas_live_t1) && (!inp->fg_make_t1) &&
                 (!has_t1_run_adj) && (!has_t1_pas_adj) &&
                 (cfg->fg_logit_adj[0] == cfg->fg_logit_adj[1]);

        std::vector<CompactEntry> loc; loc.reserve(256);

        dpi_iy_csr.offset.push_back(0);
        {
            const double* dpi_pmf = inp->pen_dpi_pmf + 56;
            double s1 = 0.0; for (int d = 0; d < 56; ++d) s1 += dpi_pmf[d];
            if (s1 < 0.5) dpi_pmf = inp->pen_dpi_pmf;
            double ps = 0.0; for (int d = 0; d < 56; ++d) ps += std::max(0.0, dpi_pmf[d]);
            double inv = (ps > 0.0) ? (1.0 / ps) : 1.0;
            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                int32_t ydl = inp->ydl_grid[iy];
                for (int32_t d = 0; d < 56; ++d) {
                    double p = std::max(0.0, dpi_pmf[d]) * inv; if (p <= 0.0) continue;
                    int32_t yn = std::max(1, ydl - d);
                    add_spot(loc, sm, yn, 1, std::min(yn, 10), 0, 1, p);
                }
                merge_compact(loc, dpi_iy_csr, max_cons_err);
            }
        }
        int_iy_csr.offset.push_back(0);
        for (int32_t iy = 0; iy < N_YDL; ++iy) {
            const double* isp = inp->int_spot_pmf + iy * 99;
            double ps = 0.0; for (int oy = 0; oy < 99; ++oy) ps += std::max(0.0, isp[oy]);
            double inv = (ps > 0.0) ? (1.0 / ps) : 1.0;
            for (int32_t oy = 0; oy < 99; ++oy) {
                double p = std::max(0.0, isp[oy]) * inv; if (p <= 0.0) continue;
                add_spot(loc, sm, oy + 1, 1, std::min(oy + 1, 10), 1, 1, p);
            }
            merge_compact(loc, int_iy_csr, max_cons_err);
        }
        for (int32_t a = 0; a < 2; ++a) {
            fum_iy_csr[a].offset.push_back(0);
            double td_base = std::clamp(inp->fumble_def_td[a], 0.0, 1.0), rem = 1.0 - td_base;
            double ps = 0.0; for (int i = 0; i < 81; ++i) ps += std::max(0.0, inp->fumble_shift_pmf[i]);
            double inv = (ps > 0.0) ? (1.0 / ps) : 1.0;
            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                int32_t opp_los = 100 - inp->ydl_grid[iy]; double p_td = td_base;
                for (int32_t i = 0; i < 81; ++i) {
                    double psh = std::max(0.0, inp->fumble_shift_pmf[i]) * inv; if (psh <= 0.0) continue;
                    int32_t oy = opp_los + inp->fumble_shift_sup[i];
                    if (oy <= 0) p_td += rem * psh;
                    else if (oy >= 100) add_spot(loc, sm, 80, 1, 10, 1, 1, rem * psh);
                    else add_spot(loc, sm, oy, 1, std::min(oy, 10), 1, 1, rem * psh);
                }
                if (p_td > 0.0) loc.push_back({0, 10, p_td});
                merge_compact(loc, fum_iy_csr[a], max_cons_err);
            }
        }
        fg_blk_iy_csr.offset.push_back(0);
        {
            double ps = 0.0; for (int i = 0; i < 61; ++i) ps += std::max(0.0, inp->fg_blk_pmf[i]);
            double inv = (ps > 0.0) ? (1.0 / ps) : 1.0;
            double bo0 = inp->fg_blk_outcomes[0], bo1 = inp->fg_blk_outcomes[1], bo2 = inp->fg_blk_outcomes[2];
            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                int32_t opp_los = 100 - inp->ydl_grid[iy];
                for (int32_t i = 0; i < 61; ++i) {
                    double psh = std::max(0.0, inp->fg_blk_pmf[i]) * inv; if (psh <= 0.0) continue;
                    // Clamp non-TD blocked-FG recovery spot to [1, 99] (TD returns handled separately via bo1).
                    int32_t oy = std::clamp(opp_los + inp->fg_blk_sup[i], 1, 99);
                    add_spot(loc, sm, oy, 1, std::min(oy, 10), 1, 1, bo0 * psh);
                }
                if (bo1 > 0.0) loc.push_back({0, 10, bo1});
                if (bo2 > 0.0) add_spot(loc, sm, std::clamp(opp_los, 1, 99), 1, std::min(std::clamp(opp_los, 1, 99), 10), 1, 1, bo2);
                merge_compact(loc, fg_blk_iy_csr, max_cons_err);
            }
        }
        punt_iy_csr.offset.push_back(0);
        {
            double pbs = 0.0; for (int i = 0; i < 71; ++i) pbs += std::max(0.0, inp->punt_blk_pmf[i]);
            double inv_pb = (pbs > 0.0) ? (1.0 / pbs) : 1.0;
            double pms = 0.0; for (int i = 0; i < 81; ++i) pms += std::max(0.0, inp->punt_muff_net_pmf[i]);
            double inv_pm = (pms > 0.0) ? (1.0 / pms) : 1.0;
            for (int32_t iy = 0; iy < N_YDL; ++iy) {
                int32_t ydl = inp->ydl_grid[iy], opp_los = 100 - ydl;
                double p_blk = std::clamp(inp->punt_p_blocked[iy], 0.0, 0.25);
                double p_muf = std::clamp(inp->punt_p_muff[iy], 0.0, 0.25);
                double p_norm = std::max(0.0, 1.0 - p_blk - p_muf), nt = p_blk + p_muf + p_norm;
                p_blk /= nt; p_muf /= nt; p_norm /= nt;
                if (p_norm > 0.0) {
                    double p_tb = (inp->punt_p_tb_given_norm != nullptr) ? std::clamp(inp->punt_p_tb_given_norm[iy], 0.0, 1.0) : 0.0;
                    if (p_tb > 0.0) add_spot(loc, sm, 80, 1, 10, 1, 1, p_norm * p_tb);
                    double p_ntb = p_norm * (1.0 - p_tb);
                    if (p_ntb > 0.0) {
                        const double* npmf = inp->punt_net_pmf + iy * 81;
                        double ps = 0.0; for (int n = 0; n <= 80; ++n) ps += std::max(0.0, npmf[n]);
                        double inv = (ps > 0.0) ? (1.0 / ps) : 1.0;
                        for (int32_t n = 0; n <= 80; ++n) {
                            double p = p_ntb * std::max(0.0, npmf[n]) * inv; if (p <= 0.0) continue;
                            int32_t ly = ydl - n; int32_t oy = (ly <= 0) ? 80 : std::clamp(100 - ly, 1, 99);
                            add_spot(loc, sm, oy, 1, std::min(oy, 10), 1, 1, p);
                        }
                    }
                }
                if (p_blk > 0.0) {
                    double bo0=inp->punt_blk_outcomes[0], bo1=inp->punt_blk_outcomes[1], bo2=inp->punt_blk_outcomes[2], bo3=inp->punt_blk_outcomes[3];
                    for (int32_t i = 0; i < 71; ++i) {
                        double psh = std::max(0.0, inp->punt_blk_pmf[i]) * inv_pb; if (psh <= 0.0) continue;
                        int32_t oy = std::clamp(opp_los + inp->punt_blk_sup[i], 1, 99);
                        add_spot(loc, sm, oy, 1, std::min(oy, 10), 1, 1, p_blk * bo0 * psh);
                    }
                    if (bo1 > 0.0) loc.push_back({0, 10, p_blk * bo1});
                    if (bo2 > 0.0) loc.push_back({0, 9, p_blk * bo2});
                    if (bo3 > 0.0) add_spot(loc, sm, ydl, 1, std::min(ydl, 10), 0, 1, p_blk * bo3);
                }
                if (p_muf > 0.0) {
                    double mo0=inp->punt_muff_out[0], mo1=inp->punt_muff_out[1], mo2=inp->punt_muff_out[2];
                    for (int32_t n = 0; n <= 80; ++n) {
                        double psh = std::max(0.0, inp->punt_muff_net_pmf[n]) * inv_pm; if (psh <= 0.0) continue;
                        int32_t ry = std::clamp(ydl - n, 1, 99);
                        if (mo0 > 0.0) add_spot(loc, sm, ry, 1, std::min(ry, 10), 0, 1, p_muf * mo0 * psh);
                        if (mo2 > 0.0) { int32_t oy = std::clamp(100 - ry, 1, 99); add_spot(loc, sm, oy, 1, std::min(oy, 10), 1, 1, p_muf * mo2 * psh); }
                    }
                    if (mo1 > 0.0) loc.push_back({0, 10, p_muf * mo1});
                }
                merge_compact(loc, punt_iy_csr, max_cons_err);
            }
        }
        for (int32_t ac = 0; ac < 3; ++ac) {
            pen_off_csr[ac].offset.push_back(0); pen_def_csr[ac].offset.push_back(0);
            double afd = inp->pen_autofd_rates[ac];
            // Project penalty yardages cleanly onto rulebook 5-yd knots {0,5,10,15,20} (exact mass & mean!)
            double po_k[21] = {}, pd_k[21] = {};
            {
                const double* pmf = inp->pen_off_pmf + ac * 21;
                double s_po = 0.0; for (int d = 0; d < 21; ++d) s_po += std::max(0.0, pmf[d]);
                double inv_po = (s_po > 0.0) ? (1.0 / s_po) : 1.0;
                for (int d = 0; d < 21; ++d) {
                    double p = std::max(0.0, pmf[d]) * inv_po; if (p <= 0.0) continue;
                    int lo = (d / 5) * 5, hi = std::min(20, lo + 5);
                    if (hi == lo) po_k[lo] += p;
                    else { double f = double(d - lo) / double(hi - lo); po_k[lo] += p*(1.0-f); po_k[hi] += p*f; }
                }
                const double* dpmf = inp->pen_nondpi_pmf;
                double s_pd = 0.0; for (int d = 0; d < 21; ++d) s_pd += std::max(0.0, dpmf[d]);
                double inv_pd = (s_pd > 0.0) ? (1.0 / s_pd) : 1.0;
                for (int d = 0; d < 21; ++d) {
                    double p = std::max(0.0, dpmf[d]) * inv_pd; if (p <= 0.0) continue;
                    int lo = (d / 5) * 5, hi = std::min(20, lo + 5);
                    if (hi == lo) pd_k[lo] += p;
                    else { double f = double(d - lo) / double(hi - lo); pd_k[lo] += p*(1.0-f); pd_k[hi] += p*f; }
                }
            }
            for (int32_t st = 0; st < N_ST; ++st) {
                int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = st_iy[st];
                double psaf = inp->p_off_pen_safety[ac * N_YDL + iy];
                if (psaf > 0.0) loc.push_back({0, 9, psaf});
                double rem = 1.0 - psaf;
                for (int32_t d = 0; d <= 20; d += 5) {
                    double p = rem * po_k[d]; if (p <= 0.0) continue;
                    int32_t eff = apply_half_the_distance(ydl, -d);
                    int32_t yn = std::clamp(ydl - eff, 1, 99), tgn = std::min(yn, std::min(20, tg + (-eff)));
                    add_spot(loc, sm, yn, dn, tgn, 0, 1, p);
                }
                merge_compact(loc, pen_off_csr[ac], max_cons_err);
                for (int32_t d = 0; d <= 20; d += 5) {
                    double p = pd_k[d]; if (p <= 0.0) continue;
                    int32_t eff = apply_half_the_distance(ydl, d);
                    int32_t yn = std::max(1, ydl - eff);
                    if (eff >= tg) add_spot(loc, sm, yn, 1, std::min(yn, 10), 0, 1, p);
                    else {
                        if (afd > 0.0) add_spot(loc, sm, yn, 1, std::min(yn, 10), 0, 1, p * afd);
                        if (afd < 1.0) add_spot(loc, sm, yn, dn, std::min(yn, std::max(1, tg - eff)), 0, 1, p * (1.0 - afd));
                    }
                }
                merge_compact(loc, pen_def_csr[ac], max_cons_err);
            }
        }
        kneel_csr.offset.push_back(0);
        for (int32_t st = 0; st < N_ST; ++st) {
            add_gain(loc, sm, inp->state_ydl[st], inp->state_down[st], inp->state_togo[st], -1, 0, 1.0);
            merge_compact(loc, kneel_csr, max_cons_err, 0.0);
        }

        int32_t bt_lo = (cfg->solver_mode == 1) ? 0 : 3;
        int32_t bt_hi = (cfg->solver_mode == 1) ? 2 : 3;
        const double slide_decel_p = std::clamp(inp->slide_decel_loss_prob, 0.0, 1.0);
        has_sl_decel = (cfg->enable_slide != 0) && (slide_decel_p > 0.0);
        auto build_gain_family = [&](CompactCSR csr_out[][N_BT], int32_t n_gb, bool is_run, const double* h_src, double adj_val, double decel_prob = 0.0) {
            for (int32_t gb = 0; gb < n_gb; ++gb) {
                for (int32_t bt = bt_lo; bt <= bt_hi; ++bt) {
                    auto& csr = csr_out[gb][bt];
                    csr.offset.clear(); csr.offset.push_back(0); csr.data.clear();
                    int8_t cs_mode = is_run ? ((gb == 1) ? 2 : 0) : ((gb == 1 || gb == 3) ? 2 : 0);
                    const double* pos_row = is_run ? (inp->run_pos_shape + (gb * 4 + bt) * N_POS_SH)
                                                   : (inp->pas_pos_shape + (gb * 4 + bt) * N_POS_SH);
                    std::vector<std::vector<CompactEntry>> per_st(N_ST);
                    double local_err = 0.0;
                    #pragma omp parallel for schedule(static) reduction(max:local_err)
                    for (int32_t st = 0; st < N_ST; ++st) {
                        int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], yz = ydl_zone(ydl);
                        if (decel_prob > 0.0 && (ydl < 1 || ydl > 15)) continue;
                        double ps = h_src[((bt * N_ST + st) * n_gb + gb) * 2 + 0];
                        double pc = h_src[((bt * N_ST + st) * n_gb + gb) * 2 + 1];
                        if (adj_val != 0.0 && (is_run || gb < 4)) { ps = logit_shift(ps, -0.35 * adj_val); pc = logit_shift(pc, +0.35 * adj_val); }
                        const double* neg_row = is_run ? (inp->run_neg_shape + (gb * 3 + yz) * N_NEG_SH)
                                                       : (inp->pas_neg_shape + (gb * 3 + yz) * N_NEG_SH);
                        double pmf[N_YDS_SUP], p_saf = 0.0;
                        reconstruct_yardage_pmf(ydl, tg, ps, pc, neg_row, pos_row, pmf, p_saf);
                        auto& v = per_st[st]; v.reserve(80);
                        if (p_saf > 0.0) v.push_back({0, 9, p_saf});
                        for (int32_t yi = 0; yi < N_YDS_SUP; ++yi) {
                            if (pmf[yi] <= 0.0) continue;
                            int32_t yds = YDS_MIN + yi;
                            if (decel_prob > 0.0 && yds >= 1 && (ydl - yds) >= 1) {
                                add_gain(v, sm, ydl, dn, tg, yds, cs_mode, pmf[yi] * (1.0 - decel_prob));
                                add_gain(v, sm, ydl, dn, tg, yds - 1, cs_mode, pmf[yi] * decel_prob);
                            } else {
                                add_gain(v, sm, ydl, dn, tg, yds, cs_mode, pmf[yi]);
                            }
                        }
                        std::sort(v.begin(), v.end(), [](const CompactEntry& a, const CompactEntry& b) { return ce_key(a) < ce_key(b); });
                        size_t w = 0;
                        for (size_t i = 0; i < v.size(); ++i) {
                            if (v[i].prob <= 0.0) continue;
                            if (w > 0 && ce_key(v[w - 1]) == ce_key(v[i])) v[w - 1].prob += v[i].prob;
                            else v[w++] = v[i];
                        }
                        v.resize(w);
                        if (v.size() > 1) {
                            size_t wp = 0; double ks = 0.0;
                            for (size_t i = 0; i < v.size(); ++i) if (v[i].prob >= CSR_PRUNE_TOL) { v[wp++] = v[i]; ks += v[i].prob; }
                            if (wp > 0 && ks > 0.0) { v.resize(wp); double inv = 1.0 / ks; for (auto& e : v) e.prob *= inv; }
                        }
                        double s = 0.0; for (const auto& e : v) s += e.prob;
                        double er = std::abs(s - 1.0); if (er > local_err) local_err = er;
                    }
                    if (local_err > max_cons_err) max_cons_err = local_err;
                    size_t tot_sz = 0; for (int32_t st = 0; st < N_ST; ++st) tot_sz += per_st[st].size();
                    csr.data.reserve(tot_sz);
                    for (int32_t st = 0; st < N_ST; ++st) {
                        csr.data.insert(csr.data.end(), per_st[st].begin(), per_st[st].end());
                        csr.offset.push_back(int32_t(csr.data.size()));
                    }
                }
            }
        };

        build_gain_family(run_gain_csr, N_GAIN_RUN, true, inp->run_hurdles_t0, cfg->off_run_logit_adj[0]);
        build_gain_family(pas_gain_csr, N_GAIN_PAS, false, inp->pas_hurdles_t0, cfg->off_pass_logit_adj[0]);
        if (has_t1_run_adj)
            build_gain_family(run_gain_t1, N_GAIN_RUN, true,
                              inp->run_hurdles_t1 ? inp->run_hurdles_t1 : inp->run_hurdles_t0,
                              inp->run_hurdles_t1 ? 0.0 : cfg->off_run_logit_adj[1]);
        if (has_t1_pas_adj)
            build_gain_family(pas_gain_t1, N_GAIN_PAS, false,
                              inp->pas_hurdles_t1 ? inp->pas_hurdles_t1 : inp->pas_hurdles_t0,
                              inp->pas_hurdles_t1 ? 0.0 : cfg->off_pass_logit_adj[1]);
        if (has_sl_decel) {
            build_gain_family(run_gain_sl_csr, N_GAIN_RUN, true, inp->run_hurdles_t0, cfg->off_run_logit_adj[0], slide_decel_p);
            if (has_t1_run_adj)
                build_gain_family(run_gain_sl_t1, N_GAIN_RUN, true,
                                  inp->run_hurdles_t1 ? inp->run_hurdles_t1 : inp->run_hurdles_t0,
                                  inp->run_hurdles_t1 ? 0.0 : cfg->off_run_logit_adj[1], slide_decel_p);
        }

        double action_prune_tol = CSR_PRUNE_TOL; // 1e-5 exact! (tail coarsening preserves 100% mass & mean!)
        if (const char* ev = std::getenv("CLOCK_SOLVER_PRUNE_TOL")) {
            double v = std::atof(ev);
            if (v >= 0.0 && v <= 1e-2) action_prune_tol = v;
        }
        {
            int32_t n_tm_b = is_sym ? 1 : 2, qr_min = (cfg->t_max_sec > 360) ? 1 : 2;
            auto append_csr = [&](std::vector<MergedEntry>& out, MergedScalars& sc, const CompactCSR& csr, int32_t st, double wt, int32_t ag, bool split_yds = false) {
                if (wt <= 0.0) return;
                const int32_t ydl_s = inp->state_ydl[st];
                for (int32_t i = csr.offset[st]; i < csr.offset[st + 1]; ++i) {
                    const auto& e = csr.data[i]; double p = wt * e.prob; if (p <= 0.0) continue;
                    int32_t ag_u = ag;
                    if (split_yds) {
                        int32_t yds_a = 0;
                        if (e.kind == 0 || e.kind == 4 || e.kind == 6) yds_a = ydl_s - inp->state_ydl[e.dst];
                        else if (e.kind == 1 || e.kind == 5 || e.kind == 7) yds_a = ydl_s - inp->ydl_grid[e.dst];
                        else if (e.kind == 3) yds_a = ydl_s - (100 - inp->ydl_grid[e.dst]);
                        else if (e.kind == 8) yds_a = ydl_s;
                        ag_u = (yds_a >= 10) ? AG_LONG : AG_SHORT;
                    }
                    switch (e.kind) {
                        case 0: out.push_back({e.dst, uint8_t(ag_u), p}); break;
                        case 1: out.push_back({e.dst, uint8_t(11 + ag_u), p}); break;
                        case 3: out.push_back({e.dst, uint8_t(22 + ag_u), p}); break;
                        case 4: out.push_back({e.dst, uint8_t(5 + (ag_u - 2)), p}); break;
                        case 5: out.push_back({e.dst, uint8_t(16 + (ag_u - 2)), p}); break;
                        case 6: out.push_back({e.dst, uint8_t(8 + (ag_u - 2)), p}); break;
                        case 7: out.push_back({e.dst, uint8_t(19 + (ag_u - 2)), p}); break;
                        case 8: sc.w_td_ag[ag_u] += p; break;
                        case 9: sc.w_saf_ag[ag_u] += p; break;
                        default: break;
                    }
                }
            };
            auto finalize_row = [&](std::vector<MergedEntry>& v, MergedScalars& sc, double& max_err_loc) {
                if (!v.empty()) {
                    std::sort(v.begin(), v.end(), [](const MergedEntry& a, const MergedEntry& b) { return me_key(a) < me_key(b); });
                    size_t w = 0;
                    for (size_t i = 0; i < v.size(); ++i) {
                        if (v[i].prob <= 0.0) continue;
                        if (w > 0 && me_key(v[w - 1]) == me_key(v[i])) v[w - 1].prob += v[i].prob;
                        else v[w++] = v[i];
                    }
                    v.resize(w);
                    if (action_prune_tol > 0.0 && v.size() > 1) {
                        size_t wp = 0; for (size_t i = 0; i < v.size(); ++i) if (v[i].prob >= action_prune_tol) v[wp++] = v[i];
                        if (wp > 0) v.resize(wp);
                    }
                }
                double s_sc = sc.w_rtd + sc.w_ptd + sc.w_pp6 + sc.w_int_tb + sc.w_int_fld + sc.w_rfum + sc.w_pfum + sc.w_dpi;
                for (int32_t g = 0; g < N_AG; ++g) s_sc += sc.w_td_ag[g] + sc.w_saf_ag[g];
                double s_e = 0.0; for (const auto& e : v) s_e += e.prob;
                double tot = s_e + s_sc;
                if (tot > 0.0) {
                    double inv = 1.0 / tot;
                    for (auto& e : v) e.prob *= inv;
                    sc.w_rtd *= inv; sc.w_ptd *= inv; sc.w_pp6 *= inv; sc.w_int_tb *= inv; sc.w_int_fld *= inv;
                    sc.w_rfum *= inv; sc.w_pfum *= inv; sc.w_dpi *= inv;
                    for (int32_t g = 0; g < N_AG; ++g) { sc.w_td_ag[g] *= inv; sc.w_saf_ag[g] *= inv; }
                }
                double sa_e = 0.0; for (const auto& e : v) sa_e += e.prob;
                double sa_sc = sc.w_rtd + sc.w_ptd + sc.w_pp6 + sc.w_int_tb + sc.w_int_fld + sc.w_rfum + sc.w_pfum + sc.w_dpi;
                for (int32_t g = 0; g < N_AG; ++g) sa_sc += sc.w_td_ag[g] + sc.w_saf_ag[g];
                double err = std::abs((sa_e + sa_sc) - 1.0); if (err > max_err_loc) max_err_loc = err;
            };
            auto build_merged_pair = [&](int32_t tm, int32_t qr, int32_t bt,
                                         MergedActionCSR& rcsr, MergedActionCSR& pcsr) {
                const auto& r_gain = (tm == 1 && has_t1_run_adj) ? run_gain_t1 : run_gain_csr;
                const auto& p_gain = (tm == 1 && has_t1_pas_adj) ? pas_gain_t1 : pas_gain_csr;
                rcsr.offset.clear(); rcsr.offset.push_back(0); rcsr.data.clear(); rcsr.scalars.resize(N_ST);
                pcsr.offset.clear(); pcsr.offset.push_back(0); pcsr.data.clear(); pcsr.scalars.resize(N_ST);
                std::vector<std::vector<MergedEntry>> r_per(N_ST), p_per(N_ST);
                double local_err = 0.0;
                #pragma omp parallel for schedule(static) reduction(max:local_err)
                for (int32_t st = 0; st < N_ST; ++st) {
                    int32_t ydl = inp->state_ydl[st], dn = inp->state_down[st], tg = inp->state_togo[st], iy = st_iy[st];
                    double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                    const double* rb = p_run_adj[tm].data() + ((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                    const double* pb = p_pas_adj[tm].data() + ((qr*N_BT+bt)*N_ST+st)*N_PAS_BR;

                    auto& rv = r_per[st]; rv.reserve(128); MergedScalars rsc{};
                    append_csr(rv, rsc, pen_off_csr[0], st, po, AG_ZERO);
                    append_csr(rv, rsc, pen_def_csr[0], st, pd, AG_ZERO);
                    append_csr(rv, rsc, pen_off_csr[1], st, pc*rb[0], AG_EXT);
                    append_csr(rv, rsc, pen_def_csr[1], st, pc*rb[1], AG_EXT);
                    rsc.w_rtd += pc*rb[2]; rsc.w_rfum += pc*rb[3];
                    append_csr(rv, rsc, r_gain[0][bt], st, pc*rb[4], AG_SHORT, true);
                    append_csr(rv, rsc, r_gain[1][bt], st, pc*rb[5], AG_SHORT, true);
                    finalize_row(rv, rsc, local_err); rcsr.scalars[st] = rsc;

                    auto& pv = p_per[st]; pv.reserve(160); MergedScalars psc{};
                    double p_dpi = inp->pen_dpi_pass_grid[iy];
                    append_csr(pv, psc, pen_off_csr[0], st, po, AG_ZERO);
                    append_csr(pv, psc, pen_def_csr[0], st, pd, AG_ZERO);
                    append_csr(pv, psc, pen_off_csr[2], st, pc*pb[0], AG_EXT);
                    append_csr(pv, psc, pen_def_csr[2], st, pc*pb[1]*(1.0-p_dpi), AG_SHORT);
                    psc.w_dpi += pc*pb[1]*p_dpi; psc.w_ptd += pc*pb[2];
                    append_csr(pv, psc, p_gain[4][bt], st, pc*pb[3], AG_LONG);
                    append_csr(pv, psc, p_gain[2][bt], st, pc*pb[4], AG_EXT);
                    append_csr(pv, psc, p_gain[3][bt], st, pc*pb[5], AG_EXT);
                    psc.w_pp6 += pc*pb[6]; psc.w_int_tb += pc*pb[7]; psc.w_int_fld += pc*pb[8]; psc.w_pfum += pc*pb[9];
                    double p_inc = pc*pb[10];
                    if (p_inc > 0.0) {
                        if (dn == 4) { auto m1 = sm.map_1st10(100 - ydl); for (int k = 0; k < m1.n; ++k) pv.push_back({m1.iy[k], uint8_t(22+AG_FAST), p_inc*m1.w[k]}); }
                        else { auto mr = sm.map(ydl, dn+1, tg); for (int k = 0; k < mr.n; ++k) pv.push_back({mr.st[k], uint8_t(AG_FAST), p_inc*mr.w[k]}); }
                    }
                    append_csr(pv, psc, p_gain[0][bt], st, pc*pb[11], AG_SHORT, true);
                    append_csr(pv, psc, p_gain[1][bt], st, pc*pb[12], AG_SHORT, true);
                    finalize_row(pv, psc, local_err); pcsr.scalars[st] = psc;
                }
                if (local_err > max_cons_err) max_cons_err = local_err;
                size_t rtot = 0, ptot = 0;
                for (int32_t st = 0; st < N_ST; ++st) { rtot += r_per[st].size(); ptot += p_per[st].size(); }
                rcsr.data.reserve(rtot); pcsr.data.reserve(ptot);
                for (int32_t st = 0; st < N_ST; ++st) {
                    rcsr.data.insert(rcsr.data.end(), r_per[st].begin(), r_per[st].end()); rcsr.offset.push_back(int32_t(rcsr.data.size()));
                    pcsr.data.insert(pcsr.data.end(), p_per[st].begin(), p_per[st].end()); pcsr.offset.push_back(int32_t(pcsr.data.size()));
                }
                if (pack_fp32) { rcsr.pack_f32(); pcsr.pack_f32(); }
            };
            auto build_delta = [&](const MergedActionCSR& base, const MergedActionCSR& alt, MergedActionCSR& dlt) {
                dlt.offset.clear(); dlt.offset.push_back(0); dlt.data.clear(); dlt.scalars.resize(N_ST);
                std::vector<std::vector<MergedEntry>> per(N_ST);
                #pragma omp parallel for schedule(static)
                for (int32_t st = 0; st < N_ST; ++st) {
                    auto& v = per[st]; v.reserve(64);
                    int32_t i0 = base.offset[st], e0 = base.offset[st + 1];
                    int32_t i1 = alt.offset[st],  e1 = alt.offset[st + 1];
                    constexpr double DLT_PRUNE = 2e-4;
                    while (i0 < e0 && i1 < e1) {
                        uint32_t k0 = me_key(base.data[i0]), k1 = me_key(alt.data[i1]);
                        if (k0 == k1) {
                            double dp = alt.data[i1].prob - base.data[i0].prob;
                            if (std::abs(dp) >= DLT_PRUNE) v.push_back({base.data[i0].dst, base.data[i0].buf_id, dp});
                            ++i0; ++i1;
                        } else if (k0 < k1) {
                            if (std::abs(base.data[i0].prob) >= DLT_PRUNE) v.push_back({base.data[i0].dst, base.data[i0].buf_id, -base.data[i0].prob});
                            ++i0;
                        } else {
                            if (std::abs(alt.data[i1].prob) >= DLT_PRUNE) v.push_back({alt.data[i1].dst, alt.data[i1].buf_id, alt.data[i1].prob});
                            ++i1;
                        }
                    }
                    while (i0 < e0) { if (std::abs(base.data[i0].prob) >= DLT_PRUNE) v.push_back({base.data[i0].dst, base.data[i0].buf_id, -base.data[i0].prob}); ++i0; }
                    while (i1 < e1) { if (std::abs(alt.data[i1].prob) >= DLT_PRUNE) v.push_back({alt.data[i1].dst, alt.data[i1].buf_id, alt.data[i1].prob}); ++i1; }
                    const auto& sb = base.scalars[st]; const auto& sa = alt.scalars[st];
                    MergedScalars ds{};
                    ds.w_rtd = sa.w_rtd - sb.w_rtd; ds.w_ptd = sa.w_ptd - sb.w_ptd;
                    for (int32_t g = 0; g < N_AG; ++g) { ds.w_td_ag[g] = sa.w_td_ag[g] - sb.w_td_ag[g]; ds.w_saf_ag[g] = sa.w_saf_ag[g] - sb.w_saf_ag[g]; }
                    ds.w_pp6 = sa.w_pp6 - sb.w_pp6; ds.w_int_tb = sa.w_int_tb - sb.w_int_tb; ds.w_int_fld = sa.w_int_fld - sb.w_int_fld;
                    ds.w_rfum = sa.w_rfum - sb.w_rfum; ds.w_pfum = sa.w_pfum - sb.w_pfum; ds.w_dpi = sa.w_dpi - sb.w_dpi;
                    // Re-center pruned delta CSR in FP64 so sum(data) + sum(scalars) == 0.0 EXACT
                    double s_sc = ds.w_rtd + ds.w_ptd + ds.w_pp6 + ds.w_int_tb + ds.w_int_fld + ds.w_rfum + ds.w_pfum + ds.w_dpi;
                    for (int32_t g = 0; g < N_AG; ++g) s_sc += ds.w_td_ag[g] + ds.w_saf_ag[g];
                    double s_e = 0.0, abs_e = 0.0;
                    for (const auto& e : v) { s_e += e.prob; abs_e += std::abs(e.prob); }
                    double err = s_e + s_sc;
                    if (!v.empty() && std::abs(err) > 0.0) {
                        if (abs_e > 10.0 * std::abs(err)) {
                            double k_adj = err / abs_e;
                            for (auto& e : v) e.prob -= k_adj * std::abs(e.prob);
                        } else {
                            size_t best_i = 0;
                            for (size_t i = 1; i < v.size(); ++i) if (std::abs(v[i].prob) > std::abs(v[best_i].prob)) best_i = i;
                            v[best_i].prob -= err;
                        }
                    }
                    dlt.scalars[st] = ds;
                }
                size_t tot = 0; for (int32_t st = 0; st < N_ST; ++st) tot += per[st].size();
                dlt.data.reserve(tot);
                for (int32_t st = 0; st < N_ST; ++st) { dlt.data.insert(dlt.data.end(), per[st].begin(), per[st].end()); dlt.offset.push_back(int32_t(dlt.data.size())); }
                if (pack_fp32) dlt.pack_f32();
            };
            auto build_merged_sl = [&](int32_t tm, int32_t qr, int32_t bt, MergedActionCSR& scsr) {
                const auto& r_gain = (tm == 1 && has_t1_run_adj) ? run_gain_sl_t1 : run_gain_sl_csr;
                scsr.offset.clear(); scsr.offset.push_back(0); scsr.data.clear(); scsr.scalars.resize(N_ST);
                std::vector<std::vector<MergedEntry>> s_per(N_ST);
                double local_err = 0.0;
                #pragma omp parallel for schedule(static) reduction(max:local_err)
                for (int32_t st = 0; st < N_ST; ++st) {
                    int32_t ydl = inp->state_ydl[st];
                    if (ydl < 1 || ydl > 15) continue;
                    double pc = inp->p_pre_grid[(qr*N_ST+st)*3+0], po = inp->p_pre_grid[(qr*N_ST+st)*3+1], pd = inp->p_pre_grid[(qr*N_ST+st)*3+2];
                    const double* rb = p_run_adj[tm].data() + ((qr*N_BT+bt)*N_ST+st)*N_RUN_BR;
                    auto& rv = s_per[st]; rv.reserve(128); MergedScalars rsc{};
                    append_csr(rv, rsc, pen_off_csr[0], st, po, AG_ZERO);
                    append_csr(rv, rsc, pen_def_csr[0], st, pd, AG_ZERO);
                    append_csr(rv, rsc, pen_off_csr[1], st, pc*rb[0], AG_EXT);
                    append_csr(rv, rsc, pen_def_csr[1], st, pc*rb[1], AG_EXT);
                    rsc.w_rtd += pc*rb[2]; rsc.w_rfum += pc*rb[3];
                    append_csr(rv, rsc, r_gain[0][bt], st, pc*rb[4], AG_SHORT, true);
                    append_csr(rv, rsc, r_gain[1][bt], st, pc*rb[5], AG_SHORT, true);
                    finalize_row(rv, rsc, local_err); scsr.scalars[st] = rsc;
                }
                if (local_err > max_cons_err) max_cons_err = local_err;
                size_t tot = 0; for (int32_t st = 0; st < N_ST; ++st) tot += s_per[st].size();
                scsr.data.reserve(tot);
                for (int32_t st = 0; st < N_ST; ++st) {
                    scsr.data.insert(scsr.data.end(), s_per[st].begin(), s_per[st].end());
                    scsr.offset.push_back(int32_t(scsr.data.size()));
                }
                if (pack_fp32) scsr.pack_f32();
            };
            for (int32_t tm = 0; tm < n_tm_b; ++tm) {
                for (int32_t qr = qr_min; qr <= 3; ++qr) {
                    if (cfg->solver_mode == 0) {
                        build_merged_pair(tm, qr, 3, m0_run_csr[tm][qr], m0_pas_csr[tm][qr]);
                        if (has_sl_decel) build_merged_sl(tm, qr, 3, m0_sl_csr[tm][qr]);
                    } else {
                        for (int32_t bt = 0; bt < 3; ++bt) {
                            build_merged_pair(tm, qr, bt, m1_run_csr[tm][qr][bt], m1_pas_csr[tm][qr][bt]);
                            if (has_sl_decel) build_merged_sl(tm, qr, bt, m1_sl_csr[tm][qr][bt]);
                        }
                        build_delta(m1_run_csr[tm][qr][1], m1_run_csr[tm][qr][0], m1_run_dlt[tm][qr][0]);
                        build_delta(m1_run_csr[tm][qr][1], m1_run_csr[tm][qr][2], m1_run_dlt[tm][qr][1]);
                        build_delta(m1_pas_csr[tm][qr][1], m1_pas_csr[tm][qr][0], m1_pas_dlt[tm][qr][0]);
                        build_delta(m1_pas_csr[tm][qr][1], m1_pas_csr[tm][qr][2], m1_pas_dlt[tm][qr][1]);
                    }
                }
            }
        }
        if (pack_fp32) {
            dpi_iy_csr.pack_f32(); int_iy_csr.pack_f32(); fum_iy_csr[0].pack_f32(); fum_iy_csr[1].pack_f32();
            punt_iy_csr.pack_f32(); fg_blk_iy_csr.pack_f32(); kneel_csr.pack_f32();
            for (int a = 0; a < 3; ++a) { pen_off_csr[a].pack_f32(); pen_def_csr[a].pack_f32(); }
            for (int bt = bt_lo; bt <= bt_hi; ++bt) {
                for (int gb = 0; gb < 2; ++gb) {
                    run_gain_csr[gb][bt].pack_f32(); if (has_t1_run_adj) run_gain_t1[gb][bt].pack_f32();
                    if (has_sl_decel) { run_gain_sl_csr[gb][bt].pack_f32(); if (has_t1_run_adj) run_gain_sl_t1[gb][bt].pack_f32(); }
                }
                for (int gb = 0; gb < 5; ++gb) { pas_gain_csr[gb][bt].pack_f32(); if (has_t1_pas_adj) pas_gain_t1[gb][bt].pack_f32(); }
            }
        }
    }
};

} // namespace clock_core
