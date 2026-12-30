"""Study 1B Compiled C++20 + OpenMP Stochastic Game Engine Wrapper (pure ctypes).

Loads `cpp/libclock_solver.so`, `data/processed/study1a_kernel_v3.npz` (or optional
override), and `data/processed/kickoff_model_v3.pkl`. Calibrates the empirical
`spike_clk_pmf` strictly from <=2023 spikes in `pbp_full_master.parquet`.
"""
from __future__ import annotations

import ctypes
import pickle
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.study1a_outcome_kernel import (
    build_feature_matrix,
    predict_binary,
    reconstruct_boot_draw,
)

ROOT = Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "cpp" / "libclock_solver.so"
KERNEL_V3_PATH = ROOT / "data" / "processed" / "study1a_kernel_v3.npz"
KO_V3_PATH = ROOT / "data" / "processed" / "kickoff_model_v3.pkl"
PBP_MASTER_PATH = ROOT / "data" / "processed" / "pbp_full_master.parquet"

ACT_NAMES = ("run", "pass", "fg", "punt", "kneel", "slide", "dive1")
RUN_OFF_NAMES = ("normal", "hurry", "bleed", "off_to", "spike")
DEF_NAMES = ("light", "standard", "heavy", "concede_td")
N_ACT = 7
N_SD = 35
N_TO = 16
ACT_RUN, ACT_PASS, ACT_FG, ACT_PUNT, ACT_KNEEL, ACT_SLIDE, ACT_DIVE1 = 0, 1, 2, 3, 4, 5, 6


def enforce_query_legality(
    q_stop: np.ndarray,
    pi_off: np.ndarray,
    v_run_off: np.ndarray,
    ydl: int,
    enable_slide: bool,
    solver_mode: int,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Enforce exact query-state action legality post-blend and pick best actions.

    Matches `cpp/clock_solver.cpp` legality rules verbatim:
      - `ACT_FG`:    ydl <= 60
      - `ACT_KNEEL`: ydl <= 95
      - `ACT_SLIDE`: enable_slide and 2 <= ydl <= 15
      - `ACT_DIVE1`: enable_slide and ydl == 1

    For Mode 0 (`solver_mode == 0`), `best_action` is `argmax` over legal `q_stop`
    entries (`>= 0.0`) rather than `argmax(pi_off)` to avoid 50/50 blend tie-break
    bugs at legality boundaries (e.g., `ydl=60` blending `ydl=59` FG and `ydl=61` pass).
    """
    qs = np.array(q_stop, dtype=np.float64, copy=True)
    po = np.array(pi_off, dtype=np.float64, copy=True)
    vro = np.array(v_run_off, dtype=np.float64, copy=True)

    legal = (
        True,
        True,
        int(ydl) <= 60,
        True,
        int(ydl) <= 95,
        bool(enable_slide) and (2 <= int(ydl) <= 15),
        bool(enable_slide) and (int(ydl) == 1),
    )
    for a, ok in enumerate(legal):
        if not ok:
            qs[a] = -1.0
            po[a] = 0.0
    p_sum = float(po.sum())
    if p_sum > 0.0:
        po /= p_sum

    if solver_mode == 0:
        qs_masked = np.where(qs >= 0.0, qs, -np.inf)
        if np.any(np.isfinite(qs_masked)):
            best_act = ACT_NAMES[int(np.argmax(qs_masked))]
        else:
            best_act = ACT_NAMES[int(np.argmax(po))]
    else:
        po_masked = np.where(np.array(legal, dtype=bool), po, -np.inf)
        best_act = ACT_NAMES[int(np.argmax(po_masked))]

    vro_masked = np.where(vro >= 0.0, vro, -np.inf)
    best_run_act = RUN_OFF_NAMES[int(np.argmax(vro_masked))] if np.any(np.isfinite(vro_masked)) else RUN_OFF_NAMES[int(np.argmax(vro))]
    return qs, po, best_act, best_run_act


def _apply_boxreg_delta_to_draw(
    p_draw: np.ndarray,
    p_box_draw: np.ndarray,
    p_raw_pt: np.ndarray,
    p_boxreg_pt: np.ndarray,
    is_pass: bool,
) -> np.ndarray:
    """Apply point `boxreg - raw` shrinkage adjustment to a bootstrap draw, preserving variance.

    Also enforces Heavy (tier 2) <= Standard (tier 1) pass-TD (index 2) per draw
    and recomputes the tier-3 marginal using `p_box_draw`.
    """
    out = np.empty_like(p_draw, dtype=np.float64)
    delta = p_boxreg_pt[:, :3, :, :] - p_raw_pt[:, :3, :, :]
    reg = np.maximum(p_draw[:, :3, :, :] + delta, 0.0)
    if is_pass:
        std_td = reg[:, 1, :, 2]
        hvy_td = reg[:, 2, :, 2]
        excess = np.maximum(hvy_td - std_td, 0.0)
        if np.any(excess > 0.0):
            reg[:, 2, :, 2] = std_td
            reg[:, 2, :, 10] += 0.5 * excess
            reg[:, 2, :, 11] += 0.5 * excess
    reg /= np.maximum(reg.sum(axis=-1, keepdims=True), 1e-300)
    out[:, :3, :, :] = reg
    w_bt = np.transpose(p_box_draw, (0, 2, 1))[:, :, :, None]
    m_new = np.maximum((reg * w_bt).sum(axis=1), 0.0)
    m_new /= np.maximum(m_new.sum(axis=-1, keepdims=True), 1e-300)
    out[:, 3, :, :] = m_new
    return np.ascontiguousarray(out, dtype=np.float64)


# =============================================================================
# C-ABI Struct Mirrors (must match cpp/clock_solver.cpp verbatim)
# =============================================================================
class _SolverInputs(ctypes.Structure):
    _fields_ = [
        ("ydl_grid", ctypes.POINTER(ctypes.c_int32)),
        ("togo_grid", ctypes.POINTER(ctypes.c_int32)),
        ("state_ydl", ctypes.POINTER(ctypes.c_int32)),
        ("state_down", ctypes.POINTER(ctypes.c_int32)),
        ("state_togo", ctypes.POINTER(ctypes.c_int32)),
        ("grid_to_state", ctypes.POINTER(ctypes.c_int32)),
        ("p_pre_grid", ctypes.POINTER(ctypes.c_double)),
        ("p_box_grid", ctypes.POINTER(ctypes.c_double)),
        ("p_run_live_t0", ctypes.POINTER(ctypes.c_double)),
        ("p_pas_live_t0", ctypes.POINTER(ctypes.c_double)),
        ("p_run_live_t1", ctypes.POINTER(ctypes.c_double)),
        ("p_pas_live_t1", ctypes.POINTER(ctypes.c_double)),
        ("run_hurdles_t0", ctypes.POINTER(ctypes.c_double)),
        ("pas_hurdles_t0", ctypes.POINTER(ctypes.c_double)),
        ("run_hurdles_t1", ctypes.POINTER(ctypes.c_double)),
        ("pas_hurdles_t1", ctypes.POINTER(ctypes.c_double)),
        ("run_neg_shape", ctypes.POINTER(ctypes.c_double)),
        ("run_pos_shape", ctypes.POINTER(ctypes.c_double)),
        ("pas_neg_shape", ctypes.POINTER(ctypes.c_double)),
        ("pas_pos_shape", ctypes.POINTER(ctypes.c_double)),
        ("p_off_pen_safety", ctypes.POINTER(ctypes.c_double)),
        ("pen_off_pmf", ctypes.POINTER(ctypes.c_double)),
        ("pen_dpi_pmf", ctypes.POINTER(ctypes.c_double)),
        ("pen_nondpi_pmf", ctypes.POINTER(ctypes.c_double)),
        ("pen_dpi_pass_grid", ctypes.POINTER(ctypes.c_double)),
        ("pen_autofd_rates", ctypes.POINTER(ctypes.c_double)),
        ("int_spot_pmf", ctypes.POINTER(ctypes.c_double)),
        ("fumble_def_td", ctypes.POINTER(ctypes.c_double)),
        ("fumble_shift_sup", ctypes.POINTER(ctypes.c_int32)),
        ("fumble_shift_pmf", ctypes.POINTER(ctypes.c_double)),
        ("punt_p_blocked", ctypes.POINTER(ctypes.c_double)),
        ("punt_p_muff", ctypes.POINTER(ctypes.c_double)),
        ("punt_p_pen_off", ctypes.POINTER(ctypes.c_double)),
        ("punt_p_pen_def", ctypes.POINTER(ctypes.c_double)),
        ("punt_p_tb_given_norm", ctypes.POINTER(ctypes.c_double)),
        ("punt_net_pmf", ctypes.POINTER(ctypes.c_double)),
        ("punt_blk_outcomes", ctypes.POINTER(ctypes.c_double)),
        ("punt_blk_sup", ctypes.POINTER(ctypes.c_int32)),
        ("punt_blk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("punt_muff_out", ctypes.POINTER(ctypes.c_double)),
        ("punt_muff_net_pmf", ctypes.POINTER(ctypes.c_double)),
        ("punt_clk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("fg_make_t0", ctypes.POINTER(ctypes.c_double)),
        ("fg_make_t1", ctypes.POINTER(ctypes.c_double)),
        ("fg_miss_opp_ydl", ctypes.POINTER(ctypes.c_int32)),
        ("fg_blk_rate", ctypes.POINTER(ctypes.c_double)),
        ("fg_blk_outcomes", ctypes.POINTER(ctypes.c_double)),
        ("fg_blk_sup", ctypes.POINTER(ctypes.c_int32)),
        ("fg_blk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("fg_pen_rates", ctypes.POINTER(ctypes.c_double)),
        ("fg_clk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("pat_probs", ctypes.POINTER(ctypes.c_double)),
        ("tpt_probs", ctypes.POINTER(ctypes.c_double)),
        ("active_clk_run", ctypes.POINTER(ctypes.c_double)),
        ("active_clk_pas", ctypes.POINTER(ctypes.c_double)),
        ("dead_clk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("dead_clk_pen_pmf", ctypes.POINTER(ctypes.c_double)),
        ("spike_clk_pmf", ctypes.POINTER(ctypes.c_double)),
        ("oob_stop_rates", ctypes.POINTER(ctypes.c_double)),
        ("ko_p_aim_sec_ydl", ctypes.POINTER(ctypes.c_double)),
        ("ko_p_ret_td", ctypes.c_double),
        ("ko_p_fum_lost", ctypes.c_double),
        ("ko_tb_ydl", ctypes.c_int32),
        ("ko_ret_td_sec", ctypes.c_int32),
        ("ko_fum_rec_ydl", ctypes.c_int32),
        ("ko_fum_sec", ctypes.c_int32),
        ("onside_p_rec", ctypes.c_double),
        ("onside_rec_ydl", ctypes.c_int32),
        ("onside_fail_opp_ydl", ctypes.c_int32),
        ("onside_clock_sec", ctypes.c_int32),
        ("p_slide_stop_at_1", ctypes.c_double),
        ("slide_decel_loss_prob", ctypes.c_double),
    ]


class _SolverConfig(ctypes.Structure):
    _fields_ = [
        ("solver_mode", ctypes.c_int32),
        ("dt_mode", ctypes.c_int32),
        ("t_max_sec", ctypes.c_int32),
        ("is_postseason", ctypes.c_int32),
        ("reg_ot_both_poss", ctypes.c_int32),
        ("enable_slide", ctypes.c_int32),
        ("enable_concede_td", ctypes.c_int32),
        ("enable_10s_runoff", ctypes.c_int32),
        ("enable_onside", ctypes.c_int32),
        ("off_to_delay", ctypes.c_int32),
        ("def_to_delay", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("use_fp32", ctypes.c_int32),
        ("pregame_wp", ctypes.c_double),
        ("total_line", ctypes.c_double),
        ("lambda_kl", ctypes.c_double),
        ("p_td_concede", ctypes.c_double),
        ("p_slide_counter", ctypes.c_double),
        ("off_pass_logit_adj", ctypes.c_double * 2),
        ("off_run_logit_adj", ctypes.c_double * 2),
        ("fg_logit_adj", ctypes.c_double * 2),
        ("nash_tol", ctypes.c_double),
    ]


class _QueryRow(ctypes.Structure):
    _fields_ = [
        ("team", ctypes.c_int32),
        ("t_sec", ctypes.c_int32),
        ("sd", ctypes.c_int32),
        ("o_to", ctypes.c_int32),
        ("d_to", ctypes.c_int32),
        ("st", ctypes.c_int32),
    ]


class _QueryOut(ctypes.Structure):
    _fields_ = [
        ("v_stop", ctypes.c_double),
        ("v_run", ctypes.c_double),
        ("q_stop", ctypes.c_double * N_ACT),
        ("pi_off", ctypes.c_double * N_ACT),
        ("pi_def", ctypes.c_double * 4),
        ("v_run_off", ctypes.c_double * 5),
        ("def_to_prob", ctypes.c_double),
        ("exploit_gap", ctypes.c_double),
        ("pat_choice_wp", ctypes.c_double),
        ("xp_wp", ctypes.c_double),
        ("tpt_wp", ctypes.c_double),
        ("onside_wp", ctypes.c_double),
    ]


class _McStartState(ctypes.Structure):
    _fields_ = [
        ("t_sec", ctypes.c_int32),
        ("sd", ctypes.c_int32),
        ("o_to", ctypes.c_int32),
        ("d_to", ctypes.c_int32),
        ("st", ctypes.c_int32),
        ("clock_stopped", ctypes.c_int32),
    ]


def _load_lib(lib_path: Path = LIB_PATH) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(f"Compiled solver library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))

    lib.solve_zero_sum_batch_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.solve_zero_sum_batch_c.restype = None

    lib.compute_ot_wp_c.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_ot_wp_c.restype = None

    lib.create_workspace_c.argtypes = []
    lib.create_workspace_c.restype = ctypes.c_void_p

    lib.destroy_workspace_c.argtypes = [ctypes.c_void_p]
    lib.destroy_workspace_c.restype = None

    lib.solve_clock_game_ws_c.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SolverInputs),
        ctypes.POINTER(_SolverConfig),
        ctypes.POINTER(_QueryRow),
        ctypes.c_int32,
        ctypes.POINTER(_QueryOut),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.solve_clock_game_ws_c.restype = ctypes.c_int32

    lib.solve_clock_game_c.argtypes = [
        ctypes.POINTER(_SolverInputs),
        ctypes.POINTER(_SolverConfig),
        ctypes.POINTER(_QueryRow),
        ctypes.c_int32,
        ctypes.POINTER(_QueryOut),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.solve_clock_game_c.restype = ctypes.c_int32

    lib.map_state_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.map_state_c.restype = ctypes.c_int32

    if hasattr(lib, "run_mc_recovery_c"):
        lib.run_mc_recovery_c.argtypes = [
            ctypes.POINTER(_SolverInputs),
            ctypes.POINTER(_SolverConfig),
            ctypes.POINTER(_McStartState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.run_mc_recovery_c.restype = ctypes.c_int32

    return lib


def _ptr_f64(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def calibrate_spike_clk_pmf(
    pbp_path: Path = PBP_MASTER_PATH,
    max_season: int = 2023,
    spike_active_sec: int = 1,
) -> np.ndarray:
    """Calibrate empirical end-of-play -> clock-stopped spike PMF (len 46) from <=2023 spikes.

    Uses real running-clock plays followed by `qb_spike` in Q2/Q4 <= 2:00, adding
    `spike_active_sec` (median 1s) for the spike play itself. Zero hard 13s cliff.
    """
    import duckdb

    pmf = np.zeros(46, dtype=np.float64)
    if pbp_path.exists():
        con = duckdb.connect()
        rows = con.execute(
            """
            SELECT CAST(ROUND(dead_ball_sec) AS INT) AS k, COUNT(*) AS n
            FROM read_parquet(?)
            WHERE season <= ? AND qtr IN (2, 4) AND quarter_seconds_remaining <= 120
              AND clock_stopped = 0 AND next_play_type = 'qb_spike'
              AND dead_ball_sec BETWEEN 4 AND 30
            GROUP BY 1 ORDER BY 1
            """,
            [str(pbp_path), int(max_season)],
        ).fetchall()
        con.close()
        for k, n in rows:
            idx = int(np.clip(k + spike_active_sec, 0, 45))
            pmf[idx] += float(n)
    if pmf.sum() <= 0.0:
        # Fallback smooth empirical-like PMF centered at 10s
        ks = np.arange(46, dtype=np.float64)
        pmf = np.exp(-0.5 * ((ks - 10.0) / 2.6) ** 2)
        pmf[:4] = 0.0
    pmf /= pmf.sum()
    return np.ascontiguousarray(pmf, dtype=np.float64)


def calibrate_onside_stats(
    pbp_path: Path = PBP_MASTER_PATH,
    legacy: bool = True,
) -> dict[str, Any]:
    """Empirical onside kick recovery probability and spots from PBP master parquet."""
    reconcile_meta = {
        "filter_mode": "next_posteam_nonnull_no_rekick_filter",
        "reconcile_study2_note": (
            "Study 2 uses ~is_rekick retaining null/blank next_posteam rows "
            "(legacy <=2023: 41/412=9.95%; dynamic >=2024: 8/146=5.48%). "
            "Both definitions identify the identical 41 and 8 recoveries."
        ),
        "study2_n": 412 if legacy else 146,
        "study2_n_rec": 41 if legacy else 8,
        "study2_p_rec": (41.0 / 412.0) if legacy else (8.0 / 146.0),
    }
    if not pbp_path.exists():
        return {
            "p_rec": 0.055 if not legacy else 0.105,
            "rec_ydl": 53,
            "fail_opp_ydl": 46,
            "clock_sec": 4,
            **reconcile_meta,
        }
    import duckdb

    con = duckdb.connect()
    cond = "season <= 2023" if legacy else "season >= 2024"
    row = con.execute(
        f"""
        SELECT COUNT(*) AS n,
               SUM(CASE WHEN posteam != next_posteam THEN 1 ELSE 0 END) AS n_rec,
               AVG(CASE WHEN posteam != next_posteam THEN 1.0 ELSE 0.0 END) AS p_rec,
               MEDIAN(CASE WHEN posteam != next_posteam THEN next_yardline_100 END) AS rec_ydl,
               MEDIAN(CASE WHEN posteam = next_posteam THEN next_yardline_100 END) AS fail_ydl
        FROM read_parquet(?)
        WHERE {cond} AND kickoff_attempt = 1
          AND (LOWER("desc") LIKE '%onside%' OR kickoff_cat = 'onside')
          AND next_posteam IS NOT NULL AND next_posteam != ''
        """,
        [str(pbp_path)],
    ).fetchone()
    con.close()
    if row is None or row[0] == 0:
        return {"p_rec": 0.055, "rec_ydl": 53, "fail_opp_ydl": 46, "clock_sec": 4, **reconcile_meta}
    return {
        "p_rec": float(row[2]),
        "n": int(row[0]),
        "n_rec": int(row[1]),
        "rec_ydl": int(round(row[3])) if row[3] is not None else 53,
        "fail_opp_ydl": int(round(row[4])) if row[4] is not None else 46,
        "clock_sec": 4,
        **reconcile_meta,
    }


def calibrate_onside_stats_lagged(
    pbp_path: Path = PBP_MASTER_PATH,
    max_season: int = 2023,
    min_season: int = 2017,
) -> dict[str, float]:
    """Strictly lagged empirical onside kick recovery stats for min_season <= season <= max_season."""
    if not pbp_path.exists():
        return {"p_rec": 0.105 if max_season <= 2023 else 0.055, "rec_ydl": 53, "fail_opp_ydl": 46, "clock_sec": 4, "n": 0, "n_rec": 0, "min_season": int(min_season), "max_season": int(max_season)}
    import duckdb

    con = duckdb.connect()
    row = con.execute(
        """
        SELECT COUNT(*) AS n,
               SUM(CASE WHEN posteam != next_posteam THEN 1 ELSE 0 END) AS n_rec,
               AVG(CASE WHEN posteam != next_posteam THEN 1.0 ELSE 0.0 END) AS p_rec,
               MEDIAN(CASE WHEN posteam != next_posteam THEN next_yardline_100 END) AS rec_ydl,
               MEDIAN(CASE WHEN posteam = next_posteam THEN next_yardline_100 END) AS fail_ydl
        FROM read_parquet(?)
        WHERE season BETWEEN ? AND ? AND kickoff_attempt = 1
          AND (LOWER("desc") LIKE '%onside%' OR kickoff_cat = 'onside')
          AND next_posteam IS NOT NULL AND next_posteam != ''
        """,
        [str(pbp_path), int(min_season), int(max_season)],
    ).fetchone()
    con.close()
    if row is None or row[0] == 0:
        return {"p_rec": 0.055, "rec_ydl": 53, "fail_opp_ydl": 46, "clock_sec": 4, "n": 0, "n_rec": 0, "min_season": int(min_season), "max_season": int(max_season)}
    return {
        "p_rec": float(row[2]),
        "rec_ydl": int(round(row[3])) if row[3] is not None else 53,
        "fail_opp_ydl": int(round(row[4])) if row[4] is not None else 46,
        "clock_sec": 4,
        "n": int(row[0]),
        "n_rec": int(row[1]),
        "min_season": int(min_season),
        "max_season": int(max_season),
    }


def sanitize_running_dead_clk_pmf(dead_clk_pmf: np.ndarray, min_run_sec: int = 4) -> np.ndarray:
    """Remove impossible estimated_from_stops clock-sync artifacts (< min_run_sec) on cs=0."""
    out = np.array(dead_clk_pmf, dtype=np.float64, copy=True)
    if min_run_sec > 0:
        for tm in range(3):
            for qr in range(4):
                for cb in range(5):
                    row = out[0, tm, qr, cb]
                    row[:min_run_sec] = 0.0
                    s = row.sum()
                    if s > 1e-12:
                        row /= s
                    else:
                        # Fallback to original row if everything was < min_run_sec
                        orig = dead_clk_pmf[0, tm, qr, cb]
                        out[0, tm, qr, cb] = orig / max(orig.sum(), 1e-15)
    return np.ascontiguousarray(out, dtype=np.float64)


@dataclass
class MatchupResult:
    queries: list[dict[str, Any]]
    w_post: np.ndarray | None
    conservation_max_err: float
    max_exploitability: float
    ot_stats: dict[str, float]
    n_t: int
    n_mode1_solved: int
    elapsed_sec: float


class Study1BSolver:
    """Reusable handle for Study 1B compiled C++20 + OpenMP stochastic game engine."""

    def __init__(
        self,
        kernel_path: Path = KERNEL_V3_PATH,
        ko_path: Path = KO_V3_PATH,
        pbp_path: Path = PBP_MASTER_PATH,
        lib_path: Path = LIB_PATH,
        min_run_dead_sec: int = 4,
    ) -> None:
        self.lib = _load_lib(lib_path)
        self.kernel_path = Path(kernel_path)
        self.ko_path = Path(ko_path)
        self.pbp_path = Path(pbp_path)
        self.min_run_dead_sec = int(min_run_dead_sec)

        with np.load(self.kernel_path) as z:
            self.kz: dict[str, np.ndarray] = {k: np.array(z[k]) for k in z.files}
        with open(self.ko_path, "rb") as f:
            self.ko_model: dict[str, Any] = pickle.load(f)

        self.spike_clk_pmf = calibrate_spike_clk_pmf(self.pbp_path)
        self.onside_legacy = calibrate_onside_stats(self.pbp_path, legacy=True)
        self.onside_dynamic = calibrate_onside_stats(self.pbp_path, legacy=False)
        # Strictly lagged onside tables for OOS_EXPANDING (max_season <= S - 1)
        self.onside_lagged: dict[int, dict[str, float]] = {
            2024: calibrate_onside_stats_lagged(self.pbp_path, max_season=2023, min_season=2017),
            2025: calibrate_onside_stats_lagged(self.pbp_path, max_season=2024, min_season=2024),
            2026: calibrate_onside_stats_lagged(self.pbp_path, max_season=2025, min_season=2024),
        }

        # Precompute cached FP64 design matrices for bootstrap draw reconstruction
        st_ydl = self.kz["state_ydl"]
        st_dn = self.kz["state_down"]
        st_tg = self.kz["state_togo"]
        n_st = len(st_ydl)
        self._grid_pre_X = np.vstack([
            build_feature_matrix(st_ydl, st_dn, st_tg, np.full(n_st, qr), include_box=False, include_qtr=True)
            for qr in range(4)
        ])
        self._grid_live_X = np.vstack([
            build_feature_matrix(st_ydl, st_dn, st_tg, np.full(n_st, qr), np.full(n_st, bt), True, True)
            for qr in range(4)
            for bt in range(3)
        ])
        self._grid_hurdle_X = np.vstack([
            build_feature_matrix(st_ydl, st_dn, st_tg, np.zeros(n_st), np.full(n_st, bt), True, False)
            for bt in range(3)
        ])

        # Precompute contiguous point-estimate arrays
        self._pt_dead_clk = sanitize_running_dead_clk_pmf(self.kz["dead_clk_pmf"], self.min_run_dead_sec)
        self._pt_base = self._prepare_base_arrays(m_idx=None)

        # Persistent C++ SolverWorkspace (lazy-allocated, thread-safe reuse)
        self._ws_lock = threading.Lock()
        self._ws: int | None = None

    def _ensure_workspace(self) -> int:
        if not self._ws:
            ptr = self.lib.create_workspace_c()
            if not ptr:
                raise RuntimeError("create_workspace_c returned NULL")
            self._ws = int(ptr)
        return self._ws

    def close(self) -> None:
        lock = getattr(self, "_ws_lock", None)
        lib = getattr(self, "lib", None)
        if lock is None or lib is None:
            return
        with lock:
            ws = getattr(self, "_ws", None)
            if ws:
                lib.destroy_workspace_c(ctypes.c_void_p(ws))
                self._ws = None

    def __enter__(self) -> Study1BSolver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def map_state(self, ydl: int, down: int, togo: int) -> tuple[list[int], list[float]]:
        st_buf = np.zeros(4, dtype=np.int32)
        w_buf = np.zeros(4, dtype=np.float64)
        n = int(self.lib.map_state_c(
            _ptr_i32(self._pt_base["ydl_grid"]),
            _ptr_i32(self._pt_base["togo_grid"]),
            _ptr_i32(self._pt_base["grid_to_state"]),
            int(ydl), int(down), int(togo),
            _ptr_i32(st_buf), _ptr_f64(w_buf),
        ))
        return st_buf[:n].tolist(), w_buf[:n].tolist()

    def state_index_exact(self, ydl: int, down: int, togo: int) -> int:
        sts, ws = self.map_state(ydl, down, togo)
        return sts[int(np.argmax(ws))]

    def solve_zero_sum_batch(
        self, M: np.ndarray, tol: float = 1e-11
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        M64 = np.ascontiguousarray(M, dtype=np.float64)
        N, m, n = M64.shape
        v_out = np.empty(N, dtype=np.float64)
        p_out = np.empty((N, m), dtype=np.float64)
        q_out = np.empty((N, n), dtype=np.float64)
        max_gap = ctypes.c_double(0.0)
        counts = (ctypes.c_int32 * 3)()
        self.lib.solve_zero_sum_batch_c(
            _ptr_f64(M64), N, m, n, float(tol),
            _ptr_f64(v_out), _ptr_f64(p_out), _ptr_f64(q_out),
            ctypes.byref(max_gap), counts,
        )
        stats = {
            "n_total": int(N),
            "n_saddle": int(counts[0]),
            "n_rm": int(counts[1]),
            "n_lp": int(counts[2]),
            "max_gap": float(max_gap.value),
        }
        return v_out, p_out, q_out, stats

    def compute_ot_wp(
        self,
        pregame_wp: float,
        total_line: float = 44.5,
        is_postseason: bool = False,
        reg_ot_both_poss: bool = False,
    ) -> dict[str, float]:
        wp0 = ctypes.c_double(0.0)
        pw = ctypes.c_double(0.0)
        pl = ctypes.c_double(0.0)
        pt = ctypes.c_double(0.0)
        self.lib.compute_ot_wp_c(
            float(pregame_wp), float(total_line),
            1 if is_postseason else 0,
            1 if reg_ot_both_poss else 0,
            ctypes.byref(wp0), ctypes.byref(pw), ctypes.byref(pl), ctypes.byref(pt),
        )
        return {
            "wp_tm0": float(wp0.value),
            "p_win": float(pw.value),
            "p_loss": float(pl.value),
            "p_tie": float(pt.value),
        }

    def _fg_slice_from_params(
        self, coef: np.ndarray, icpt: float, is_indoor: int, wind_eff: float
    ) -> np.ndarray:
        ydl = self.kz["ydl_grid"].astype(np.float64)
        h32 = np.maximum(0.0, ydl - 32.0) / 10.0
        h40 = np.maximum(0.0, ydl - 40.0) / 10.0
        ind = np.full_like(ydl, float(is_indoor))
        w = np.full_like(ydl, 0.0 if is_indoor else float(wind_eff) / 10.0)
        X = np.column_stack([ydl / 10.0, h32, h40, ind, w])
        return np.ascontiguousarray(predict_binary(X, coef, float(icpt)), dtype=np.float64)

    def _prepare_base_arrays(
        self,
        m_idx: int | None = None,
        is_indoor: int = 1,
        wind_mph: float = 0.0,
    ) -> dict[str, np.ndarray]:
        kz = self.kz
        arr: dict[str, np.ndarray] = {
            "ydl_grid": np.ascontiguousarray(kz["ydl_grid"], dtype=np.int32),
            "togo_grid": np.ascontiguousarray(kz["togo_grid"], dtype=np.int32),
            "state_ydl": np.ascontiguousarray(kz["state_ydl"], dtype=np.int32),
            "state_down": np.ascontiguousarray(kz["state_down"], dtype=np.int32),
            "state_togo": np.ascontiguousarray(kz["state_togo"], dtype=np.int32),
            "grid_to_state": np.ascontiguousarray(kz["grid_to_state"], dtype=np.int32),
            "run_neg_shape": np.ascontiguousarray(kz["run_neg_shape"], dtype=np.float64),
            "run_pos_shape": np.ascontiguousarray(kz["run_pos_shape"], dtype=np.float64),
            "pas_neg_shape": np.ascontiguousarray(kz["pas_neg_shape"], dtype=np.float64),
            "pas_pos_shape": np.ascontiguousarray(kz["pas_pos_shape"], dtype=np.float64),
            "p_off_pen_safety": np.ascontiguousarray(kz["p_off_pen_safety_grid"], dtype=np.float64),
            "fumble_shift_sup": np.ascontiguousarray(kz["fumble_shift_support"], dtype=np.int32),
            "punt_blk_outcomes": np.ascontiguousarray(kz["punt_blk_outcomes"], dtype=np.float64),
            "punt_blk_sup": np.ascontiguousarray(kz["punt_blk_shift_support"], dtype=np.int32),
            "punt_blk_pmf": np.ascontiguousarray(kz["punt_blk_shift_pmf"], dtype=np.float64),
            "punt_muff_out": np.ascontiguousarray(kz["punt_muff_outcomes"], dtype=np.float64),
            "punt_muff_net_pmf": np.ascontiguousarray(kz["punt_muff_net_pmf"], dtype=np.float64),
            "punt_clk_pmf": np.ascontiguousarray(kz["punt_clk_pmf"], dtype=np.float64),
            "fg_miss_opp_ydl": np.ascontiguousarray(kz["fg_miss_opp_ydl"], dtype=np.int32),
            "fg_blk_outcomes": np.ascontiguousarray(kz["fg_blk_outcomes"], dtype=np.float64),
            "fg_blk_sup": np.ascontiguousarray(kz["fg_blk_shift_support"], dtype=np.int32),
            "fg_blk_pmf": np.ascontiguousarray(kz["fg_blk_shift_pmf"], dtype=np.float64),
            "fg_pen_rates": np.ascontiguousarray(kz["fg_pen_rates"], dtype=np.float64),
            "fg_clk_pmf": np.ascontiguousarray(kz["fg_clk_pmf"], dtype=np.float64),
            "active_clk_run": np.ascontiguousarray(kz["active_clk_run_pmf"], dtype=np.float64),
            "active_clk_pas": np.ascontiguousarray(kz["active_clk_pas_pmf"], dtype=np.float64),
            "dead_clk_pen_pmf": np.ascontiguousarray(kz["dead_clk_pen_pmf"], dtype=np.float64),
            "spike_clk_pmf": self.spike_clk_pmf,
            "oob_stop_rates": np.ascontiguousarray(kz["oob_clock_stop_rates"], dtype=np.float64),
        }

        if m_idx is None:
            p_run_raw = np.ascontiguousarray(kz["p_run_live_grid"], dtype=np.float64)
            p_pas_raw = np.ascontiguousarray(kz["p_pas_live_grid"], dtype=np.float64)
            p_run_br = np.ascontiguousarray(kz["p_run_live_boxreg_grid"], dtype=np.float64) if "p_run_live_boxreg_grid" in kz else p_run_raw
            p_pas_br = np.ascontiguousarray(kz["p_pas_live_boxreg_grid"], dtype=np.float64) if "p_pas_live_boxreg_grid" in kz else p_pas_raw
            arr.update({
                "p_pre_grid": np.ascontiguousarray(kz["p_pre_grid"], dtype=np.float64),
                "p_box_grid": np.ascontiguousarray(kz["p_box_grid"], dtype=np.float64),
                "p_run_live": p_run_raw,
                "p_pas_live": p_pas_raw,
                "p_run_live_boxreg": p_run_br,
                "p_pas_live_boxreg": p_pas_br,
                "run_hurdles": np.ascontiguousarray(kz["run_hurdles"], dtype=np.float64),
                "pas_hurdles": np.ascontiguousarray(kz["pas_hurdles"], dtype=np.float64),
                "pen_off_pmf": np.ascontiguousarray(kz["pen_off_pmf"], dtype=np.float64),
                "pen_dpi_pmf": np.ascontiguousarray(kz["pen_dpi_pmf"], dtype=np.float64),
                "pen_nondpi_pmf": np.ascontiguousarray(kz["pen_nondpi_pmf"], dtype=np.float64),
                "pen_dpi_pass_grid": np.ascontiguousarray(kz["pen_dpi_pass_grid"], dtype=np.float64),
                "pen_autofd_rates": np.ascontiguousarray(kz["pen_autofd_rates"], dtype=np.float64),
                "int_spot_pmf": np.ascontiguousarray(kz["int_spot_pmf"], dtype=np.float64),
                "fumble_def_td": np.ascontiguousarray(kz["fumble_def_td_by_act"], dtype=np.float64),
                "fumble_shift_pmf": np.ascontiguousarray(kz["fumble_shift_pmf"], dtype=np.float64),
                "punt_p_blocked": np.ascontiguousarray(kz["punt_p_blocked"], dtype=np.float64),
                "punt_p_muff": np.ascontiguousarray(kz["punt_p_muff"], dtype=np.float64),
                "punt_p_pen_off": np.ascontiguousarray(kz["punt_p_pen_off"], dtype=np.float64),
                "punt_p_pen_def": np.ascontiguousarray(kz["punt_p_pen_def"], dtype=np.float64),
                "punt_p_tb_given_norm": np.ascontiguousarray(kz["punt_p_tb_given_norm"], dtype=np.float64),
                "punt_net_pmf": np.ascontiguousarray(kz["punt_net_pmf"], dtype=np.float64),
                "fg_blk_rate": np.ascontiguousarray(kz["fg_blocked_rate_grid"], dtype=np.float64),
                "fg_make": self._fg_slice_from_params(kz["fg_coef_frozen"], float(kz["fg_icpt_frozen"][0]), is_indoor, wind_mph),
                "pat_probs": np.ascontiguousarray(kz["pat_probs"], dtype=np.float64),
                "tpt_probs": np.ascontiguousarray(kz["tpt_probs"], dtype=np.float64),
                "dead_clk_pmf": self._pt_dead_clk,
            })
        else:
            b = reconstruct_boot_draw(kz, int(m_idx), self._grid_pre_X, self._grid_live_X, self._grid_hurdle_X)
            if "fg_blk_rate_grid_boot" in kz:
                fg_blk_r = np.ascontiguousarray(kz["fg_blk_rate_grid_boot"][m_idx], dtype=np.float64)
            else:
                fg_blk_r = np.full(72, float(kz["fg_blk_rate_boot"][m_idx]), dtype=np.float64)
            if "p_off_pen_safety_boot" in kz:
                p_ops_b = np.ascontiguousarray(kz["p_off_pen_safety_boot"][m_idx], dtype=np.float64)
            else:
                p_ops_b = np.ascontiguousarray(kz["p_off_pen_safety_grid"], dtype=np.float64)
            if "punt_p_tb_boot" in kz:
                punt_tb_b = np.ascontiguousarray(kz["punt_p_tb_boot"][m_idx], dtype=np.float64)
            else:
                punt_tb_b = np.ascontiguousarray(kz["punt_p_tb_given_norm"], dtype=np.float64)
            p_box_b = np.ascontiguousarray(b["p_box_grid"], dtype=np.float64)
            p_run_b = np.ascontiguousarray(b["p_run_live_grid"], dtype=np.float64)
            p_pas_b = np.ascontiguousarray(b["p_pas_live_grid"], dtype=np.float64)
            if "p_run_live_boxreg_grid" in kz:
                p_run_br_b = _apply_boxreg_delta_to_draw(p_run_b, p_box_b, kz["p_run_live_grid"], kz["p_run_live_boxreg_grid"], is_pass=False)
            else:
                p_run_br_b = p_run_b
            if "p_pas_live_boxreg_grid" in kz:
                p_pas_br_b = _apply_boxreg_delta_to_draw(p_pas_b, p_box_b, kz["p_pas_live_grid"], kz["p_pas_live_boxreg_grid"], is_pass=True)
            else:
                p_pas_br_b = p_pas_b
            arr.update({
                "p_pre_grid": np.ascontiguousarray(b["p_pre_grid"], dtype=np.float64),
                "p_box_grid": p_box_b,
                "p_run_live": p_run_b,
                "p_pas_live": p_pas_b,
                "p_run_live_boxreg": p_run_br_b,
                "p_pas_live_boxreg": p_pas_br_b,
                "p_off_pen_safety": p_ops_b,
                "run_hurdles": np.ascontiguousarray(b["run_hurdles"], dtype=np.float64),
                "pas_hurdles": np.ascontiguousarray(b["pas_hurdles"], dtype=np.float64),
                "pen_off_pmf": np.ascontiguousarray(kz["pen_off_pmf_boot"][m_idx], dtype=np.float64),
                "pen_dpi_pmf": np.ascontiguousarray(kz["pen_dpi_pmf_boot"][m_idx], dtype=np.float64),
                "pen_nondpi_pmf": np.ascontiguousarray(kz["pen_nondpi_pmf_boot"][m_idx], dtype=np.float64),
                "pen_dpi_pass_grid": np.ascontiguousarray(kz["pen_dpi_pass_boot"][m_idx], dtype=np.float64),
                "pen_autofd_rates": np.ascontiguousarray(kz["pen_autofd_boot"][m_idx], dtype=np.float64),
                "int_spot_pmf": np.ascontiguousarray(kz["int_spot_pmf_boot"][m_idx], dtype=np.float64),
                "fumble_def_td": np.ascontiguousarray(kz["fum_def_td_boot"][m_idx], dtype=np.float64),
                "fumble_shift_pmf": np.ascontiguousarray(kz["fum_shift_pmf_boot"][m_idx], dtype=np.float64),
                "punt_p_blocked": np.ascontiguousarray(kz["punt_p_blk_boot"][m_idx], dtype=np.float64),
                "punt_p_muff": np.ascontiguousarray(kz["punt_p_muff_boot"][m_idx], dtype=np.float64),
                "punt_p_pen_off": np.ascontiguousarray(kz["punt_p_poff_boot"][m_idx], dtype=np.float64),
                "punt_p_pen_def": np.ascontiguousarray(kz["punt_p_pdef_boot"][m_idx], dtype=np.float64),
                "punt_p_tb_given_norm": punt_tb_b,
                "punt_net_pmf": np.ascontiguousarray(kz["punt_net_pmf_boot"][m_idx], dtype=np.float64),
                "fg_blk_rate": fg_blk_r,
                "fg_make": self._fg_slice_from_params(kz["fg_coef_boot"][m_idx], float(kz["fg_icpt_boot"][m_idx]), is_indoor, wind_mph),
                "pat_probs": np.ascontiguousarray(kz["pat_probs_boot"][m_idx], dtype=np.float64),
                "tpt_probs": np.ascontiguousarray(kz["tpt_probs_boot"][m_idx], dtype=np.float64),
                "dead_clk_pmf": sanitize_running_dead_clk_pmf(kz["dead_clk_pmf_boot"][m_idx], self.min_run_dead_sec),
            })
        return arr

    def solve_matchup(
        self,
        pregame_wp: float = 0.50,
        total_line: float = 44.5,
        kickoff_regime: str = "legacy_tb25",
        solver_mode: int = 0,
        t_max_sec: int = 720,
        dt_mode: int = 0,
        is_postseason: bool = False,
        reg_ot_both_poss: bool = False,
        enable_slide: bool = False,
        enable_concede_td: bool = False,
        enable_10s_runoff: bool = True,
        enable_onside: bool = True,
        onside_p_rec: float | None = None,
        off_to_delay: int = 2,
        def_to_delay: int = 3,
        lambda_kl: float = 0.0,
        p_td_concede: float = 0.90,
        # Unified slide stop-at-1 probability (alias: p_slide_stop_at_1 overrides p_slide_counter when provided)
        p_slide_counter: float = 0.95,
        p_slide_stop_at_1: float | None = None,
        slide_decel_loss_prob: float = 0.0,
        off_pass_logit_adj: tuple[float, float] = (0.0, 0.0),
        off_run_logit_adj: tuple[float, float] = (0.0, 0.0),
        fg_logit_adj: tuple[float, float] = (0.0, 0.0),
        is_indoor: int = 1,
        wind_mph: float = 0.0,
        m_idx: int | None = None,
        queries: list[dict[str, Any]] | None = None,
        export_w_post: bool = False,
        n_threads: int = 0,
        nash_tol: float = 1e-11,
        use_fp32: bool = True,
        use_fresh_workspace: bool = False,
        blend_offgrid: bool = True,
        use_boxreg: bool | None = None,
    ) -> MatchupResult:
        import time

        t0 = time.perf_counter()
        arr = self._pt_base if (m_idx is None and is_indoor == 1 and wind_mph == 0.0) else self._prepare_base_arrays(m_idx, is_indoor, wind_mph)
        eff_boxreg = (int(solver_mode) == 1) if use_boxreg is None else bool(use_boxreg)
        p_run_use = arr["p_run_live_boxreg"] if eff_boxreg else arr["p_run_live"]
        p_pas_use = arr["p_pas_live_boxreg"] if eff_boxreg else arr["p_pas_live"]
        ko_r = self.ko_model["regimes"][kickoff_regime]
        ko_aim = np.ascontiguousarray(ko_r["P_aim_sec_ydl"], dtype=np.float64)
        ons = self.onside_legacy if kickoff_regime == "legacy_tb25" else self.onside_dynamic
        p_ons = float(ons["p_rec"]) if onside_p_rec is None else float(onside_p_rec)
        eff_p_slide_stop = float(p_slide_counter if p_slide_stop_at_1 is None else p_slide_stop_at_1)
        eff_p_slide_stop = float(np.clip(eff_p_slide_stop, 0.0, 1.0))
        eff_slide_decel = float(np.clip(slide_decel_loss_prob, 0.0, 1.0))

        inp = _SolverInputs(
            ydl_grid=_ptr_i32(arr["ydl_grid"]),
            togo_grid=_ptr_i32(arr["togo_grid"]),
            state_ydl=_ptr_i32(arr["state_ydl"]),
            state_down=_ptr_i32(arr["state_down"]),
            state_togo=_ptr_i32(arr["state_togo"]),
            grid_to_state=_ptr_i32(arr["grid_to_state"]),
            p_pre_grid=_ptr_f64(arr["p_pre_grid"]),
            p_box_grid=_ptr_f64(arr["p_box_grid"]),
            p_run_live_t0=_ptr_f64(p_run_use),
            p_pas_live_t0=_ptr_f64(p_pas_use),
            p_run_live_t1=_ptr_f64(None),
            p_pas_live_t1=_ptr_f64(None),
            run_hurdles_t0=_ptr_f64(arr["run_hurdles"]),
            pas_hurdles_t0=_ptr_f64(arr["pas_hurdles"]),
            run_hurdles_t1=_ptr_f64(None),
            pas_hurdles_t1=_ptr_f64(None),
            run_neg_shape=_ptr_f64(arr["run_neg_shape"]),
            run_pos_shape=_ptr_f64(arr["run_pos_shape"]),
            pas_neg_shape=_ptr_f64(arr["pas_neg_shape"]),
            pas_pos_shape=_ptr_f64(arr["pas_pos_shape"]),
            p_off_pen_safety=_ptr_f64(arr["p_off_pen_safety"]),
            pen_off_pmf=_ptr_f64(arr["pen_off_pmf"]),
            pen_dpi_pmf=_ptr_f64(arr["pen_dpi_pmf"]),
            pen_nondpi_pmf=_ptr_f64(arr["pen_nondpi_pmf"]),
            pen_dpi_pass_grid=_ptr_f64(arr["pen_dpi_pass_grid"]),
            pen_autofd_rates=_ptr_f64(arr["pen_autofd_rates"]),
            int_spot_pmf=_ptr_f64(arr["int_spot_pmf"]),
            fumble_def_td=_ptr_f64(arr["fumble_def_td"]),
            fumble_shift_sup=_ptr_i32(arr["fumble_shift_sup"]),
            fumble_shift_pmf=_ptr_f64(arr["fumble_shift_pmf"]),
            punt_p_blocked=_ptr_f64(arr["punt_p_blocked"]),
            punt_p_muff=_ptr_f64(arr["punt_p_muff"]),
            punt_p_pen_off=_ptr_f64(arr["punt_p_pen_off"]),
            punt_p_pen_def=_ptr_f64(arr["punt_p_pen_def"]),
            punt_p_tb_given_norm=_ptr_f64(arr["punt_p_tb_given_norm"]),
            punt_net_pmf=_ptr_f64(arr["punt_net_pmf"]),
            punt_blk_outcomes=_ptr_f64(arr["punt_blk_outcomes"]),
            punt_blk_sup=_ptr_i32(arr["punt_blk_sup"]),
            punt_blk_pmf=_ptr_f64(arr["punt_blk_pmf"]),
            punt_muff_out=_ptr_f64(arr["punt_muff_out"]),
            punt_muff_net_pmf=_ptr_f64(arr["punt_muff_net_pmf"]),
            punt_clk_pmf=_ptr_f64(arr["punt_clk_pmf"]),
            fg_make_t0=_ptr_f64(arr["fg_make"]),
            fg_make_t1=_ptr_f64(None),
            fg_miss_opp_ydl=_ptr_i32(arr["fg_miss_opp_ydl"]),
            fg_blk_rate=_ptr_f64(arr["fg_blk_rate"]),
            fg_blk_outcomes=_ptr_f64(arr["fg_blk_outcomes"]),
            fg_blk_sup=_ptr_i32(arr["fg_blk_sup"]),
            fg_blk_pmf=_ptr_f64(arr["fg_blk_pmf"]),
            fg_pen_rates=_ptr_f64(arr["fg_pen_rates"]),
            fg_clk_pmf=_ptr_f64(arr["fg_clk_pmf"]),
            pat_probs=_ptr_f64(arr["pat_probs"]),
            tpt_probs=_ptr_f64(arr["tpt_probs"]),
            active_clk_run=_ptr_f64(arr["active_clk_run"]),
            active_clk_pas=_ptr_f64(arr["active_clk_pas"]),
            dead_clk_pmf=_ptr_f64(arr["dead_clk_pmf"]),
            dead_clk_pen_pmf=_ptr_f64(arr["dead_clk_pen_pmf"]),
            spike_clk_pmf=_ptr_f64(arr["spike_clk_pmf"]),
            oob_stop_rates=_ptr_f64(arr["oob_stop_rates"]),
            ko_p_aim_sec_ydl=_ptr_f64(ko_aim),
            ko_p_ret_td=float(ko_r["p_ret_td"]),
            ko_p_fum_lost=float(ko_r["p_fum_lost"]),
            ko_tb_ydl=int(ko_r["tb_ydl"]),
            ko_ret_td_sec=int(round(self.ko_model["ret_td_clock_sec"])),
            ko_fum_rec_ydl=int(self.ko_model["fumble_rec_ydl"]),
            ko_fum_sec=int(round(self.ko_model["fumble_clock_sec"])),
            onside_p_rec=p_ons,
            onside_rec_ydl=int(ons["rec_ydl"]),
            onside_fail_opp_ydl=int(ons["fail_opp_ydl"]),
            onside_clock_sec=int(ons["clock_sec"]),
            p_slide_stop_at_1=eff_p_slide_stop,
            slide_decel_loss_prob=eff_slide_decel,
        )

        cfg = _SolverConfig(
            solver_mode=int(solver_mode),
            dt_mode=int(dt_mode),
            t_max_sec=int(t_max_sec),
            is_postseason=1 if is_postseason else 0,
            reg_ot_both_poss=1 if reg_ot_both_poss else 0,
            enable_slide=1 if enable_slide else 0,
            enable_concede_td=1 if enable_concede_td else 0,
            enable_10s_runoff=1 if enable_10s_runoff else 0,
            enable_onside=1 if enable_onside else 0,
            off_to_delay=int(off_to_delay),
            def_to_delay=int(def_to_delay),
            n_threads=int(n_threads),
            use_fp32=1 if use_fp32 else 0,
            pregame_wp=float(pregame_wp),
            total_line=float(total_line),
            lambda_kl=float(lambda_kl),
            p_td_concede=float(p_td_concede),
            p_slide_counter=eff_p_slide_stop,
            off_pass_logit_adj=(ctypes.c_double * 2)(float(off_pass_logit_adj[0]), float(off_pass_logit_adj[1])),
            off_run_logit_adj=(ctypes.c_double * 2)(float(off_run_logit_adj[0]), float(off_run_logit_adj[1])),
            fg_logit_adj=(ctypes.c_double * 2)(float(fg_logit_adj[0]), float(fg_logit_adj[1])),
            nash_tol=float(nash_tol),
        )

        q_list = queries or []
        n_q_orig = len(q_list)
        q_groups: list[list[tuple[int, float]]] = []
        q_expanded: list[dict[str, Any]] = []
        n_st = len(self.kz["state_ydl"])
        if n_q_orig > 0:
            for i, q in enumerate(q_list):
                team = int(q.get("team", 0))
                t_sec_q = int(q["t_sec"])
                sd_q = int(q["sd"])
                o_to = int(q["o_to"])
                d_to = int(q["d_to"])
                if team not in (0, 1):
                    raise ValueError(f"Query[{i}] team={team} out of valid range [0, 1]")
                if t_sec_q < 0:
                    raise ValueError(f"Query[{i}] t_sec={t_sec_q} must be >= 0")
                if not (0 <= o_to <= 3):
                    raise ValueError(f"Query[{i}] o_to={o_to} out of valid range [0, 3]")
                if not (0 <= d_to <= 3):
                    raise ValueError(f"Query[{i}] d_to={d_to} out of valid range [0, 3]")
                if "st" in q:
                    sts, ws = [int(q["st"])], [1.0]
                elif blend_offgrid:
                    sts, ws = self.map_state(q["ydl"], q["down"], q["togo"])
                else:
                    sts, ws = [self.state_index_exact(q["ydl"], q["down"], q["togo"])], [1.0]
                grp: list[tuple[int, float]] = []
                for st_k, w_k in zip(sts, ws):
                    if not (0 <= st_k < n_st):
                        raise ValueError(f"Query[{i}] st={st_k} out of valid range [0, {n_st - 1}]")
                    grp.append((len(q_expanded), float(w_k)))
                    q_expanded.append({
                        "team": team,
                        "t_sec": t_sec_q,
                        "sd": sd_q,
                        "o_to": o_to,
                        "d_to": d_to,
                        "st": st_k,
                    })
                q_groups.append(grp)
        n_q = len(q_expanded)
        if n_q > 0:
            q_arr = (_QueryRow * n_q)()
            qo_arr = (_QueryOut * n_q)()
            for i, qe in enumerate(q_expanded):
                q_arr[i] = _QueryRow(
                    team=qe["team"],
                    t_sec=qe["t_sec"],
                    sd=qe["sd"],
                    o_to=qe["o_to"],
                    d_to=qe["d_to"],
                    st=qe["st"],
                )
            q_ptr = ctypes.cast(q_arr, ctypes.POINTER(_QueryRow))
            qo_ptr = ctypes.cast(qo_arr, ctypes.POINTER(_QueryOut))
        else:
            q_arr = None
            qo_arr = None
            q_ptr = ctypes.POINTER(_QueryRow)()
            qo_ptr = ctypes.POINTER(_QueryOut)()

        if dt_mode == 1 or t_max_sec <= 120:
            n_t = int(t_max_sec) + 1
        elif dt_mode == 2 or t_max_sec <= 360:
            n_t = 121 + (int(t_max_sec) - 120) // 2
        else:
            n_t = 241 + (int(t_max_sec) - 360) // 6
        w_post = np.empty((2, n_t, N_SD, N_TO), dtype=np.float64) if export_w_post else None
        cons_err = ctypes.c_double(0.0)
        max_exp = ctypes.c_double(0.0)
        stats_arr = np.zeros(8, dtype=np.float64)

        if use_fresh_workspace:
            rc = self.lib.solve_clock_game_c(
                ctypes.byref(inp),
                ctypes.byref(cfg),
                q_ptr,
                n_q,
                qo_ptr,
                _ptr_f64(w_post),
                ctypes.byref(cons_err),
                ctypes.byref(max_exp),
                _ptr_f64(stats_arr),
            )
        else:
            with self._ws_lock:
                ws = self._ensure_workspace()
                rc = self.lib.solve_clock_game_ws_c(
                    ctypes.c_void_p(ws),
                    ctypes.byref(inp),
                    ctypes.byref(cfg),
                    q_ptr,
                    n_q,
                    qo_ptr,
                    _ptr_f64(w_post),
                    ctypes.byref(cons_err),
                    ctypes.byref(max_exp),
                    _ptr_f64(stats_arr),
                )
        if rc != 0:
            raise RuntimeError(f"solve_clock_game_c returned error code {rc}")

        def _blend_masked(vals: list[float], ws: list[float]) -> float:
            """Weighted blend over legal entries only (masks -1.0 illegal-action sentinels)."""
            w_sum = 0.0
            acc = 0.0
            for v, w in zip(vals, ws):
                if v >= 0.0 and w > 0.0:
                    acc += w * v
                    w_sum += w
            return (acc / w_sum) if w_sum > 0.0 else -1.0

        parsed_q: list[dict[str, Any]] = []
        for i in range(n_q_orig):
            grp = q_groups[i]
            if len(grp) == 1:
                o = qo_arr[grp[0][0]]
                v_stop = float(o.v_stop)
                v_run = float(o.v_run)
                q_stop = np.array(list(o.q_stop), dtype=np.float64)
                pi_off = np.array(list(o.pi_off), dtype=np.float64)
                pi_def = np.array(list(o.pi_def), dtype=np.float64)
                v_run_off = np.array(list(o.v_run_off), dtype=np.float64)
                def_to_prob = float(o.def_to_prob)
                exploit_gap = float(o.exploit_gap)
                xp_wp = float(o.xp_wp)
                tpt_wp = float(o.tpt_wp)
                pat_choice_wp = float(o.pat_choice_wp)
                onside_wp = float(o.onside_wp)
            else:
                idxs = [g[0] for g in grp]
                ws = [g[1] for g in grp]
                os_l = [qo_arr[idx] for idx in idxs]
                v_stop = float(sum(w * o.v_stop for w, o in zip(ws, os_l)))
                v_run = float(sum(w * o.v_run for w, o in zip(ws, os_l)))
                q_stop = np.array([_blend_masked([float(o.q_stop[a]) for o in os_l], ws) for a in range(N_ACT)], dtype=np.float64)
                pi_off = np.array([sum(w * float(o.pi_off[a]) for w, o in zip(ws, os_l)) for a in range(N_ACT)], dtype=np.float64)
                pi_def = np.array([sum(w * float(o.pi_def[j]) for w, o in zip(ws, os_l)) for j in range(4)], dtype=np.float64)
                v_run_off = np.array([_blend_masked([float(o.v_run_off[k]) for o in os_l], ws) for k in range(5)], dtype=np.float64)
                def_to_prob = float(sum(w * float(o.def_to_prob) for w, o in zip(ws, os_l)))
                exploit_gap = float(max(float(o.exploit_gap) for o in os_l))
                xp_wp = float(sum(w * float(o.xp_wp) for w, o in zip(ws, os_l)))
                tpt_wp = float(sum(w * float(o.tpt_wp) for w, o in zip(ws, os_l)))
                pat_choice_wp = float(max(xp_wp, tpt_wp))
                onside_wp = float(sum(w * float(o.onside_wp) for w, o in zip(ws, os_l)))
            q_stop, pi_off, best_act, best_run_act = enforce_query_legality(
                q_stop, pi_off, v_run_off,
                ydl=int(q_list[i]["ydl"]),
                enable_slide=bool(enable_slide),
                solver_mode=int(solver_mode),
            )
            parsed_q.append({
                **q_list[i],
                "v_stop": v_stop,
                "v_run": v_run,
                "q_stop": {ACT_NAMES[a]: float(q_stop[a]) for a in range(N_ACT)},
                "best_action": best_act,
                "pi_off": {ACT_NAMES[a]: float(pi_off[a]) for a in range(N_ACT)},
                "pi_def": {DEF_NAMES[j]: float(pi_def[j]) for j in range(4)},
                "v_run_off": {RUN_OFF_NAMES[k]: float(v_run_off[k]) for k in range(5)},
                "best_run_action": best_run_act,
                "def_to_prob": def_to_prob,
                "exploit_gap": exploit_gap,
                "xp_wp": xp_wp,
                "tpt_wp": tpt_wp,
                "pat_choice_wp": pat_choice_wp,
                "pat_choice": "2pt" if tpt_wp > xp_wp else "xp",
                "onside_wp": onside_wp,
            })

        return MatchupResult(
            queries=parsed_q,
            w_post=w_post,
            conservation_max_err=float(cons_err.value),
            max_exploitability=float(max_exp.value),
            ot_stats={
                "wp_tm0": float(stats_arr[0]),
                "p_win": float(stats_arr[1]),
                "p_loss": float(stats_arr[2]),
                "p_tie": float(stats_arr[3]),
            },
            n_t=int(stats_arr[5]),
            n_mode1_solved=int(stats_arr[4]),
            elapsed_sec=time.perf_counter() - t0,
        )

    def batch_solve_games(
        self,
        specs: list[dict[str, Any]],
        n_workers: int = 1,
        omp_threads: int | None = None,
    ) -> list[MatchupResult]:
        if not specs:
            return []
        if n_workers <= 1 or len(specs) == 1:
            return [self.solve_matchup(**sp) for sp in specs]
        import multiprocessing as mp

        import os

        n_w = min(int(n_workers), len(specs))
        n_cores = os.cpu_count() or 16
        t_per = max(1, n_cores // n_w) if omp_threads is None else max(1, int(omp_threads))
        init_args = (
            str(self.kernel_path),
            str(self.ko_path),
            str(self.pbp_path),
            str(LIB_PATH),
            int(self.min_run_dead_sec),
            t_per,
        )
        # Ensure each spec requests at most t_per OpenMP threads (zero oversubscription!)
        work = [{**sp, "n_threads": t_per} for sp in specs]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w, initializer=_batch_worker_init, initargs=init_args) as pool:
            return pool.map(_batch_worker_run, work)


_WORKER_SOLVER: Study1BSolver | None = None


def _batch_worker_init(
    kernel_path: str,
    ko_path: str,
    pbp_path: str,
    lib_path: str,
    min_run_dead_sec: int,
    omp_threads: int,
) -> None:
    import os

    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_SOLVER
    _WORKER_SOLVER = Study1BSolver(
        kernel_path=Path(kernel_path),
        ko_path=Path(ko_path),
        pbp_path=Path(pbp_path),
        lib_path=Path(lib_path),
        min_run_dead_sec=min_run_dead_sec,
    )


def _batch_worker_run(spec: dict[str, Any]) -> MatchupResult:
    assert _WORKER_SOLVER is not None
    return _WORKER_SOLVER.solve_matchup(**spec)
