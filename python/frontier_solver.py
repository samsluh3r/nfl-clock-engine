"""Python ctypes wrapper for Study 4B C++20 5-Channel Lagrangian Frontier Solver.

Loads `cpp/libfrontier_solver.so` and pairs with `cpp/libclock_solver.so`'s
`extract_frozen_terminals_c` so continuation drives are strictly frozen at
`lambda = 0`.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from src.study1b_solver import (
    ACT_NAMES,
    N_TO,
    RUN_OFF_NAMES,
    Study1BSolver,
    _ptr_f64,
    _ptr_i32,
    _QueryOut,
    _QueryRow,
    _SolverConfig,
    _SolverInputs,
)

ROOT = Path(__file__).resolve().parents[2]
FRONTIER_LIB_PATH = ROOT / "cpp" / "libfrontier_solver.so"

REGIME_NORMAL_BOX = 0
REGIME_NASH_BOX_CONCEDE = 1
REGIME_PROTECT_STICKS_BDB = 2

DEF_MODE_LOCKED_D0 = 0
DEF_MODE_STACKELBERG_BR = 1

POLICY_BELLMAN_OPT = 0
POLICY_EQUAL_CAP_HURRY = 1
POLICY_EQUAL_CAP_NORMAL = 2
POLICY_EQUAL_CAP_BLEED = 3
POLICY_EQUAL_CAP_SCORE_FIRST = 4
POLICY_STATIC_NO_TO_NO_SPIKE = 5
POLICY_NORMAL_NO_CAP = 6

EQUAL_CAP_NAMES = (
    "Bellman_Optimal",
    "EqualCap_HurryUp",
    "EqualCap_NormalTempo",
    "EqualCap_Bleed",
    "EqualCap_ScoreFirst",
    "StaticScript_NoTO_NoSpike",
    "NormalTempo_NoTO_NoSpike_NoSlide",
)


SOLVER_VERSION = "v3.2_48lam_m5_p25_dive1_exact_pen_ro"


def default_lambda_grid() -> np.ndarray:
    """Zero-waste 48-lambda grid (exact 3 AVX-512 B=16 batches) spanning [-5.0, +25.0].
    Includes tail anchors (-5.0, +5.0, +10.0, +15.0, +25.0), dense spacing across [-0.10, +0.10],
    exact 0.0, and strictly ascending order.
    """
    neg_tail = [-5.0, -2.0, -1.0, -0.75, -0.50, -0.40, -0.30, -0.25, -0.20, -0.15, -0.12]
    core = [
        -0.10, -0.08, -0.06, -0.05, -0.04, -0.03, -0.02, -0.01, -0.005,
        0.0,
        0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10,
    ]
    pos_tail = [0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 15.0, 25.0]
    arr = np.ascontiguousarray(neg_tail + core + pos_tail, dtype=np.float64)
    assert len(arr) == 48 and np.any(arr == 0.0) and np.all(np.diff(arr) > 0), f"Bad 48-lambda grid: len={len(arr)}"
    return arr


def query_action_legal_mask(ydl: int, enable_slide: bool = True) -> np.ndarray:
    """Exact C++ action legality mask at raw integer query yardline."""
    yi = int(ydl)
    en_sl = bool(enable_slide)
    return np.array([
        True,                     # 0: run
        True,                     # 1: pass
        yi <= 60,                 # 2: fg
        True,                     # 3: punt
        yi <= 95,                 # 4: kneel
        en_sl and 2 <= yi <= 15,  # 5: slide
        en_sl and yi == 1,        # 6: dive1
    ], dtype=bool)


# =============================================================================
# C-ABI Struct Mirrors (must match cpp/frontier_solver.cpp verbatim)
# =============================================================================
class _FrontierConfig(ctypes.Structure):
    _fields_ = [
        ("regime", ctypes.c_int32),
        ("defense_mode", ctypes.c_int32),
        ("policy_mode", ctypes.c_int32),
        ("static_tempo", ctypes.c_int32),
        ("static_fg4_ydl", ctypes.c_int32),
        ("static_t_slide", ctypes.c_int32),
        ("static_kneel_y", ctypes.c_int32),
        ("static_kneel_t", ctypes.c_int32),
        ("static_p_pass", ctypes.c_double),
        ("t_max_sec", ctypes.c_int32),
        ("dt_mode", ctypes.c_int32),
        ("max_o_to", ctypes.c_int32),
        ("max_d_to", ctypes.c_int32),
        ("enable_slide", ctypes.c_int32),
        ("enable_concede_td", ctypes.c_int32),
        ("enable_10s_runoff", ctypes.c_int32),
        ("off_to_delay", ctypes.c_int32),
        ("def_to_delay", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("lambda_kl", ctypes.c_double),
        ("p_td_concede", ctypes.c_double),
        ("p_slide_stop_at_1", ctypes.c_double),
    ]


class _FrozenSdTerminals(ctypes.Structure):
    _fields_ = [
        ("sd", ctypes.c_int32),
        ("n_t", ctypes.c_int32),
        ("ot_wp0", ctypes.c_double),
        ("w_post_td", ctypes.POINTER(ctypes.c_double)),
        ("w_post_fg", ctypes.POINTER(ctypes.c_double)),
        ("w_post_saf", ctypes.POINTER(ctypes.c_double)),
        ("v_opp_td", ctypes.POINTER(ctypes.c_double)),
        ("v_opp_1st10", ctypes.POINTER(ctypes.c_double)),
    ]


class _BdbParams(ctypes.Structure):
    _fields_ = [
        ("use_bdb", ctypes.c_int32),
        ("bdb_ydl_max", ctypes.c_int32),
        ("base_comp", ctypes.c_double),
        ("base_oob_given_comp", ctypes.c_double),
        ("base_exp15", ctypes.c_double),
        ("base_exp15_1h", ctypes.c_double),
        ("base_int_2h", ctypes.c_double),
        ("base_int_1h", ctypes.c_double),
        ("delta_oob_cut", ctypes.c_double),
        ("delta_explosive_cut", ctypes.c_double),
        ("delta_short_yield", ctypes.c_double),
    ]


class _FrontierQuery(ctypes.Structure):
    _fields_ = [
        ("t_sec", ctypes.c_int32),
        ("o_to", ctypes.c_int32),
        ("d_to", ctypes.c_int32),
        ("st", ctypes.c_int32),
    ]


def _ti_count(t_max_sec: int, dt_mode: int) -> int:
    t = int(min(max(t_max_sec, 0), 720))
    if dt_mode == 1 or t <= 120:
        return t + 1
    if dt_mode == 2 or t <= 360:
        return 121 + (t - 120) // 2
    return 241 + (t - 360) // 6


def build_solver_inputs(
    solver: Study1BSolver,
    arr_t0: dict[str, np.ndarray],
    arr_t1: dict[str, np.ndarray] | None = None,
    *,
    kickoff_regime: str = "dynamic_tb35_pooled",
    p_slide_stop_at_1: float = 0.80,
    slide_decel_loss_prob: float = 0.0,
    use_boxreg: bool = False,
) -> tuple[_SolverInputs, dict[str, Any]]:
    """Build `_SolverInputs` retaining numpy refs so buffers stay alive during C call."""
    ko_r = solver.ko_model["regimes"][kickoff_regime]
    ko_aim = np.ascontiguousarray(ko_r["P_aim_sec_ydl"], dtype=np.float64)
    ons = solver.onside_legacy if kickoff_regime == "legacy_tb25" else solver.onside_dynamic
    has_t1 = arr_t1 is not None

    r_key = "p_run_live_boxreg" if (use_boxreg and "p_run_live_boxreg" in arr_t0) else "p_run_live"
    p_key = "p_pas_live_boxreg" if (use_boxreg and "p_pas_live_boxreg" in arr_t0) else "p_pas_live"
    p_run0 = np.ascontiguousarray(arr_t0[r_key], dtype=np.float64)
    p_pas0 = np.ascontiguousarray(arr_t0[p_key], dtype=np.float64)
    p_run1 = np.ascontiguousarray(arr_t1[r_key], dtype=np.float64) if has_t1 else None
    p_pas1 = np.ascontiguousarray(arr_t1[p_key], dtype=np.float64) if has_t1 else None

    keep = {"ko_aim": ko_aim, "p_run0": p_run0, "p_pas0": p_pas0, "p_run1": p_run1, "p_pas1": p_pas1}

    inp = _SolverInputs(
        ydl_grid=_ptr_i32(arr_t0["ydl_grid"]),
        togo_grid=_ptr_i32(arr_t0["togo_grid"]),
        state_ydl=_ptr_i32(arr_t0["state_ydl"]),
        state_down=_ptr_i32(arr_t0["state_down"]),
        state_togo=_ptr_i32(arr_t0["state_togo"]),
        grid_to_state=_ptr_i32(arr_t0["grid_to_state"]),
        p_pre_grid=_ptr_f64(arr_t0["p_pre_grid"]),
        p_box_grid=_ptr_f64(arr_t0["p_box_grid"]),
        p_run_live_t0=_ptr_f64(p_run0),
        p_pas_live_t0=_ptr_f64(p_pas0),
        p_run_live_t1=_ptr_f64(p_run1),
        p_pas_live_t1=_ptr_f64(p_pas1),
        run_hurdles_t0=_ptr_f64(arr_t0["run_hurdles"]),
        pas_hurdles_t0=_ptr_f64(arr_t0["pas_hurdles"]),
        run_hurdles_t1=_ptr_f64(arr_t1["run_hurdles"]) if has_t1 else _ptr_f64(None),
        pas_hurdles_t1=_ptr_f64(arr_t1["pas_hurdles"]) if has_t1 else _ptr_f64(None),
        run_neg_shape=_ptr_f64(arr_t0["run_neg_shape"]),
        run_pos_shape=_ptr_f64(arr_t0["run_pos_shape"]),
        pas_neg_shape=_ptr_f64(arr_t0["pas_neg_shape"]),
        pas_pos_shape=_ptr_f64(arr_t0["pas_pos_shape"]),
        p_off_pen_safety=_ptr_f64(arr_t0["p_off_pen_safety"]),
        pen_off_pmf=_ptr_f64(arr_t0["pen_off_pmf"]),
        pen_dpi_pmf=_ptr_f64(arr_t0["pen_dpi_pmf"]),
        pen_nondpi_pmf=_ptr_f64(arr_t0["pen_nondpi_pmf"]),
        pen_dpi_pass_grid=_ptr_f64(arr_t0["pen_dpi_pass_grid"]),
        pen_autofd_rates=_ptr_f64(arr_t0["pen_autofd_rates"]),
        int_spot_pmf=_ptr_f64(arr_t0["int_spot_pmf"]),
        fumble_def_td=_ptr_f64(arr_t0["fumble_def_td"]),
        fumble_shift_sup=_ptr_i32(arr_t0["fumble_shift_sup"]),
        fumble_shift_pmf=_ptr_f64(arr_t0["fumble_shift_pmf"]),
        punt_p_blocked=_ptr_f64(arr_t0["punt_p_blocked"]),
        punt_p_muff=_ptr_f64(arr_t0["punt_p_muff"]),
        punt_p_pen_off=_ptr_f64(arr_t0["punt_p_pen_off"]),
        punt_p_pen_def=_ptr_f64(arr_t0["punt_p_pen_def"]),
        punt_p_tb_given_norm=_ptr_f64(arr_t0["punt_p_tb_given_norm"]),
        punt_net_pmf=_ptr_f64(arr_t0["punt_net_pmf"]),
        punt_blk_outcomes=_ptr_f64(arr_t0["punt_blk_outcomes"]),
        punt_blk_sup=_ptr_i32(arr_t0["punt_blk_sup"]),
        punt_blk_pmf=_ptr_f64(arr_t0["punt_blk_pmf"]),
        punt_muff_out=_ptr_f64(arr_t0["punt_muff_out"]),
        punt_muff_net_pmf=_ptr_f64(arr_t0["punt_muff_net_pmf"]),
        punt_clk_pmf=_ptr_f64(arr_t0["punt_clk_pmf"]),
        fg_make_t0=_ptr_f64(arr_t0["fg_make"]),
        fg_make_t1=_ptr_f64(arr_t1["fg_make"]) if has_t1 else _ptr_f64(None),
        fg_miss_opp_ydl=_ptr_i32(arr_t0["fg_miss_opp_ydl"]),
        fg_blk_rate=_ptr_f64(arr_t0["fg_blk_rate"]),
        fg_blk_outcomes=_ptr_f64(arr_t0["fg_blk_outcomes"]),
        fg_blk_sup=_ptr_i32(arr_t0["fg_blk_sup"]),
        fg_blk_pmf=_ptr_f64(arr_t0["fg_blk_pmf"]),
        fg_pen_rates=_ptr_f64(arr_t0["fg_pen_rates"]),
        fg_clk_pmf=_ptr_f64(arr_t0["fg_clk_pmf"]),
        pat_probs=_ptr_f64(arr_t0["pat_probs"]),
        tpt_probs=_ptr_f64(arr_t0["tpt_probs"]),
        active_clk_run=_ptr_f64(arr_t0["active_clk_run"]),
        active_clk_pas=_ptr_f64(arr_t0["active_clk_pas"]),
        dead_clk_pmf=_ptr_f64(arr_t0["dead_clk_pmf"]),
        dead_clk_pen_pmf=_ptr_f64(arr_t0["dead_clk_pen_pmf"]),
        spike_clk_pmf=_ptr_f64(arr_t0["spike_clk_pmf"]),
        oob_stop_rates=_ptr_f64(arr_t0["oob_stop_rates"]),
        ko_p_aim_sec_ydl=_ptr_f64(ko_aim),
        ko_p_ret_td=float(ko_r["p_ret_td"]),
        ko_p_fum_lost=float(ko_r["p_fum_lost"]),
        ko_tb_ydl=int(ko_r["tb_ydl"]),
        ko_ret_td_sec=int(round(solver.ko_model["ret_td_clock_sec"])),
        ko_fum_rec_ydl=int(solver.ko_model["fumble_rec_ydl"]),
        ko_fum_sec=int(round(solver.ko_model["fumble_clock_sec"])),
        onside_p_rec=float(ons["p_rec"]),
        onside_rec_ydl=int(ons["rec_ydl"]),
        onside_fail_opp_ydl=int(ons["fail_opp_ydl"]),
        onside_clock_sec=int(ons["clock_sec"]),
        p_slide_stop_at_1=float(np.clip(p_slide_stop_at_1, 0.0, 1.0)),
        slide_decel_loss_prob=float(np.clip(slide_decel_loss_prob, 0.0, 1.0)),
    )
    return inp, keep


def default_bdb_params(
    *,
    use_bdb: bool = True,
    bdb_ydl_max: int = 65,
    base_comp: float = 0.526,
    base_oob_given_comp: float = 0.271,
    base_exp15: float = 0.159,
    base_exp15_1h: float = 0.116,
    base_int_2h: float = 0.044686,
    base_int_1h: float = 0.030303,
    delta_oob_cut: float = 0.06,
    delta_explosive_cut: float = 0.08,
    delta_short_yield: float = 0.05,
) -> _BdbParams:
    return _BdbParams(
        use_bdb=1 if use_bdb else 0,
        bdb_ydl_max=int(bdb_ydl_max),
        base_comp=float(base_comp),
        base_oob_given_comp=float(base_oob_given_comp),
        base_exp15=float(base_exp15),
        base_exp15_1h=float(base_exp15_1h),
        base_int_2h=float(base_int_2h),
        base_int_1h=float(base_int_1h),
        delta_oob_cut=float(delta_oob_cut),
        delta_explosive_cut=float(delta_explosive_cut),
        delta_short_yield=float(delta_short_yield),
    )


def _load_frontier_lib(lib_path: Path = FRONTIER_LIB_PATH) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(f"Compiled frontier solver library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))

    lib.run_frontier_band_grid_c.argtypes = [
        ctypes.POINTER(_SolverInputs),
        ctypes.POINTER(_FrontierConfig),
        ctypes.POINTER(_FrozenSdTerminals),
        ctypes.POINTER(_BdbParams),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(_FrontierQuery),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_frontier_band_grid_c.restype = ctypes.c_int32

    lib.eval_equal_cap_policies_c.argtypes = [
        ctypes.POINTER(_SolverInputs),
        ctypes.POINTER(_FrontierConfig),
        ctypes.POINTER(_FrozenSdTerminals),
        ctypes.POINTER(_BdbParams),
        ctypes.POINTER(_FrontierQuery),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_equal_cap_policies_c.restype = ctypes.c_int32

    lib.solve_toy_frontier_mdp_c.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.solve_toy_frontier_mdp_c.restype = ctypes.c_int32
    if hasattr(lib, "run_frontier_band_grid_with_q_c"):
        lib.run_frontier_band_grid_with_q_c.argtypes = [
            ctypes.POINTER(_SolverInputs),
            ctypes.POINTER(_FrontierConfig),
            ctypes.POINTER(_FrozenSdTerminals),
            ctypes.POINTER(_BdbParams),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(_FrontierQuery),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.run_frontier_band_grid_with_q_c.restype = ctypes.c_int32
    if hasattr(lib, "get_last_frontier_max_raw_drift_c"):
        lib.get_last_frontier_max_raw_drift_c.argtypes = []
        lib.get_last_frontier_max_raw_drift_c.restype = ctypes.c_double
    return lib


def _bind_extract_frozen(clock_lib: ctypes.CDLL) -> None:
    if hasattr(clock_lib, "extract_frozen_terminals_c"):
        clock_lib.extract_frozen_terminals_c.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_SolverInputs),
            ctypes.POINTER(_SolverConfig),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(_QueryRow),
            ctypes.c_int32,
            ctypes.POINTER(_QueryOut),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        clock_lib.extract_frozen_terminals_c.restype = ctypes.c_int32


def decode_v5_row(v5: np.ndarray, fg_is_viable: bool) -> dict[str, float]:
    p_td, p_fg, ew_v, et_v, w_tot = (float(v5[i]) for i in range(5))
    p_viab = p_td + (p_fg if fg_is_viable else 0.0)
    p_score = p_td + p_fg
    return {
        "P_TD": p_td,
        "P_FG": p_fg,
        "P_score": p_score,
        "P_viable": p_viab,
        "P_no_score": 1.0 - p_score,
        "EW_viable": ew_v,
        "Et_viable": et_v,
        "E_W_post_viable": (ew_v / p_viab) if p_viab > 1e-12 else float("nan"),
        "E_t_rem_viable": (et_v / p_viab) if p_viab > 1e-12 else float("nan"),
        "W_total": w_tot,
    }


class FrontierSolver:
    """High-level wrapper for Study 4B 5-channel Lagrangian frontier solves."""

    def __init__(self, solver: Study1BSolver, lib_path: Path = FRONTIER_LIB_PATH) -> None:
        self.solver = solver
        self.lib = _load_frontier_lib(lib_path)
        _bind_extract_frozen(solver.lib)

    def extract_frozen_terminals(
        self,
        arr_t0: dict[str, np.ndarray],
        arr_t1: dict[str, np.ndarray] | None,
        sd_list: list[int],
        *,
        pregame_wp: float = 0.50,
        total_line: float = 44.5,
        kickoff_regime: str = "dynamic_tb35_pooled",
        solver_mode: int = 0,
        t_max_sec: int = 180,
        dt_mode: int = 1,
        reg_ot_both_poss: bool = True,
        enable_slide: bool = True,
        enable_concede_td: bool = False,
        enable_10s_runoff: bool = True,
        lambda_kl: float = 0.05,
        p_td_concede: float = 0.90,
        p_slide_stop_at_1: float = 0.80,
        slide_decel_loss_prob: float = 0.0,
        use_boxreg: bool = False,
        use_fp32: bool = False,
        n_threads: int = 16,
        queries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve full multi-drive game ONCE at lambda=0 and return frozen terminal surfaces per sd."""
        inp, _keep = build_solver_inputs(
            self.solver, arr_t0, arr_t1,
            kickoff_regime=kickoff_regime,
            p_slide_stop_at_1=p_slide_stop_at_1,
            slide_decel_loss_prob=slide_decel_loss_prob,
            use_boxreg=use_boxreg,
        )
        cfg = _SolverConfig(
            solver_mode=int(solver_mode),
            dt_mode=int(dt_mode),
            t_max_sec=int(t_max_sec),
            is_postseason=0,
            reg_ot_both_poss=1 if reg_ot_both_poss else 0,
            enable_slide=1 if enable_slide else 0,
            enable_concede_td=1 if enable_concede_td else 0,
            enable_10s_runoff=1 if enable_10s_runoff else 0,
            enable_onside=1,
            off_to_delay=2,
            def_to_delay=3,
            n_threads=int(n_threads),
            use_fp32=1 if use_fp32 else 0,
            pregame_wp=float(pregame_wp),
            total_line=float(total_line),
            lambda_kl=float(lambda_kl),
            p_td_concede=float(p_td_concede),
            p_slide_counter=float(p_slide_stop_at_1),
            off_pass_logit_adj=(ctypes.c_double * 2)(0.0, 0.0),
            off_run_logit_adj=(ctypes.c_double * 2)(0.0, 0.0),
            fg_logit_adj=(ctypes.c_double * 2)(0.0, 0.0),
            nash_tol=1e-11,
        )
        sds = np.ascontiguousarray(sd_list, dtype=np.int32)
        n_sd = len(sds)
        n_t = _ti_count(t_max_sec, dt_mode)
        w_td = np.empty((n_sd, n_t, N_TO), dtype=np.float64)
        w_fg = np.empty((n_sd, n_t, N_TO), dtype=np.float64)
        w_sf = np.empty((n_sd, n_t, N_TO), dtype=np.float64)
        v_p6 = np.empty((n_sd, n_t, N_TO), dtype=np.float64)
        v_op = np.empty((n_sd, n_t, N_TO, 72), dtype=np.float64)

        q_list = queries or []
        n_q = len(q_list)
        q_arr = (_QueryRow * max(1, n_q))()
        qo_arr = (_QueryOut * max(1, n_q))()
        for i, q in enumerate(q_list):
            st = int(q["st"] if "st" in q else self.solver.state_index_exact(q["ydl"], q["down"], q["togo"]))
            q_arr[i] = _QueryRow(
                team=int(q.get("team", 0)), t_sec=int(q["t_sec"]),
                sd=int(q["sd"]), o_to=int(q["o_to"]), d_to=int(q["d_to"]), st=st,
            )

        cons_err = ctypes.c_double(0.0)
        max_exp = ctypes.c_double(0.0)
        stats = np.zeros(8, dtype=np.float64)
        with self.solver._ws_lock:
            ws = self.solver._ensure_workspace()
            rc = self.solver.lib.extract_frozen_terminals_c(
                ctypes.c_void_p(ws), ctypes.byref(inp), ctypes.byref(cfg),
                _ptr_i32(sds), n_sd,
                _ptr_f64(w_td), _ptr_f64(w_fg), _ptr_f64(w_sf), _ptr_f64(v_p6), _ptr_f64(v_op),
                ctypes.cast(q_arr, ctypes.POINTER(_QueryRow)) if n_q else None,
                n_q,
                ctypes.cast(qo_arr, ctypes.POINTER(_QueryOut)) if n_q else None,
                ctypes.byref(cons_err), ctypes.byref(max_exp), _ptr_f64(stats),
            )
        if rc != 0:
            raise RuntimeError(f"extract_frozen_terminals_c returned {rc}")

        by_sd = {}
        for i, sd_val in enumerate(sds.tolist()):
            by_sd[int(sd_val)] = {
                "sd": int(sd_val),
                "n_t": n_t,
                "ot_wp0": float(stats[0]),
                "w_post_td": np.ascontiguousarray(w_td[i]),
                "w_post_fg": np.ascontiguousarray(w_fg[i]),
                "w_post_saf": np.ascontiguousarray(w_sf[i]),
                "v_opp_td": np.ascontiguousarray(v_p6[i]),
                "v_opp_1st10": np.ascontiguousarray(v_op[i]),
            }
        q_parsed = []
        for i, q in enumerate(q_list):
            o = qo_arr[i]
            q_parsed.append({
                **q,
                "v_stop": float(o.v_stop),
                "v_run": float(o.v_run),
                "best_action": ACT_NAMES[int(np.argmax(list(o.pi_off)))],
                "exploit_gap": float(o.exploit_gap),
            })
        return {
            "by_sd": by_sd,
            "ot_wp0": float(stats[0]),
            "conservation_max_err": float(cons_err.value),
            "max_exploitability": float(max_exp.value),
            "queries": q_parsed,
        }

    def run_frontier_band_grid(
        self,
        arr_t0: dict[str, np.ndarray],
        frozen_sd: dict[str, Any],
        queries: list[dict[str, Any]],
        lambda_grid: np.ndarray | None = None,
        *,
        arr_t1: dict[str, np.ndarray] | None = None,
        regime: int = REGIME_NORMAL_BOX,
        defense_mode: int = DEF_MODE_LOCKED_D0,
        policy_mode: int = POLICY_BELLMAN_OPT,
        t_max_sec: int = 180,
        dt_mode: int = 1,
        max_o_to: int = 3,
        max_d_to: int = 3,
        enable_slide: bool = True,
        enable_concede_td: bool = False,
        enable_10s_runoff: bool = True,
        lambda_kl: float = 0.05,
        p_td_concede: float = 0.90,
        p_slide_stop_at_1: float = 0.80,
        slide_decel_loss_prob: float = 0.0,
        use_boxreg: bool = False,
        bdb_params: _BdbParams | None = None,
        n_threads: int = 16,
        blend_offgrid: bool = True,
    ) -> dict[str, Any]:
        lam_arr = default_lambda_grid() if lambda_grid is None else np.ascontiguousarray(lambda_grid, dtype=np.float64)
        inp, _keep = build_solver_inputs(
            self.solver, arr_t0, arr_t1,
            p_slide_stop_at_1=p_slide_stop_at_1,
            slide_decel_loss_prob=slide_decel_loss_prob,
            use_boxreg=use_boxreg,
        )
        cfg = _FrontierConfig(
            regime=int(regime),
            defense_mode=int(defense_mode),
            policy_mode=int(policy_mode),
            static_tempo=0,
            static_fg4_ydl=40,
            static_t_slide=-1,
            static_kneel_y=-1,
            static_kneel_t=0,
            static_p_pass=0.90,
            t_max_sec=int(t_max_sec),
            dt_mode=int(dt_mode),
            max_o_to=int(max_o_to),
            max_d_to=int(max_d_to),
            enable_slide=1 if enable_slide else 0,
            enable_concede_td=1 if enable_concede_td else 0,
            enable_10s_runoff=1 if enable_10s_runoff else 0,
            off_to_delay=2,
            def_to_delay=3,
            n_threads=int(n_threads),
            lambda_kl=float(lambda_kl),
            p_td_concede=float(p_td_concede),
            p_slide_stop_at_1=float(p_slide_stop_at_1),
        )
        ft = _FrozenSdTerminals(
            sd=int(frozen_sd["sd"]),
            n_t=int(frozen_sd["n_t"]),
            ot_wp0=float(frozen_sd["ot_wp0"]),
            w_post_td=_ptr_f64(frozen_sd["w_post_td"]),
            w_post_fg=_ptr_f64(frozen_sd["w_post_fg"]),
            w_post_saf=_ptr_f64(frozen_sd["w_post_saf"]),
            v_opp_td=_ptr_f64(frozen_sd["v_opp_td"]),
            v_opp_1st10=_ptr_f64(frozen_sd["v_opp_1st10"]),
        )
        n_lam = len(lam_arr)
        n_q = len(queries)
        legal_masks = np.empty((n_q, 7), dtype=bool)
        # Deduplicate expanded (t_sec, o_to, d_to, st) nodes for zero-overhead bilinear map_state blending
        node_to_idx: dict[tuple[int, int, int, int], int] = {}
        node_list: list[tuple[int, int, int, int]] = []
        q_exp: list[list[tuple[int, float]]] = []
        for i, q in enumerate(queries):
            t_s, ot_i, dt_i = int(q["t_sec"]), int(q["o_to"]), int(q["d_to"])
            ydl_i = int(q["ydl"]) if "ydl" in q else int(arr_t0["state_ydl"][int(q["st"])])
            legal_masks[i] = query_action_legal_mask(ydl_i, enable_slide=enable_slide)
            if "st" in q:
                pairs = [(int(q["st"]), 1.0)]
            elif blend_offgrid:
                sts, ws = self.solver.map_state(int(q["ydl"]), int(q["down"]), int(q["togo"]))
                pairs = [(int(s), float(w)) for s, w in zip(sts, ws) if float(w) > 0.0]
            else:
                pairs = [(int(self.solver.state_index_exact(q["ydl"], q["down"], q["togo"])), 1.0)]
            mapped: list[tuple[int, float]] = []
            for st_k, w_k in pairs:
                key = (t_s, ot_i, dt_i, st_k)
                ni = node_to_idx.get(key)
                if ni is None:
                    ni = len(node_list)
                    node_to_idx[key] = ni
                    node_list.append(key)
                mapped.append((ni, w_k))
            q_exp.append(mapped)

        n_nodes = len(node_list)
        fq_arr = (_FrontierQuery * n_nodes)()
        for ni, (t_s, ot_i, dt_i, st_k) in enumerate(node_list):
            fq_arr[ni] = _FrontierQuery(t_sec=t_s, o_to=ot_i, d_to=dt_i, st=st_k)

        raw_v5 = np.empty((n_lam, n_nodes, 5), dtype=np.float64)
        raw_act = np.empty((n_lam, n_nodes), dtype=np.int32)
        raw_run = np.empty((n_lam, n_nodes), dtype=np.int32)
        raw_dto = np.empty((n_lam, n_nodes), dtype=np.int32)
        cons_err = ctypes.c_double(0.0)
        max_exp = ctypes.c_double(0.0)
        bdb_ptr = ctypes.byref(bdb_params) if bdb_params is not None else None
        rc = self.lib.run_frontier_band_grid_c(
            ctypes.byref(inp), ctypes.byref(cfg), ctypes.byref(ft), bdb_ptr,
            _ptr_f64(lam_arr), n_lam,
            ctypes.cast(fq_arr, ctypes.POINTER(_FrontierQuery)), n_nodes,
            _ptr_f64(raw_v5), _ptr_i32(raw_act), _ptr_i32(raw_run), _ptr_i32(raw_dto),
            ctypes.byref(cons_err), ctypes.byref(max_exp),
        )
        if rc != 0:
            raise RuntimeError(f"run_frontier_band_grid_c returned {rc}")

        # Fast path when queries are 1-to-1 on-grid
        if n_nodes == n_q and all(len(m) == 1 and m[0][0] == i and m[0][1] == 1.0 for i, m in enumerate(q_exp)):
            out_v5 = raw_v5
            out_act = raw_act
            out_run = raw_run
            out_dto = raw_dto
        else:
            out_v5 = np.zeros((n_lam, n_q, 5), dtype=np.float64)
            out_act = np.full((n_lam, n_q), -1, dtype=np.int32)
            out_run = np.full((n_lam, n_q), -1, dtype=np.int32)
            out_dto = np.zeros((n_lam, n_q), dtype=np.int32)
            for i, mapped in enumerate(q_exp):
                lmask = legal_masks[i]
                wsum = sum(w for _, w in mapped)
                inv_w = (1.0 / wsum) if wsum > 0.0 else 1.0
                for ni, w_k in mapped:
                    out_v5[:, i, :] += (w_k * inv_w) * raw_v5[:, ni, :]
                # Dominant legal action across blended sub-queries (illegal sentinel -1 if none legal)
                best_run_w = -1.0
                for ni, w_k in mapped:
                    if w_k > best_run_w:
                        best_run_w = w_k
                        out_run[:, i] = raw_run[:, ni]
                        out_dto[:, i] = raw_dto[:, ni]
                # Enforce raw query-ydl legality BEFORE selecting best_act per lambda
                for li in range(n_lam):
                    best_a_w = -1.0
                    chosen = -1
                    for ni, w_k in mapped:
                        a_k = int(raw_act[li, ni])
                        if 0 <= a_k < 7 and lmask[a_k] and w_k > best_a_w:
                            best_a_w = w_k
                            chosen = a_k
                    out_act[li, i] = chosen
        # Final strict legality guard for every query & lambda (even on-grid)
        for i in range(n_q):
            lmask = legal_masks[i]
            bad = (out_act[:, i] >= 0) & (out_act[:, i] < 7) & (~lmask[np.clip(out_act[:, i], 0, 6)])
            if np.any(bad):
                out_act[bad, i] = -1

        raw_drift = float(self.lib.get_last_frontier_max_raw_drift_c()) if hasattr(self.lib, "get_last_frontier_max_raw_drift_c") else 0.0
        return {
            "lambdas": lam_arr,
            "v5": out_v5,
            "best_act": out_act,
            "best_run_act": out_run,
            "def_to_flag": out_dto,
            "action_legal_mask": legal_masks,
            "fg_is_viable": int(frozen_sd["sd"]) >= -3,
            "conservation_max_err": float(cons_err.value),
            "max_exploitability": float(max_exp.value),
            "max_raw_drift": raw_drift,
        }

    def run_frontier_band_grid_with_q(
        self,
        arr_t0: dict[str, np.ndarray],
        frozen_sd: dict[str, Any],
        queries: list[dict[str, Any]],
        lambda_grid: np.ndarray | None = None,
        *,
        arr_t1: dict[str, np.ndarray] | None = None,
        regime: int = REGIME_NORMAL_BOX,
        defense_mode: int = DEF_MODE_LOCKED_D0,
        policy_mode: int = POLICY_BELLMAN_OPT,
        t_max_sec: int = 180,
        dt_mode: int = 1,
        max_o_to: int = 3,
        max_d_to: int = 3,
        enable_slide: bool = True,
        enable_concede_td: bool = False,
        enable_10s_runoff: bool = True,
        lambda_kl: float = 0.05,
        p_td_concede: float = 0.90,
        p_slide_stop_at_1: float = 0.80,
        slide_decel_loss_prob: float = 0.0,
        use_boxreg: bool = False,
        bdb_params: _BdbParams | None = None,
        n_threads: int = 8,
        blend_offgrid: bool = True,
    ) -> dict[str, Any]:
        """FP64 frontier grid evaluation returning per-action (W_total, P_viable, J_lambda).

        Returns `q_act` of shape [n_lambdas, n_queries, 7, 3] where action indices are
        ACT_NAMES = (run, pass, fg, punt, kneel, slide, dive1) and channel indices are
        (W_total, P_viable, J_lambda). Illegal actions have W_total=-1, P_viable=-1, J_lambda=NaN.
        """
        if not hasattr(self.lib, "run_frontier_band_grid_with_q_c"):
            raise AttributeError("libfrontier_solver.so missing run_frontier_band_grid_with_q_c; rebuild with make -C cpp libfrontier_solver.so")
        lam_arr = default_lambda_grid() if lambda_grid is None else np.ascontiguousarray(lambda_grid, dtype=np.float64)
        inp, _keep = build_solver_inputs(
            self.solver, arr_t0, arr_t1,
            p_slide_stop_at_1=p_slide_stop_at_1,
            slide_decel_loss_prob=slide_decel_loss_prob,
            use_boxreg=use_boxreg,
        )
        cfg = _FrontierConfig(
            regime=int(regime),
            defense_mode=int(defense_mode),
            policy_mode=int(policy_mode),
            static_tempo=0,
            static_fg4_ydl=40,
            static_t_slide=-1,
            static_kneel_y=-1,
            static_kneel_t=0,
            static_p_pass=0.90,
            t_max_sec=int(t_max_sec),
            dt_mode=int(dt_mode),
            max_o_to=int(max_o_to),
            max_d_to=int(max_d_to),
            enable_slide=1 if enable_slide else 0,
            enable_concede_td=1 if enable_concede_td else 0,
            enable_10s_runoff=1 if enable_10s_runoff else 0,
            off_to_delay=2,
            def_to_delay=3,
            n_threads=int(n_threads),
            lambda_kl=float(lambda_kl),
            p_td_concede=float(p_td_concede),
            p_slide_stop_at_1=float(p_slide_stop_at_1),
        )
        ft = _FrozenSdTerminals(
            sd=int(frozen_sd["sd"]),
            n_t=int(frozen_sd["n_t"]),
            ot_wp0=float(frozen_sd["ot_wp0"]),
            w_post_td=_ptr_f64(frozen_sd["w_post_td"]),
            w_post_fg=_ptr_f64(frozen_sd["w_post_fg"]),
            w_post_saf=_ptr_f64(frozen_sd["w_post_saf"]),
            v_opp_td=_ptr_f64(frozen_sd["v_opp_td"]),
            v_opp_1st10=_ptr_f64(frozen_sd["v_opp_1st10"]),
        )
        n_lam = len(lam_arr)
        n_q = len(queries)
        legal_masks = np.empty((n_q, 7), dtype=bool)
        node_to_idx: dict[tuple[int, int, int, int], int] = {}
        node_list: list[tuple[int, int, int, int]] = []
        q_exp: list[list[tuple[int, float]]] = []
        for i, q in enumerate(queries):
            t_s, ot_i, dt_i = int(q["t_sec"]), int(q["o_to"]), int(q["d_to"])
            ydl_i = int(q["ydl"]) if "ydl" in q else int(arr_t0["state_ydl"][int(q["st"])])
            legal_masks[i] = query_action_legal_mask(ydl_i, enable_slide=enable_slide)
            if "st" in q:
                pairs = [(int(q["st"]), 1.0)]
            elif blend_offgrid:
                sts, ws = self.solver.map_state(int(q["ydl"]), int(q["down"]), int(q["togo"]))
                pairs = [(int(s), float(w)) for s, w in zip(sts, ws) if float(w) > 0.0]
            else:
                pairs = [(int(self.solver.state_index_exact(q["ydl"], q["down"], q["togo"])), 1.0)]
            mapped: list[tuple[int, float]] = []
            for st_k, w_k in pairs:
                key = (t_s, ot_i, dt_i, st_k)
                ni = node_to_idx.get(key)
                if ni is None:
                    ni = len(node_list)
                    node_to_idx[key] = ni
                    node_list.append(key)
                mapped.append((ni, w_k))
            q_exp.append(mapped)

        n_nodes = len(node_list)
        fq_arr = (_FrontierQuery * n_nodes)()
        for ni, (t_s, ot_i, dt_i, st_k) in enumerate(node_list):
            fq_arr[ni] = _FrontierQuery(t_sec=t_s, o_to=ot_i, d_to=dt_i, st=st_k)

        raw_v5 = np.empty((n_lam, n_nodes, 5), dtype=np.float64)
        raw_q = np.full((n_lam, n_nodes, 7, 3), np.nan, dtype=np.float64)
        raw_act = np.empty((n_lam, n_nodes), dtype=np.int32)
        raw_run = np.empty((n_lam, n_nodes), dtype=np.int32)
        raw_dto = np.empty((n_lam, n_nodes), dtype=np.int32)
        cons_err = ctypes.c_double(0.0)
        max_exp = ctypes.c_double(0.0)
        bdb_ptr = ctypes.byref(bdb_params) if bdb_params is not None else None
        rc = self.lib.run_frontier_band_grid_with_q_c(
            ctypes.byref(inp), ctypes.byref(cfg), ctypes.byref(ft), bdb_ptr,
            _ptr_f64(lam_arr), n_lam,
            ctypes.cast(fq_arr, ctypes.POINTER(_FrontierQuery)), n_nodes,
            _ptr_f64(raw_v5), _ptr_f64(raw_q),
            _ptr_i32(raw_act), _ptr_i32(raw_run), _ptr_i32(raw_dto),
            ctypes.byref(cons_err), ctypes.byref(max_exp),
        )
        if rc != 0:
            raise RuntimeError(f"run_frontier_band_grid_with_q_c returned {rc}")

        if n_nodes == n_q and all(len(m) == 1 and m[0][0] == i and m[0][1] == 1.0 for i, m in enumerate(q_exp)):
            out_v5 = raw_v5
            out_q = raw_q
            out_act = raw_act
            out_run = raw_run
            out_dto = raw_dto
        else:
            out_v5 = np.zeros((n_lam, n_q, 5), dtype=np.float64)
            out_q = np.full((n_lam, n_q, 7, 3), np.nan, dtype=np.float64)
            out_act = np.full((n_lam, n_q), -1, dtype=np.int32)
            out_run = np.full((n_lam, n_q), -1, dtype=np.int32)
            out_dto = np.zeros((n_lam, n_q), dtype=np.int32)
            for i, mapped in enumerate(q_exp):
                lmask = legal_masks[i]
                wsum = sum(w for _, w in mapped)
                inv_w = (1.0 / wsum) if wsum > 0.0 else 1.0
                for ni, w_k in mapped:
                    out_v5[:, i, :] += (w_k * inv_w) * raw_v5[:, ni, :]
                for a in range(7):
                    if not lmask[a]:
                        out_q[:, i, a, 0] = -1.0
                        out_q[:, i, a, 1] = -1.0
                        out_q[:, i, a, 2] = np.nan
                        continue
                    acc = np.zeros((n_lam, 3), dtype=np.float64)
                    aw = np.zeros(n_lam, dtype=np.float64)
                    for ni, w_k in mapped:
                        ok = np.isfinite(raw_q[:, ni, a, 2])
                        acc[ok] += w_k * raw_q[ok, ni, a, :]
                        aw[ok] += w_k
                    ok_any = aw > 0.0
                    out_q[ok_any, i, a, :] = acc[ok_any] / aw[ok_any, None]
                    out_q[~ok_any, i, a, 0] = -1.0
                    out_q[~ok_any, i, a, 1] = -1.0
                    out_q[~ok_any, i, a, 2] = np.nan
                best_run_w = -1.0
                for ni, w_k in mapped:
                    if w_k > best_run_w:
                        best_run_w = w_k
                        out_run[:, i] = raw_run[:, ni]
                        out_dto[:, i] = raw_dto[:, ni]
                for li in range(n_lam):
                    js = out_q[li, i, :, 2]
                    cand = [a for a in range(7) if lmask[a] and np.isfinite(js[a])]
                    out_act[li, i] = int(max(cand, key=lambda a: float(js[a]))) if cand else -1

        for i in range(n_q):
            lmask = legal_masks[i]
            for a in range(7):
                if not lmask[a]:
                    out_q[:, i, a, 0] = -1.0
                    out_q[:, i, a, 1] = -1.0
                    out_q[:, i, a, 2] = np.nan
            bad = (out_act[:, i] >= 0) & (out_act[:, i] < 7) & (~lmask[np.clip(out_act[:, i], 0, 6)])
            if np.any(bad):
                out_act[bad, i] = -1

        raw_drift = float(self.lib.get_last_frontier_max_raw_drift_c()) if hasattr(self.lib, "get_last_frontier_max_raw_drift_c") else 0.0
        return {
            "lambdas": lam_arr,
            "v5": out_v5,
            "q_act": out_q,
            "best_act": out_act,
            "best_run_act": out_run,
            "def_to_flag": out_dto,
            "action_legal_mask": legal_masks,
            "fg_is_viable": int(frozen_sd["sd"]) >= -3,
            "conservation_max_err": float(cons_err.value),
            "max_exploitability": float(max_exp.value),
            "max_raw_drift": raw_drift,
        }

    def eval_equal_cap_policies(
        self,
        arr_t0: dict[str, np.ndarray],
        frozen_sd: dict[str, Any],
        queries: list[dict[str, Any]],
        *,
        arr_t1: dict[str, np.ndarray] | None = None,
        regime: int = REGIME_NORMAL_BOX,
        defense_mode: int = DEF_MODE_LOCKED_D0,
        t_max_sec: int = 180,
        dt_mode: int = 1,
        max_o_to: int = 3,
        max_d_to: int = 3,
        enable_slide: bool = True,
        enable_concede_td: bool = False,
        enable_10s_runoff: bool = True,
        lambda_kl: float = 0.05,
        p_td_concede: float = 0.90,
        p_slide_stop_at_1: float = 0.80,
        slide_decel_loss_prob: float = 0.0,
        use_boxreg: bool = False,
        bdb_params: _BdbParams | None = None,
        static_spec: dict[str, Any] | None = None,
        n_threads: int = 16,
    ) -> dict[str, Any]:
        # Default static_spec is the Naive Fixed-Play Static Script (Hurry 90% Pass, FG4@40, No Kneel/Punt/TO/Spike/Slide)
        sp = static_spec or {"tempo": 1, "p_pass": 0.90, "fg4_ydl": 40, "t_slide": None, "kneel_fg_t": None}
        kn = sp.get("kneel_fg_t")
        inp, _keep = build_solver_inputs(
            self.solver, arr_t0, arr_t1,
            p_slide_stop_at_1=p_slide_stop_at_1,
            slide_decel_loss_prob=slide_decel_loss_prob,
            use_boxreg=use_boxreg,
        )
        cfg = _FrontierConfig(
            regime=int(regime),
            defense_mode=int(defense_mode),
            policy_mode=0,
            static_tempo=int(sp.get("tempo", 1)),
            static_fg4_ydl=int(sp.get("fg4_ydl", 40)),
            static_t_slide=-1 if sp.get("t_slide") is None else int(sp["t_slide"]),
            static_kneel_y=-1 if kn is None else int(kn[0]),
            static_kneel_t=0 if kn is None else int(kn[1]),
            static_p_pass=float(sp.get("p_pass", 0.90)),
            t_max_sec=int(t_max_sec),
            dt_mode=int(dt_mode),
            max_o_to=int(max_o_to),
            max_d_to=int(max_d_to),
            enable_slide=1 if enable_slide else 0,
            enable_concede_td=1 if enable_concede_td else 0,
            enable_10s_runoff=1 if enable_10s_runoff else 0,
            off_to_delay=2,
            def_to_delay=3,
            n_threads=int(n_threads),
            lambda_kl=float(lambda_kl),
            p_td_concede=float(p_td_concede),
            p_slide_stop_at_1=float(p_slide_stop_at_1),
        )
        ft = _FrozenSdTerminals(
            sd=int(frozen_sd["sd"]),
            n_t=int(frozen_sd["n_t"]),
            ot_wp0=float(frozen_sd["ot_wp0"]),
            w_post_td=_ptr_f64(frozen_sd["w_post_td"]),
            w_post_fg=_ptr_f64(frozen_sd["w_post_fg"]),
            w_post_saf=_ptr_f64(frozen_sd["w_post_saf"]),
            v_opp_td=_ptr_f64(frozen_sd["v_opp_td"]),
            v_opp_1st10=_ptr_f64(frozen_sd["v_opp_1st10"]),
        )
        n_q = len(queries)
        fq_arr = (_FrontierQuery * n_q)()
        for i, q in enumerate(queries):
            st = int(q["st"] if "st" in q else self.solver.state_index_exact(q["ydl"], q["down"], q["togo"]))
            fq_arr[i] = _FrontierQuery(t_sec=int(q["t_sec"]), o_to=int(q["o_to"]), d_to=int(q["d_to"]), st=st)
        n_pol = len(EQUAL_CAP_NAMES)
        out_v5 = np.empty((n_pol, n_q, 5), dtype=np.float64)
        out_act = np.empty((n_pol, n_q), dtype=np.int32)
        cons_err = ctypes.c_double(0.0)
        max_exp = ctypes.c_double(0.0)
        bdb_ptr = ctypes.byref(bdb_params) if bdb_params is not None else None
        rc = self.lib.eval_equal_cap_policies_c(
            ctypes.byref(inp), ctypes.byref(cfg), ctypes.byref(ft), bdb_ptr,
            ctypes.cast(fq_arr, ctypes.POINTER(_FrontierQuery)), n_q,
            _ptr_f64(out_v5), _ptr_i32(out_act),
            ctypes.byref(cons_err), ctypes.byref(max_exp),
        )
        if rc != 0:
            raise RuntimeError(f"eval_equal_cap_policies_c returned {rc}")
        fg_viab = int(frozen_sd["sd"]) >= -3
        by_policy = {}
        for pi, pname in enumerate(EQUAL_CAP_NAMES):
            by_policy[pname] = [
                {**decode_v5_row(out_v5[pi, qi], fg_viab), "best_action": ACT_NAMES[int(out_act[pi, qi])] if out_act[pi, qi] >= 0 else None}
                for qi in range(n_q)
            ]
        raw_drift = float(self.lib.get_last_frontier_max_raw_drift_c()) if hasattr(self.lib, "get_last_frontier_max_raw_drift_c") else 0.0
        return {
            "policies": by_policy,
            "v5": out_v5,
            "best_act": out_act,
            "conservation_max_err": float(cons_err.value),
            "max_exploitability": float(max_exp.value),
            "max_raw_drift": raw_drift,
        }

    def solve_toy_frontier_mdp(
        self,
        n_t: int,
        n_st: int,
        n_act: int,
        fg_is_viable: bool,
        v_end: float,
        sa_offset: np.ndarray,
        e_kind: np.ndarray,
        e_dst_s: np.ndarray,
        e_t_rem: np.ndarray,
        e_prob: np.ndarray,
        e_w_term: np.ndarray,
        lambda_grid: np.ndarray,
        start_t: int,
        start_s: int,
    ) -> np.ndarray:
        lam = np.ascontiguousarray(lambda_grid, dtype=np.float64)
        out = np.empty((len(lam), 5), dtype=np.float64)
        rc = self.lib.solve_toy_frontier_mdp_c(
            int(n_t), int(n_st), int(n_act), 1 if fg_is_viable else 0, float(v_end),
            _ptr_i32(np.ascontiguousarray(sa_offset, dtype=np.int32)),
            _ptr_i32(np.ascontiguousarray(e_kind, dtype=np.int32)),
            _ptr_i32(np.ascontiguousarray(e_dst_s, dtype=np.int32)),
            _ptr_i32(np.ascontiguousarray(e_t_rem, dtype=np.int32)),
            _ptr_f64(np.ascontiguousarray(e_prob, dtype=np.float64)),
            _ptr_f64(np.ascontiguousarray(e_w_term, dtype=np.float64)),
            _ptr_f64(lam), len(lam), int(start_t), int(start_s),
            _ptr_f64(out),
        )
        if rc != 0:
            raise RuntimeError(f"solve_toy_frontier_mdp_c returned {rc}")
        return out
