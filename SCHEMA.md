# Input Schema Specification

The C++20 engine (`libclock_solver.so`, `libfrontier_solver.so`, `libq2_ep_solver.so`) is data-agnostic. It expects a NumPy `.npz` outcome kernel and a kickoff transition dictionary with the shapes and conventions below.

## 1. Core State-Space Constants (`clock_solver_core.hpp`)
- `N_YDL = 72`: Spatial yardline knots covering `yardline_100` in `[1..99]` (exact 1-yard resolution inside the 20, coarser in mid-field).
- `N_DOWN = 4`: Downs `1, 2, 3, 4`.
- `N_TOGO = 13`: Distance buckets (`1..13+`).
- `N_ST = 3388`: Valid `(ydl, down, togo)` states (`grid_to_state` maps `(72, 4, 13) -> [0..3387]` or `-1`).
- `N_SD = 35`: Score differentials from `-17` to `+17`.
- `N_TO = 16`: Timeout combinations `o_to * 4 + d_to` (`0..3` each).
- `N_QR = 4`: Quarter/clock regimes (`0=Q1-Q3`, `1=Q4 >4:00`, `2=Q4 2:00-4:00`, `3=Q4 <=2:00`).
- `N_BT = 4`: Box tiers (`0=light`, `1=standard`, `2=heavy`, `3=marginal`).
- `N_ACT = 7`: `0=run, 1=pass, 2=fg, 3=punt, 4=kneel, 5=slide, 6=dive1`.

## 2. Outcome Kernel `.npz` Arrays
### Spatial Grid & Mappings
- `ydl_grid`: `(72,)` `int32`
- `downs`: `(4,)` `int32` (`[1, 2, 3, 4]`)
- `togo_grid`: `(13,)` `int32` (`[1..13]`)
- `grid_to_state`: `(72, 4, 13)` `int32`
- `state_ydl`, `state_down`, `state_togo`: `(3388,)` `int32`

### Scrimmage Branch Probabilities & Yardage Hurdles
- `p_pre_grid`: `(4, 3388, 3)` `float64` -- pre-snap `[clean, off_pen, def_pen]`
- `p_run_live_grid`: `(4, 4, 3388, 6)` `float64` -- `[qr, bt, st, branch]` for 6 run branches (`gain_inb`, `gain_oob`, `td`, `fumble_lost`, `pen_off`, `pen_def`)
- `p_pas_live_grid`: `(4, 4, 3388, 13)` `float64` -- `[qr, bt, st, branch]` for 13 pass branches (`comp_inb`, `comp_oob`, `scram_inb`, `scram_oob`, `inc`, `sack`, `td`, `int_field`, `int_tb`, `int_pick6`, `fumble_lost`, `pen_off`, `pen_def`)
- `run_hurdles`: `(4, 3388, 2, 2)` `float64` -- `P(yds <= 0)` and `P(yds >= togo | yds > 0)` for the 2 gain run branches
- `pas_hurdles`: `(4, 3388, 5, 2)` `float64` -- same hurdles for the 5 gain/sack pass branches
- `run_pos_shape`: `(2, 4, 75)`, `run_neg_shape`: `(2, 3, 21)`, `pas_pos_shape`: `(5, 4, 75)`, `pas_neg_shape`: `(5, 3, 21)` `float64`

### Clock, Penalties, Special Teams & PAT
- `active_clk_run_pmf`: `(6, 3, 16)` `float64` (play elapsed seconds `0..15`)
- `active_clk_pas_pmf`: `(13, 3, 16)` `float64`
- `dead_clk_pmf`: `(2, 3, 4, 5, 46)` `float64` (`[clock_running, tempo, qr, bucket, 0..45s]`)
- `fg_make_grid`: `(72, 2, 6)` `float64` (`[ydl, is_indoor, wind_idx]`), `fg_blocked_rate_grid`: `(72,)`, `fg_clk_pmf`: `(16,)`
- `punt_net_pmf`: `(72, 81)`, `punt_p_tb_given_norm`: `(72,)`, `punt_p_blocked`: `(72,)`, `punt_p_muff`: `(72,)`, `punt_clk_pmf`: `(16,)`
- `pat_probs`: `(3,)` `[xp_good, xp_miss, xp_def_2pt]`; `tpt_probs`: `(3,)` `[2pt_good, 2pt_fail, 2pt_def_2pt]`
- `int_spot_pmf`: `(72, 99)`, `fumble_shift_pmf`: `(81,)`, `pen_off_pmf`: `(3, 21)`, `pen_dpi_pmf`: `(2, 56)`, `pen_nondpi_pmf`: `(21,)`

## 3. Kickoff Transition Dictionary
Each kickoff regime (e.g., `dynamic_tb35_pooled` or `legacy_tb25`) supplies:
- `tb_ydl` (`int`, e.g., `65` for own 35 touchback)
- `p_tb`, `p_lz_tb20`, `p_short_oob40`, `p_ret_td`, `p_ret_fum`, `p_live` (`float`, summing to `1.0`)
- `live_ydl_clk_pmf`: `(99, 16)` `float64` joint probability over receiving team post-return `yardline_100` (`1..99`) and elapsed return clock (`0..15` seconds).

## 4. Team Skill Tilts (Optional)
To model asymmetric matchups, pass per-team tilted copies of `p_run_live_grid`, `p_pas_live_grid`, `run_hurdles`, and `pas_hurdles` into `SolverInputs` (along with `pregame_wp` and `total_line` for the OT Markov chain).
