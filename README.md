# NFL Late-Game Clock & Possession Engine (C++20 / OpenMP)

A compiled C++20/OpenMP dynamic programming and game-theory engine for NFL late-game clock, score, and possession management.

Instead of fitting a regression to historical win rates, the engine solves the final 12 minutes of an NFL game backward from 0:00 like a chess endgame tablebase:
- **Stopped-clock snaps:** Evaluates legal play choices (Run, Pass, Field Goal, Punt, Kneel, plus optional Dive@1 / Slide) against empirical outcome distributions.
- **Running-clock intervals:** Solves the simultaneous two-player zero-sum Nash equilibrium between the offense's tempo/timeout menu (Hurry, Normal, Bleed, Off TO, Spike) and the defense's Hold vs. Def TO decision.
- **Clarity Band Frontier (`frontier_solver.cpp`):** Companion 5-channel Lagrangian DP engine sweeping a tradeoff dial (`lambda`) between viable scoring probability (`P_viable`) and total win probability (`W_total`) while the defense minimizes true `W_total`.
- **End-of-1st-Half Mirror (`q2_ep_solver.cpp`):** Companion expected-points solver for the final 6 minutes of Q2.

## Bring Your Own Data
This repository ships the **pure solver engine, Python `ctypes` wrappers, and input schema specification** with zero proprietary play-by-play, charting, or team-rating data included. Plug it into your own play-by-play pipeline, public data such as `nflverse`, or any custom outcome model you prefer.

See `SCHEMA.md` for the exact `.npz` kernel and kickoff-model input contract.

## Quick Build & Smoke Test
Requires `g++` (C++20 + OpenMP) and Python 3.10+ with `numpy`.

```bash
make -C cpp
python3 examples/demo_zero_sum_and_ot.py
```

## Directory Layout
- `cpp/clock_solver_core.hpp`: Shared state space (`3,388` down/distance/yardline states, `35` score diffs `-17..+17`, `16` timeout states), CSR transitions, and zero-sum LP/Nash solver.
- `cpp/clock_solver.cpp`: Multi-possession Q4 backward DP engine (`libclock_solver.so`).
- `cpp/frontier_solver.cpp` & `cpp/frontier_batch16f.hpp`: 5-channel Clarity Band frontier solver (`libfrontier_solver.so`, AVX-512 batched 16-lambda kernels).
- `cpp/q2_ep_solver.cpp`: End-of-1st-half Q2 expected-points solver (`libq2_ep_solver.so`).
- `python/study1b_solver.py` & `python/frontier_solver.py`: Python `ctypes` wrappers for the compiled shared libraries.
- `SCHEMA.md`: Input array shapes, dtypes, and branch definitions.
- `examples/demo_zero_sum_and_ot.py`: Zero-data smoke test verifying the compiled C++20 Nash solver and overtime Markov chain.

## License
MIT (see `LICENSE`).
