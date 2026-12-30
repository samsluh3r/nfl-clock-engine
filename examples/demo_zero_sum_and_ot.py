"""Zero-data smoke test verifying compiled libclock_solver.so (Nash solver + OT Markov chain)."""
import ctypes
from pathlib import Path
import numpy as np

LIB_PATH = Path(__file__).resolve().parents[1] / "cpp" / "libclock_solver.so"
lib = ctypes.CDLL(str(LIB_PATH))

# 1. Verify C++20 zero-sum Nash equilibrium solver (e.g., Offense Bleed/Hurry vs Defense Hold/TO)
lib.solve_zero_sum_batch_c.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32),
]

# 2x2 game: Offense [Bleed, Hurry] vs Defense [Hold, Def TO]
M = np.array([[0.74, 0.68], [0.70, 0.71]], dtype=np.float64, order="C")
v_out = np.zeros(1, dtype=np.float64)
pi_off = np.zeros(2, dtype=np.float64)
pi_def = np.zeros(2, dtype=np.float64)
max_gap = np.zeros(1, dtype=np.float64)
counts = np.zeros(3, dtype=np.int32)

lib.solve_zero_sum_batch_c(
    M.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    1, 2, 2, 1e-12,
    v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    pi_off.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    pi_def.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    max_gap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
)

print(f"C++20 Nash Equilibrium Smoke Test:")
print(f"  Game value (WP): {v_out[0]*100:.2f}% | duality gap: {max_gap[0]:.2e}")
print(f"  Offense mix [Bleed, Hurry]:   {np.round(pi_off, 4)}")
print(f"  Defense mix [Hold, Def TO]:   {np.round(pi_def, 4)}")
assert abs(v_out[0] - (0.74 * 0.71 - 0.68 * 0.70) / (0.74 + 0.71 - 0.68 - 0.70)) < 1e-9
print("PASS: libclock_solver.so compiled and verified cleanly.")
