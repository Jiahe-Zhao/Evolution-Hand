"""MuJoCo disturbance tests without importing the P3 skin generator."""
import ctypes as C
from pathlib import Path

library = Path("results/p33b/rr.so")
lib = C.CDLL(str(library))
branch = lib.run
branch.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_double, C.c_double, C.c_void_p]
branch.restype = C.c_int
