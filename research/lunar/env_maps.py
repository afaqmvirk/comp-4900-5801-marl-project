"""BatchEnv with the teammate-aware hand rule and CNN map planes, in a separate native library.

The library is built from sim.cpp, features.cpp, coord.cpp and bridge_maps.cpp, so lunar/env.py and
native/bridge.cpp, whose hashes seal archived studies, stay unchanged. Physics, sensing, radio and
observations are the same source files as BatchEnv's.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import uuid
import weakref
from functools import lru_cache

import numpy as np

from .env import BatchEnv, CRITIC_DIM, OBS_DIM


@lru_cache(maxsize=1)
def _maps_library():
    native = Path(__file__).resolve().parents[1] / "native"
    sources = [native / item for item in ("sim.cpp", "features.cpp", "coord.cpp", "bridge_maps.cpp")]
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Install a C++17 compiler (g++ or clang++), or set CXX to its path.")
    flags = ["-std=c++17", "-O3", "-march=native", "-DNDEBUG", "-shared"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC"]
    fingerprint = hashlib.sha256(b"maps")
    fingerprint.update(repr((compiler, os.stat(compiler).st_mtime_ns, flags,
                             platform.node(), platform.machine(), platform.processor())).encode())
    for source in [*sources, native / "sim.hpp", native / "features.hpp", native / "coord.hpp"]:
        fingerprint.update(source.read_bytes())
    cache = Path(tempfile.gettempdir()) / "lunar-marl-native" / fingerprint.hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / ("lunar_maps.dll" if os.name == "nt" else "liblunar_maps.so")
    if not library.exists():
        pending = cache / (uuid.uuid4().hex + library.suffix)
        try:
            subprocess.run([compiler, *flags, *map(str, sources), "-o", str(pending)], check=True)
            try:
                pending.replace(library)
            except PermissionError:
                if not library.is_file():
                    raise
        finally:
            pending.unlink(missing_ok=True)
    lib = ct.CDLL(str(library))
    ptr, num = ct.c_void_p, ct.c_int
    signatures = {
        "create": [num, num, num, num, num, num, ct.POINTER(ptr)],
        "destroy": [ptr], "reset": [ptr, num, ptr, ptr, num],
        "observe": [ptr, ptr, ptr, ptr], "step": [ptr, ptr, ptr, ptr],
        "metrics": [ptr, ptr], "heuristic": [ptr, num, ptr],
        "run_heuristic": [ptr, num], "state": [ptr, ptr, ptr, ptr, ptr, ptr],
        "reactive": [ptr, ptr], "coord": [ptr, ptr, ptr], "map_planes": [ptr, num, num, ptr, ptr],
    }
    lib.lm_error.restype = ct.c_char_p
    lib.lm_error.argtypes = []
    for name, args in signatures.items():
        method = getattr(lib, "lm_" + name)
        method.argtypes = args
        method.restype = None if name == "destroy" else num
    if (lib.lm_actor_dim(), lib.lm_critic_dim()) != (OBS_DIM, CRITIC_DIM):
        raise RuntimeError("Native and Python encoder dimensions disagree")
    return lib


class MapBatchEnv(BatchEnv):
    def __init__(self, batch_size: int, team_size: int = 3, horizon: int = 128,
                 radio_range: int = 0, peer: bool = True, auto_send: bool = False, blackout: bool = False):
        if auto_send and not peer:
            raise ValueError("Automatic broadcasting uses peer links")
        self.batch_size, self.team_size, self.horizon = batch_size, team_size, horizon
        self._lib = _maps_library()
        self._handle = ct.c_void_p()
        mode = 2 if auto_send else (0 if peer else 1)
        self._check(self._lib.lm_create(batch_size, team_size, horizon, mode, radio_range, int(blackout),
                                        ct.byref(self._handle)))
        self._finalize = weakref.finalize(self, self._lib.lm_destroy, self._handle)
        self._side = None

    def coord(self, params):
        """Teammate-aware frontier hand rule: one action per rover (see native/coord.hpp)."""
        values = np.ascontiguousarray(params, dtype=np.float64)
        if values.shape != (9,):
            raise ValueError("coord expects 9 parameters")
        actions = np.empty((self.batch_size, self.team_size), dtype=np.int32)
        self._check(self._lib.lm_coord(self._active(), values.ctypes.data, actions.ctypes.data))
        return actions

    def map_planes(self, crop=17, pool=4):
        """Heading-up crop x crop flag bytes and 8 north-up count planes of (side/pool)^2 per rover."""
        shape = (self.batch_size, self.team_size)
        grid = self._side // pool
        ego = np.empty((*shape, crop, crop), dtype=np.uint8)
        coarse = np.empty((*shape, 8, grid, grid), dtype=np.uint8)
        self._check(self._lib.lm_map_planes(self._active(), crop, pool, ego.ctypes.data, coarse.ctypes.data))
        return ego, coarse
