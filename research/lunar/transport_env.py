"""Two lander acceptance rules over one trajectory of the published rover simulator."""

import ctypes as ct
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np

from .env import METRICS, OBS_DIM


@lru_cache(maxsize=1)
def library():
    native = Path(__file__).resolve().parents[1] / "native"
    sources = [native / name for name in ("sim.cpp", "features.cpp", "transport.cpp")]
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError(
            "The transport scorer needs a C++17 compiler (CXX, g++ or clang++)"
        )
    flags = [
        "-std=c++17",
        "-O3",
        "-march=native",
        "-DNDEBUG",
        "-shared",
        "-static" if os.name == "nt" else "-fPIC",
    ]
    sha = hashlib.sha256(
        repr(
            (
                compiler,
                os.stat(compiler).st_mtime_ns,
                flags,
                platform.node(),
                platform.machine(),
                platform.processor(),
            )
        ).encode()
    )
    for file in [*sources, native / "features.hpp", native / "sim.hpp"]:
        sha.update(file.read_bytes())
    cache = Path(tempfile.gettempdir()) / "lunar-transport" / sha.hexdigest()[:24]
    cache.mkdir(exist_ok=True, parents=True)
    binary = cache / ("transport.dll" if os.name == "nt" else "libtransport.so")
    if not binary.exists():
        pending = cache / (uuid.uuid4().hex + binary.suffix)
        try:
            subprocess.run(
                [compiler, *flags, *map(str, sources), "-o", str(pending)], check=True
            )
            try:
                pending.replace(binary)
            except PermissionError:
                if not binary.exists():
                    raise
        finally:
            pending.unlink(missing_ok=True)
    lib = ct.CDLL(str(binary))
    p, i = ct.c_void_p, ct.c_int
    lib.tp_error.argtypes = []
    lib.tp_error.restype = ct.c_char_p
    lib.tp_destroy.argtypes = [p]
    lib.tp_destroy.restype = None
    for name, args in {
        "create": [p, i, i, i, i, i, i, ct.POINTER(p)],
        "observe": [p, p, p],
        "step": [p, p, p],
        "metrics": [p, p],
    }.items():
        fn = getattr(lib, "tp_" + name)
        fn.argtypes = args
        fn.restype = i
    return lib


class TransportBatch:
    """Underlying rover packets and radio ACKs are identical for both acceptance rules."""

    def __init__(self, grids, horizon, n=3, blackout=False, radio_range=0):
        grids = np.ascontiguousarray(grids)
        if (
            grids.ndim != 3
            or grids.shape[1] != grids.shape[2]
            or grids.dtype != np.uint8
        ):
            raise ValueError("expected a batch of square uint8 maps")
        self.count, side, _ = grids.shape
        self.n = n
        self.lib = library()
        self.handle = ct.c_void_p()
        self.check(
            self.lib.tp_create(
                grids.ctypes.data,
                self.count,
                side,
                n,
                horizon,
                blackout,
                radio_range,
                ct.byref(self.handle),
            )
        )
        self.close = weakref.finalize(self, self.lib.tp_destroy, self.handle)

    def check(self, status):
        if status:
            raise ValueError(self.lib.tp_error().decode())

    def active(self):
        if not self.close.alive:
            raise RuntimeError("closed transport batch")
        return self.handle

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def local(self):
        obs = np.empty((self.count, self.n, OBS_DIM), np.float32)
        mask = np.empty((self.count, self.n, 4), bool)
        self.check(
            self.lib.tp_observe(self.active(), obs.ctypes.data, mask.ctypes.data)
        )
        return obs, mask

    def step(self, actions):
        actions = np.asarray(actions)
        if (
            actions.shape != (self.count, self.n)
            or actions.dtype.kind not in "ui"
            or np.any((actions < 0) | (actions > 3))
        ):
            raise ValueError("expected one primitive action per active rover")
        a = np.ascontiguousarray(actions, np.int32)
        done = np.empty(self.count, bool)
        self.check(self.lib.tp_step(self.active(), a.ctypes.data, done.ctypes.data))
        return done

    def metrics(self):
        result = np.empty((self.count, 2, len(METRICS)), np.float64)
        self.check(self.lib.tp_metrics(self.active(), result.ctypes.data))
        return result
