"""NumPy batch interface to the native lunar mapping simulator."""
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


OBS_DIM = 96
CRITIC_DIM = 46
REACTIVE_DIM = 80
TEAM, DIFFERENCE, SHAPING, FLAT = range(4)
METRICS = (
    "coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap",
    "useful_send_fraction", "seen", "relay_cells", "sends", "failed_forward",
    "attempted_forward", "poi_coverage",
)


@lru_cache(maxsize=1)
def _library():
    native = Path(__file__).resolve().parents[1] / "native"
    sources = [native / item for item in ("sim.cpp", "features.cpp", "bridge.cpp")]
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Install a C++17 compiler (g++ or clang++), or set CXX to its path.")
    flags = ["-std=c++17", "-O3", "-march=native", "-DNDEBUG", "-shared"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC"]
    # Host-tuned binaries stay in a local cache. Workers may launch concurrently.
    fingerprint = hashlib.sha256()
    fingerprint.update(repr((compiler, os.stat(compiler).st_mtime_ns, flags,
                             platform.node(), platform.machine(), platform.processor())).encode())
    for source in [*sources, native / "sim.hpp", native / "features.hpp"]:
        fingerprint.update(source.read_bytes())
    cache = Path(tempfile.gettempdir()) / "lunar-marl-native" / fingerprint.hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / ("lunar.dll" if os.name == "nt" else "liblunar.so")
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
        "reactive": [ptr, ptr],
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


class BatchEnv:
    """Independent square worlds with synchronous actions and explicit resets.

    A completed lane stays terminal and returns zero rewards until reset. Every
    observation/metric/result array is independently owned by the caller.
    """

    def __init__(self, batch_size: int, team_size: int = 3, horizon: int = 128,
                 radio_range: int = 0, peer: bool = True, auto_send: bool = False,
                 blackout: bool = False):
        if auto_send and not peer:
            raise ValueError("Automatic broadcasting uses peer links")
        self.batch_size = batch_size
        self.team_size = team_size
        self.horizon = horizon
        self._lib = _library()
        self._handle = ct.c_void_p()
        mode = 2 if auto_send else (0 if peer else 1)
        self._check(self._lib.lm_create(batch_size, team_size, horizon, mode,
                                        radio_range, int(blackout), ct.byref(self._handle)))
        self._finalize = weakref.finalize(self, self._lib.lm_destroy, self._handle)
        self._side = None

    def _check(self, code):
        if code:
            raise ValueError(self._lib.lm_error().decode(errors="replace"))

    def _active(self):
        if not self._finalize.alive:
            raise RuntimeError("Environment is closed")
        if self._side is None:
            raise RuntimeError("Reset the batch with maps before using it")
        return self._handle

    def close(self):
        self._finalize()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def reset(self, maps):
        self.reset_at(np.arange(self.batch_size, dtype=np.int32), maps)

    def reset_at(self, indices, maps):
        if not self._finalize.alive:
            raise RuntimeError("Environment is closed")
        maps = np.asarray(maps)
        indices = np.asarray(indices)
        if maps.ndim != 3 or maps.shape[1] != maps.shape[2]:
            raise ValueError("maps must have shape (number of lanes, side, side)")
        if maps.dtype != np.uint8:
            raise ValueError("maps must use uint8 terrain codes")
        if indices.ndim != 1 or indices.size != len(maps) or indices.dtype.kind not in "iu":
            raise ValueError("indices must be a one-dimensional integer array aligned to maps")
        if not indices.size:
            return
        if indices.min() < 0 or indices.max() >= self.batch_size or len(np.unique(indices)) != len(indices):
            raise ValueError("Reset indices must identify distinct lanes in this batch")
        if len(indices) != self.batch_size and self._side != maps.shape[1]:
            raise ValueError("The full batch must be reset when changing dimensions or initializing")
        maps = np.ascontiguousarray(maps)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        self._check(self._lib.lm_reset(self._handle, len(indices), indices.ctypes.data,
                                       maps.ctypes.data, maps.shape[1]))
        self._side = maps.shape[1]

    def _observe(self, privileged):
        handle = self._active()
        shape = (self.batch_size, self.team_size)
        actor = np.empty((*shape, OBS_DIM), dtype=np.float32)
        critic = np.empty((*shape, CRITIC_DIM), dtype=np.float32) if privileged else None
        mask = np.empty((*shape, 4), dtype=np.bool_)
        self._check(self._lib.lm_observe(handle, actor.ctypes.data,
                                         critic.ctypes.data if privileged else None,
                                         mask.ctypes.data))
        return (actor, critic, mask) if privileged else (actor, mask)

    def observe(self):
        """Return actor features, additional privileged critic features, valid-action mask."""
        return self._observe(True)

    def local(self):
        """Return actor features and action mask for decentralized inference."""
        return self._observe(False)

    def reactive(self):
        """Current visible cone, pose relative to lander, link flags and elapsed time."""
        result = np.empty((self.batch_size, self.team_size, REACTIVE_DIM), dtype=np.float32)
        self._check(self._lib.lm_reactive(self._active(), result.ctypes.data))
        return result

    def step(self, actions):
        handle = self._active()
        actions = np.asarray(actions)
        if actions.shape != (self.batch_size, self.team_size) or actions.dtype.kind not in "iu":
            raise ValueError("actions must be an integer array of shape (batch_size, team_size)")
        # Native validation checks all action codes before mutating any lane.
        if actions.dtype.itemsize > 4 and (actions.min() < 0 or actions.max() > 3):
            raise ValueError("Unknown rover action")
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        rewards = np.empty((self.batch_size, self.team_size, 4), dtype=np.float32)
        done = np.empty(self.batch_size, dtype=np.bool_)
        self._check(self._lib.lm_step(handle, actions.ctypes.data, rewards.ctypes.data, done.ctypes.data))
        return rewards, done

    def heuristic(self, q=8):
        """Decentralized frontier policy, one primitive action per rover."""
        if q < 1:
            raise ValueError("The report threshold q must be positive")
        actions = np.empty((self.batch_size, self.team_size), dtype=np.int32)
        self._check(self._lib.lm_heuristic(self._active(), q, actions.ctypes.data))
        return actions

    def run_heuristic(self, q=8):
        """Run the frontier strategy through termination for every lane."""
        if q < 1:
            raise ValueError("The report threshold q must be positive")
        self._check(self._lib.lm_run_heuristic(self._active(), q))
        return self.metrics()

    def random_actions(self, rng: np.random.Generator):
        """Sample uniformly among each rover's currently eligible actions."""
        _, mask = self.local()
        return (rng.random(mask.shape[:2]) * mask.sum(axis=-1)).astype(np.int32)

    def metrics(self):
        values = np.empty((self.batch_size, len(METRICS)), dtype=np.float64)
        self._check(self._lib.lm_metrics(self._active(), values.ctypes.data))
        return dict(zip(METRICS, values.T))

    def state(self):
        shape = (self.batch_size, self.team_size)
        arrays = {
            "pos": np.empty(shape, np.int32), "heading": np.empty(shape, np.int32),
            **{name: np.empty(self.batch_size, np.int32) for name in ("t", "delivered", "target")},
        }
        self._check(self._lib.lm_state(self._active(), *(a.ctypes.data for a in arrays.values())))
        return arrays
