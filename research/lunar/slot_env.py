"""One shared science-data slot over the sealed three-rover mapping simulator.

On ticks period, 2*period, ... the ordered invite rotates through (0,1), (1,2),
(2,0), (1,0), (2,1), (0,2). The invited pair can exchange a reliable low-rate
control bit independently of data line of sight. Eligibility requires at least
one physical recipient. A send uses the sender's entire primitive action.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import uuid
import weakref

import numpy as np

from .env import BatchEnv, OBS_DIM, CRITIC_DIM


@lru_cache(maxsize=1)
def _library():
    native = Path(__file__).resolve().parents[1] / "native"
    sources = [native / name for name in ("sim.cpp", "features.cpp", "slot_bridge.cpp")]
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Install a C++17 compiler or set CXX.")
    flags = ["-std=c++17", "-O3", "-march=native", "-DNDEBUG", "-shared",
             "-static" if os.name == "nt" else "-fPIC"]
    fingerprint = hashlib.sha256(repr((compiler, os.stat(compiler).st_mtime_ns, flags,
                                       platform.uname())).encode())
    for source in [*sources, native / "bridge.cpp", native / "sim.hpp", native / "features.hpp"]:
        fingerprint.update(source.read_bytes())
    directory = Path(tempfile.gettempdir()) / "lunar-marl-native" / fingerprint.hexdigest()[:24]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("slots.dll" if os.name == "nt" else "libslots.so")
    if not path.is_file():
        tmp = directory / (uuid.uuid4().hex + path.suffix)
        try:
            subprocess.run([compiler, *flags, *map(str, sources), "-o", str(tmp)], check=True)
            try:
                tmp.replace(path)
            except PermissionError:
                if not path.is_file():
                    raise
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(path))
    ptr, num = ct.c_void_p, ct.c_int
    declarations = {
        "slot_create": (num, [num, num, num, num, ct.POINTER(ptr)]),
        "slot_destroy": (None, [ptr]), "slot_physics": (ptr, [ptr]),
        "slot_reset": (num, [ptr, num, ptr, ptr, num]),
        "slot_clone": (num, [ptr, num, ptr, ct.POINTER(ptr)]),
        "slot_signals": (num, [ptr, ptr, ptr]), "slot_audit": (num, [ptr, ptr]),
        "slot_step": (num, [ptr, ptr, ptr, ptr, ptr]),
        "lm_error": (ct.c_char_p, []), "lm_observe": (num, [ptr, ptr, ptr, ptr]),
        "lm_state": (num, [ptr] * 6), "lm_metrics": (num, [ptr, ptr]),
        "lm_reactive": (num, [ptr, ptr]), "lm_heuristic": (num, [ptr, num, ptr]),
    }
    for name, (result, arguments) in declarations.items():
        method = getattr(lib, name)
        method.restype, method.argtypes = result, arguments
    if (lib.lm_actor_dim(), lib.lm_critic_dim()) != (OBS_DIM, CRITIC_DIM):
        raise RuntimeError("Slot simulator and actor/critic feature dimensions disagree")
    return lib


class SlotEnv:
    """Batched role-based arbitration with unchanged physical map and reward dynamics.

    local() returns the physical four-action mask. Navigation policies supply only
    LEFT, RIGHT or FORWARD to step(). Information in audit() is for measurement.
    """
    # These read-only queries operate directly on the same physical batch type.
    _active = BatchEnv._active
    _check = BatchEnv._check
    _observe = BatchEnv._observe
    local = BatchEnv.local
    observe = BatchEnv.observe
    reactive = BatchEnv.reactive
    heuristic = BatchEnv.heuristic
    metrics = BatchEnv.metrics
    state = BatchEnv.state
    reset = BatchEnv.reset
    close = BatchEnv.close
    __enter__ = BatchEnv.__enter__
    __exit__ = BatchEnv.__exit__

    def __init__(self, batch_size, horizon=512, period=8, team_size=3, radio_range=0):
        if team_size != 3:
            raise ValueError("Shared-slot arbitration requires exactly three rovers")
        self._lib = _library()
        slot = ct.c_void_p()
        self._check(self._lib.slot_create(batch_size, horizon, period, radio_range, ct.byref(slot)))
        self._install(slot, batch_size, horizon, period, radio_range, None)

    def _install(self, slot, batch_size, horizon, period, radio_range, side):
        self._slot = slot
        self._finalize = weakref.finalize(self, self._lib.slot_destroy, slot)
        self._handle = ct.c_void_p(self._lib.slot_physics(slot))
        self.batch_size, self.team_size = batch_size, 3
        self.horizon, self.period, self.radio_range = horizon, period, radio_range
        self._side = side
        self._default_grants = np.zeros(batch_size, dtype=np.int32)

    def reset_at(self, indices, maps):
        """Reset only selected lanes, including feature history and slot clocks."""
        if not self._finalize.alive:
            raise RuntimeError("Environment is closed")
        ids, grids = np.asarray(indices), np.asarray(maps)
        if grids.ndim != 3 or grids.shape[1] != grids.shape[2] or grids.dtype != np.uint8:
            raise ValueError("maps must be a square uint8 terrain for each selected lane")
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) != len(grids):
            raise ValueError("indices must be one integer per input map")
        if not len(ids):
            return
        if ids.min() < 0 or ids.max() >= self.batch_size or len(np.unique(ids)) != len(ids):
            raise ValueError("reset indices must identify distinct lanes in the batch")
        if len(ids) != self.batch_size and self._side != grids.shape[1]:
            raise ValueError("Initialize or change terrain size by resetting all lanes")
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        grids = np.ascontiguousarray(grids)
        self._check(self._lib.slot_reset(self._slot, len(ids), ids.ctypes.data,
                                         grids.ctypes.data, grids.shape[1]))
        self._side = grids.shape[1]

    def clone(self, indices=None):
        """Deep-copy selected complete mission states. Repeated lane IDs fork branches."""
        self._active()
        ids = np.arange(self.batch_size, dtype=np.int32) if indices is None else np.asarray(indices)
        if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= self.batch_size):
            raise ValueError("clone indices must identify one or more valid lanes")
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        slot = ct.c_void_p()
        self._check(self._lib.slot_clone(self._slot, len(ids), ids.ctypes.data, ct.byref(slot)))
        child = object.__new__(type(self))
        child._lib = self._lib
        child._install(slot, len(ids), self.horizon, self.period, self.radio_range, self._side)
        return child

    def slot(self):
        """Return pre-transition invitations and each rover's private packet/link signals.

        pending includes all locally known, personally unacknowledged target cells,
        including known POI. A peer's upload does not clear another rover's backlog.
        eligible includes every rover with any current physical recipient, even on a
        non-slot tick. requester and holder are -1 outside scheduled live slots.
        """
        self._active()
        pair = np.empty((self.batch_size, 2), np.int32)
        info = np.empty((self.batch_size, 3, 4), np.int32)
        self._check(self._lib.slot_signals(self._slot, pair.ctypes.data, info.ctypes.data))
        direct, peer = info[:, :, 2].astype(bool), info[:, :, 3].astype(bool)
        return dict(requester=pair[:, 0], holder=pair[:, 1], due=pair[:, 0] >= 0,
                    pending=info[:, :, 0], pending_poi=info[:, :, 1],
                    direct=direct, peer=peer, eligible=direct | peer)

    def step(self, motors, grant=None):
        """Apply motors and one role-relative grant per lane (1 requester, 0 holder).

        On a slot a sole radio-eligible invitee transmits automatically. If both
        are eligible, the grant selects one. Off-slot and terminal grants are ignored.
        Every granted packet contains the full map known to that sender.
        """
        self._active()
        motors = np.asarray(motors)
        if motors.shape != (self.batch_size, 3) or motors.dtype.kind not in "iu":
            raise ValueError("motors must be an integer array of shape (batch_size, 3)")
        if motors.dtype.itemsize > 4 and (motors.min() < 0 or motors.max() > 2):
            raise ValueError("expected motor actions 0..2")
        motors = np.ascontiguousarray(motors, dtype=np.int32)
        grants = self._default_grants if grant is None else np.asarray(grant)
        if grants.dtype.kind not in "biu" or (grants.ndim > 0 and grants.shape != (self.batch_size,)):
            raise ValueError("grant must be a scalar bit or an array with one bit per lane")
        if grants.ndim == 0:
            bit = int(grants)
            if bit not in (0, 1):
                raise ValueError("expected binary grants")
            grants = np.full(self.batch_size, bit, np.int32) if bit else self._default_grants
        elif grants.dtype.itemsize > 4 and (grants.min() < 0 or grants.max() > 1):
            raise ValueError("expected binary grants")
        grants = np.ascontiguousarray(grants, dtype=np.int32)
        rewards = np.empty((self.batch_size, 3, 4), np.float32)
        done = np.empty(self.batch_size, np.bool_)
        self._check(self._lib.slot_step(self._slot, motors.ctypes.data, grants.ctypes.data,
                                        rewards.ctypes.data, done.ctypes.data))
        return rewards, done

    def audit(self):
        """Ground-truth mission/POI counts, pose and arbitration history for evaluation."""
        self._active()
        row = np.empty((self.batch_size, 23), np.int32)
        self._check(self._lib.slot_audit(self._slot, row.ctypes.data))
        scalar = ("t", "done", "target", "poi_count", "delivered", "delivered_poi",
                  "slots", "contested", "single", "empty", "last_sender")
        result = {name: row[:, index] for index, name in enumerate(scalar)}
        result["done"] = result["done"].astype(bool)
        for name, start in (("pos", 11), ("heading", 14), ("granted", 17), ("last_actions", 20)):
            result[name] = row[:, start:start+3]
        return result


def verify_slot_trace(trace):
    """Independently check one mission's arbitration, geometry, packet history and reward.

    Uses the replay_check JSON format plus period (default 8), motors (three proposed
    navigation actions per frame), and grant (one binary role decision per frame).
    Returns all thirteen physical metrics and the independently rebuilt slot counts.
    """
    from .replay_check import clear_segment, verify

    physics = verify(trace)
    if trace.get("auto_send", False) or not trace.get("peer", True):
        raise ValueError("slot missions require explicit broadcast actions with peer transport")
    terrain = trace["terrain"]
    side = len(terrain)
    hazards = {(x, y) for y, row in enumerate(terrain) for x, value in enumerate(row) if value == 1}
    lander, = [(x, y) for y, row in enumerate(terrain) for x, value in enumerate(row) if value == 3]
    cap = trace.get("radio_range", 0)
    period = trace.get("period", 8)
    if period < 1 or cap < 0:
        raise ValueError("invalid period or data radio range")

    def linked(a, b):
        dx, dy = a[0] - b[0], a[1] - b[1]
        return (not cap or dx*dx + dy*dy <= cap*cap) and clear_segment(a, b, hazards)

    slots = contested = single = empty = 0
    granted = [0, 0, 0]
    for frame in trace["frames"]:
        tick = frame["t"]
        expected = list(frame["motors"])
        grant = frame["grant"]
        if len(expected) != 3 or any(a not in (0, 1, 2) for a in expected) or grant not in (0, 1):
            raise ValueError(f"invalid proposed motor or grant at tick {tick}")
        if tick % period == 0:
            # First lap invites consecutive clockwise IDs; the second swaps their roles.
            pair = (slots % 3, (slots + 1) % 3)
            if (slots // 3) % 2:
                pair = pair[::-1]
            slots += 1
            pos = [(p % side, p // side) for p in frame["pos"]]
            eligible = [i for i in pair if any(linked(pos[i], other)
                        for other in [lander, *(p for j, p in enumerate(pos) if j != i)])]
            if len(eligible) == 2:
                contested += 1
                sender = pair[0] if grant else pair[1]
            elif len(eligible) == 1:
                single += 1
                sender, = eligible
            else:
                empty += 1
                sender = None
            if sender is not None:
                expected[sender] = 3
                granted[sender] += 1
        if expected != list(frame["actions"]):
            raise ValueError(f"tick {tick} arbitration gives {expected}, recorded {frame['actions']}")
    return {**physics, "slots": slots, "contested": contested, "single": single,
            "empty": empty, "granted": granted}
