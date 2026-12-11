"""Private, deterministic survey motor proposals on the original physical state.

Each candidate is a known passable cell with a cardinally adjacent unknown cell
in the intended viewing direction. Search expands at most 48 known cells, up to
three extra breadth-first layers after finding the first frontier. Every weight
multiplies the following signed feature, in order.

1. Negative estimated forward and quarter-turn ticks on the chosen BFS path,
   including the final turn to view the frontier, divided by eight.
2. Unknown fraction of 15 cells in the candidate's next three cone layers.
   Off-map cells add zero. The estimate uses only the rover's private mask.
3. Manhattan progress from current position to the frontier toward an assigned
   corner, divided by six. Rover IDs 0,1,2 receive the three farthest corners
   from the public lander; row-major corner ID breaks distance ties.
4. Increase in Manhattan separation from the nearest last-known peer location,
   divided by six. Without a known peer this contributes zero.
5. Negative initial turn count (0, 1, or 2 quarter turns) divided by two.
6. Manhattan progress toward the public lander, divided by six.
7. Private unknown fraction in the map-aligned 8 by 8 block containing the
   frontier. Boundary blocks count only on-map cells.

Features 3, 4, 6 and 7 refer to the adjacent frontier cell the rover will view.
In a fully mapped local window the bounded route approaches the private map's
nearest unknown cell. Distinct weight vectors and return margins may share a
simulator batch; the same lane's weights are shared by its three rovers.
"""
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

import numpy as np

FEATURES = ("negative_path_ticks", "view_gain", "sector_progress", "peer_separation",
            "negative_initial_turns", "lander_progress", "unmapped_block")
CLOSEST = (1., 0., 0., 0., 0., 0., 0.)


@lru_cache(maxsize=1)
def _library():
    native = Path(__file__).resolve().parents[1] / "native"
    sources = [native/n for n in ("sim.cpp","features.cpp","survey_bridge.cpp")]
    compiler = shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required for survey proposals")
    flags = ["-std=c++17","-O3","-march=native","-DNDEBUG","-shared",
             "-static" if os.name=="nt" else "-fPIC"]
    checksum = hashlib.sha256(repr((compiler,os.stat(compiler).st_mtime_ns,flags,platform.uname())).encode())
    for p in (*sources,native/"bridge.cpp",native/"features.hpp",native/"sim.hpp"):
        checksum.update(p.read_bytes())
    directory = Path(tempfile.gettempdir())/"lunar-marl-native"/checksum.hexdigest()[:24]
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/("survey.dll" if os.name=="nt" else "libsurvey.so")
    if not path.exists():
        tmp = directory/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([compiler,*flags,*map(str,sources),"-o",str(tmp)],check=True)
            try:
                tmp.replace(path)
            except PermissionError:
                if not path.exists():
                    raise
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(path))
    lib.survey_actions.argtypes = [ct.c_void_p]*4
    lib.survey_actions.restype = ct.c_int
    lib.lm_error.argtypes = []
    lib.lm_error.restype = ct.c_char_p
    return lib


def proposals(env, weights, margins=2.):
    """Return int32 LEFT/RIGHT/FORWARD [B,3] without changing mission state.

    weights accepts [7], [1,7], or [B,7]; margins accepts scalar, [1], or [B].
    Negative margins disable return mode. Otherwise a rover with unacknowledged
    target cells returns while remaining ticks < margin * Manhattan distance to
    lander + 8. On direct contact it alternates turns, waiting for the external
    slot scheduler to deliver its packet. The trigger is reconsidered every tick.
    """
    from .env import BatchEnv
    from .slot_env import SlotEnv
    if not isinstance(env,(SlotEnv,BatchEnv)) or env.team_size != 3:
        raise ValueError("Survey proposals require a three-rover physical environment")
    handle = env._active()
    w = np.asarray(weights,dtype=np.float32)
    m = np.asarray(margins,dtype=np.float32)
    n = env.batch_size
    if w.shape not in ((7,),(1,7),(n,7)) or m.shape not in ((),(1,),(n,)):
        raise ValueError("Expected seven weights and one margin per lane")
    if not np.isfinite(w).all() or not np.isfinite(m).all():
        raise ValueError("Planner arguments must be finite")
    w = np.ascontiguousarray(np.broadcast_to(w,(n,7)))
    m = np.ascontiguousarray(np.broadcast_to(m,(n,)))
    out = np.empty((n,3),np.int32)
    lib = _library()
    if lib.survey_actions(handle,w.ctypes.data,m.ctypes.data,out.ctypes.data):
        raise ValueError(lib.lm_error().decode(errors="replace"))
    return out
