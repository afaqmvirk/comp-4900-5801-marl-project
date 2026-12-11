"""Private nearest-unseen navigation with a public geographic division of labor."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import numpy as np
from .ship_mission import ROOT,read,save
from .evaluate import write_csv
from .maps import load_pool

OUT=ROOT/"strip"
CONFIGS={f"a{axis}p{p}s{s}r{ret}":(axis,p,s,ret) for axis in range(4)
         for p in (4,16,48,128) for s in (0,3) for ret in (1,2)}


@lru_cache(maxsize=1)
def library():
    from .slot_env import _library
    native=Path(__file__).resolve().parents[1]/"native"
    compiler=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    base=Path(_library()._name).parent
    source=native/"ship_strip.cpp"
    key=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    path=base/("strip-"+key+(".dll" if os.name=="nt" else ".so"))
    if not path.exists():
        tmp=base/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([compiler,"-std=c++17","-O3","-march=native","-DNDEBUG","-shared",
                            "-static" if os.name=="nt" else "-fPIC",str(source),str(native/"sim.cpp"),
                            str(native/"features.cpp"),"-o",str(tmp)],check=True)
            try:
                tmp.replace(path)
            except PermissionError:
                if not path.exists():
                    raise
        finally:
            tmp.unlink(missing_ok=True)
    lib=ct.CDLL(str(path))
    lib.ship_strip.argtypes=[ct.c_void_p]*3
    lib.ship_strip.restype=ct.c_int
    return lib


class Strip:
    def __init__(self,settings):
        self.settings=np.array(settings,np.int32)

    def motor(self,env,local,mask,u):
        acts=np.empty((len(local),3),np.int32)
        if library().ship_strip(env._active(),self.settings.ctypes.data,acts.ctypes.data):
            raise ValueError("Unsupported strip-planner environment")
        return acts


def load_motor(name):
    if name in ("selected","second","third"):
        name=read(OUT/"selected.json")[name]
    return Strip(CONFIGS[name])


def screen(spec):
    from .ship_mission import missions,load_radio
    name,validation=spec
    maps=load_pool("data/val64.npz") if validation else load_pool("data/train64.npz")[:48]
    rows=missions(maps,load_motor(name),load_radio("hand"))
    write_csv(OUT/("validation" if validation else "train")/f"{name}.csv",rows)
    return dict(name=name,**{k:float(np.mean([r[k] for r in rows])) for k in ("objective","coverage","poi_coverage")})


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    library()
    with ProcessPoolExecutor(3) as ex:
        first=sorted(ex.map(screen,[(s,False) for s in CONFIGS]),key=lambda r:-r["objective"])
        finalists=[r["name"] for r in first[:12]]
        scores=sorted(ex.map(screen,[(s,True) for s in finalists]),key=lambda r:-r["objective"])
    write_csv(OUT/"train.csv",first)
    write_csv(OUT/"validation.csv",scores)
    save(OUT/"selected.json",dict(zip(("selected","second","third"),[s["name"] for s in scores[:3]])))
    print(scores[:3])
