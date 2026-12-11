"""Private terrain-density adaptation of the released three-rover sweep controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import uuid
import weakref

import numpy as np

from .maps import make_map, load_pool, digest
from .ship_mission import read, save, missions, load_radio
from .ship_maps import historical_hashes
from . import team_planner as team


OUT = Path("results/ship/adaptive")
TERRAINS = {"dense25": (340921, 384, .25), "nominal15": (340923, 512, .15),
            "sparse08": (340925, 192, .08)}
FIELDS = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois")
DRAW = 740911


def prepare():
    used = historical_hashes()
    for p in Path("results/ship/pools").glob("*.json"):
        used.update(read(p)["ids"])
    base = OUT / "maps"
    base.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for name, (seed, count, density) in TERRAINS.items():
        path = base / (name + ".npz")
        if not path.exists():
            rng = np.random.default_rng(np.random.SeedSequence([58014900, seed]))
            grids = []
            while len(grids) < count:
                grid, _ = make_map(rng, 64, density)
                if grid is not None:
                    grids.append(grid)
            np.savez_compressed(path, maps=np.stack(grids))
        maps = load_pool(path)
        ids = [digest(m) for m in maps]
        if maps.shape != (count,64,64) or len(set(ids)) != count or used.intersection(ids):
            raise ValueError(f"Repeated or malformed terrain in {name}")
        used.update(ids)
        manifest[name] = dict(ids=ids, sha256=digest(maps), seed=[58014900,seed], count=count,
                              density_requested=density, density_realized=float((maps==1).mean()))
    seal = base / "manifest.json"
    if seal.exists() and read(seal) != manifest:
        raise ValueError("Development terrain seal mismatch")
    save(seal, manifest)


@lru_cache(maxsize=1)
def library():
    directory = Path(__file__).resolve().parents[1] / "native"
    sources = [directory / f for f in ("sim.cpp","features.cpp","ship_adaptive.cpp")]
    cxx = shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("The adaptive navigator requires a C++17 compiler")
    flags = ["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    h = hashlib.sha256(repr((cxx,os.stat(cxx).st_mtime_ns,flags,platform.uname())).encode())
    for p in [*sources, *(directory / f for f in ("ship_dense_hand.cpp","team_planner.cpp","bridge.cpp","sim.hpp","features.hpp"))]:
        h.update(p.read_bytes())
    folder = Path(tempfile.gettempdir()) / "lunar-marl-native" / h.hexdigest()[:24]
    folder.mkdir(parents=True,exist_ok=True)
    path = folder / ("adaptive.dll" if os.name=="nt" else "adaptive.so")
    if not path.exists():
        tmp = folder / (uuid.uuid4().hex + path.suffix)
        try:
            subprocess.run([cxx,*flags,*map(str,sources),"-o",str(tmp)],check=True)
            try: tmp.replace(path)
            except PermissionError:
                if not path.is_file(): raise
        finally: tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    for name, args, result in (("adaptive_create",[ct.c_int,ct.POINTER(ptr)],ct.c_int),
                               ("adaptive_destroy",[ptr],None),("adaptive_motor",[ptr]*7,ct.c_int),
                               ("lm_error",[],ct.c_char_p)):
        method = getattr(lib,name)
        method.argtypes = args
        method.restype = result
    return lib


@lru_cache(maxsize=1)
def original():
    return np.array(read(Path("results/ship/roles/selected.json"))["settings"]["learned"],np.float32)


class AdaptiveMotor:
    def __init__(self, specialist, gate, mode=1, trace=False):
        settings = np.asarray(specialist,np.float32)
        if settings.shape[-1]==len(team.PARAMETERS):
            col=np.ones((*settings.shape[:-1],1),np.float32)
            settings=np.concatenate((settings,-col,0*col),axis=-1)
        self.settings = settings[None] if settings.ndim==2 else settings
        if self.settings.ndim!=3 or self.settings.shape[1:]!=(3,len(team.PARAMETERS)+2):
            raise ValueError("A complete sweep configuration is required for each role")
        if len(gate)==3: gate=(*gate,0)
        if mode not in (0,1,2) or len(gate)!=4 or gate[0]<0 or not 0<=gate[1]<=1000 or gate[2]<1 or gate[3]<0:
            raise ValueError("Invalid adaptive gate")
        self.gate = np.array([mode,*gate],np.int32)
        self.trace = [] if trace else None
        self.env = self.release = None
        self.lib = library()

    def motor(self,env,local,mask,u):
        n = env.batch_size
        if self.env is None or self.env() is not env:
            if self.release: self.release()
            if env.team_size!=3 or len(self.settings) not in (1,n):
                raise ValueError("Navigator lane count mismatch")
            self.env = weakref.ref(env)
            self.params = np.ascontiguousarray(np.broadcast_to(self.settings,(n,3,len(team.PARAMETERS)+2)))
            self.ptr = ct.c_void_p()
            if self.lib.adaptive_create(n,ct.byref(self.ptr)):
                raise RuntimeError(self.lib.lm_error().decode())
            self.release = weakref.finalize(self,self.lib.adaptive_destroy,self.ptr)
            self.last = np.empty((n,3,3),np.int32)
            self.calls = 0
        out = np.empty((n,3),np.int32)
        if self.lib.adaptive_motor(env._active(),self.ptr,original().ctypes.data,self.params.ctypes.data,
                                   self.gate.ctypes.data,out.ctypes.data,self.last.ctypes.data):
            raise RuntimeError(self.lib.lm_error().decode())
        if self.trace is not None and self.calls%8==0:
            self.trace.append(self.last[:,:,:2].copy())
        self.calls += 1
        return out


@lru_cache(maxsize=3)
def pool(name):
    grids = load_pool(OUT / "maps" / (name+".npz"))
    if digest(grids)!=read(OUT/"maps/manifest.json")[name]["sha256"]:
        raise ValueError("Development terrain seal mismatch")
    return grids


def profile(job):
    name,start,stop = job
    path = OUT / "profiles" / f"{name}_{start}_{stop}.npz"
    path.parent.mkdir(parents=True,exist_ok=True)
    ids = np.arange(start,stop)
    if not path.exists():
        m = AdaptiveMotor(original(),(1,1000,1),mode=0,trace=True)
        rows = missions(pool(name)[ids],m,load_radio("residual"),map_ids=ids,batch=len(ids),draw=DRAW)
        np.savez_compressed(path,ids=ids,trace=np.stack(m.trace,axis=1),
                            endpoints=[[r[k] for k in FIELDS] for r in rows])
    return path


def calibrate(ex):
    groups = {"nominal15":256, "sparse08":96, "dense25":96}
    jobs = [(name,i,min(i+32,n)) for name,n in groups.items() for i in range(0,n,32)]
    paths = list(ex.map(profile,jobs))
    traces = {}
    for name in groups:
        traces[name] = np.concatenate([np.load(p)["trace"] for p in paths if p.stem.startswith(name)])
    # Offer a range of operating points using only the original rover's personal history.
    # Mission-based development selection follows, with the same opportunities for each family.
    candidates = []
    for minimum in (128,192,256,320,400,512,640,768):
        for threshold in range(85,156,5):
          for slope in (0,15,25,35,50,70):
            def activation(tr,cut):
                cut=cut+slope*np.maximum(0,1100-tr[...,0])/700
                eligible = (tr[...,0]>=minimum)&(1000*tr[...,1]>=cut*tr[...,0])
                yes = eligible[:,:-2]&eligible[:,1:-1]&eligible[:,2:]
                return np.where(yes.any(axis=1),8*(yes.argmax(axis=1)+2),512)
            if (activation(traces["sparse08"],threshold)<512).any():
                continue
            false=int((activation(traces["nominal15"],threshold)<512).any(1).sum())
            dense = activation(traces["dense25"],threshold)
            candidates.append(dict(gate=[minimum,threshold,3,slope],active_ticks=float((512-dense).mean()),
                                   nominal_maps=false,dense_rovers=int((dense<512).sum()),
                                   dense_maps=int((dense<512).any(1).sum())))
    if not candidates: raise RuntimeError("No candidate gate was specific to dense terrain")
    selected={str(budget):max((c for c in candidates if c["nominal_maps"]<=budget),
                               key=lambda c:(c["active_ticks"],c["gate"][1],c["gate"][0]))
              for budget in (0,2,8,24,64)}
    save(OUT/"gate.json",dict(selected=selected,candidates=candidates,calibration=groups))
    print("Calibration",selected,flush=True)


SEEDS = (167,349,587,823)
AXES = ("radius","sector","travel","spacing","sweep_fraction","scan","return_factor",
        "return_reserve","lifetime","grid","distance_floor","cargo_reserve")
ALL = (*team.PARAMETERS,"distance_floor","cargo_reserve")
IX = [ALL.index(k) for k in AXES]
SCALES = np.array([1,1.8,.45,1.25,.09,1,.32,7,8,.65,.30,12])
LOW = np.array([2,0,.3,4,.45,0,.5,0,15,2,0.,-35])
HIGH = np.array([7,12,3.5,14,1,24,2.8,52,80,6,1.4,35])
STAGES = ("all","near","far","strip","all","all")
RANGES = {"dense25":(range(192),range(192,288),range(288,384)),
          "nominal15":(range(256),range(256,384),range(384,512)),
          "sparse08":(range(96),range(96,144),range(144,192))}


def extended(a, floor=-1, cargo=0):
    a=np.asarray(a,np.float32)
    if a.ndim==1:a=np.broadcast_to(a,(3,len(team.PARAMETERS)))
    col=np.ones((3,1),np.float32)
    return np.concatenate([a,floor*col,cargo*col],axis=-1)


def fixed_bank():
    h148=read(Path("results/ship/dense_hand/selected.json"))["policies"]["dense"]
    if (h148["tick"],h148["pattern"],h148["safe"])!=(-1,0,1):
        raise ValueError("Hand dense prior changed")
    prior=extended([h148["dense"][k] for k in team.PARAMETERS],.5)
    base=extended(original())
    bank={"h148":prior,"original":base}
    for key in ("selected","structured"):
        bank[key]=extended([team.load_selected(key)[k] for k in team.PARAMETERS])
    for name,anchor in (("h",prior),("role",base)):
        for factor,reserve,floor in ((1.,8,.25),(1.2,18,.5),(1.5,16,.5),(1.8,20,.75)):
            for cargo in (0,12):
                x=anchor.copy()
                x[:,[ALL.index(k) for k in ("return_factor","return_reserve","distance_floor","cargo_reserve")]]=[factor,reserve,floor,cargo]
                bank[f"{name}_{factor}_{reserve}_{floor}_{cargo}"]=x
    return bank


def decode(vector):
    p=fixed_bank()["h148"].copy()
    raw=p[:,IX]+vector*SCALES
    values=np.clip(raw,LOW,HIGH)
    for k in ("radius","spacing","return_reserve","lifetime","grid"):
        j=AXES.index(k);values[:,j]=np.rint(values[:,j])
    j=AXES.index("scan")
    values[:,j]=np.where(vector[:,j]<=.6,0,np.clip(np.rint(25-3*vector[:,j]),12,24))
    p[:,IX]=values
    return p


def gates():
    return {**{k:(1,r["gate"]) for k,r in read(OUT/"gate.json")["selected"].items()},
            "always":(2,[0,0,1,0]),"never":(0,[0,0,1,0])}


def outcomes(name,ids,settings,gate,batch_maps=128):
    ids=np.asarray(ids,dtype=int)
    per=max(1,batch_maps//len(ids))
    scores=[];switches=[]
    mode,cut=gates()[gate]
    for start in range(0,len(settings),per):
        subset=settings[start:start+per]
        mid=np.tile(ids,len(subset))
        m=AdaptiveMotor(np.repeat(subset,len(ids),axis=0),cut,mode=mode)
        rows=missions(pool(name)[mid],m,load_radio("residual"),map_ids=mid,batch=len(mid),draw=DRAW)
        if not np.array_equal(mid,[r["map"] for r in rows]):raise ValueError("Mission order changed")
        scores.extend(np.array([[r[k] for k in FIELDS] for r in rows]).reshape(len(subset),len(ids),-1))
        switches.extend(m.last[...,2].reshape(len(subset),len(ids),3))
    return np.stack(scores),np.stack(switches)


def protocol():
    path=OUT/"protocol.json"
    meta=dict(phase="Development only",draw=DRAW,radio="residual",clock=512,period=8,
              maps={k:[list(z) for z in v] for k,v in RANGES.items()},fields=FIELDS,
              gate="Use private direct sensor counts every eight ticks, exclude the public launch patch. Require three consecutive samples. Cutoff in per-thousand = threshold + slope*max(0,1100-n)/700.",
              gate_selection="Five calibrated gates with calibration-map false-switch caps 0,2,8,24,64 out of 256 nominal and zero of 96 sparse. Within each cap maximize dense rover-ticks exposed. Also evaluate always-specialist for selection and deployment.",
              dense_prior="The prior h148 is the archived independent hand specialist. Reuse its private known-route return duration. Fit sweep, travel and return parameters by geographic role plus a private undelivered cargo adjustment to the closing reserve.",
              axes=AXES,scales=SCALES.tolist(),limits=[LOW.tolist(),HIGH.tolist()],seeds=SEEDS,
              optimizer="Paired rank-based search. Six generations per seed; 15 candidates and 20 common dense maps per generation. The positive-feedback arm ranks terminal equal-area/POI objective. The randomized arm uses independent uniform permutations for the update. Both retain each winning draw and updated mean. Shared perturbations, terrain and gates. Start at h148.",
              advancement="Use 48 development training terrains IDs 144:192 to screen proposals. Train uses only 0:144. Advance two distinct proposals per seed per arm, plus h148 and original as fallback. Advance up to eight fixed hands plus h148 and original. Evaluate 96 dense and 128 nominal selection maps for each crossed gate and finalist, maintaining outcomes for every considered control.",
              selection="For each family choose greatest mean dense objective among candidates retaining nominal coverage and POI fractions each within 0.0025 of the frozen role reference. Identical gates for the three families. Selected deploys the best learned or hand policy according to this constraint; sham is diagnostic. Explicit ungated winner and original provided. Final development audit on 96 dense, 128 nominal, 48 sparse. All final held-out confirmation belongs to a separate evaluator.",
              hand_candidates={k:v.tolist() for k,v in fixed_bank().items()})
    if path.exists() and read(path)!=json.loads(json.dumps(meta)):raise ValueError("Adaptive protocol changed")
    save(path,meta)


def train(seed):
    out=OUT/"fits"/str(seed);out.mkdir(parents=True,exist_ok=True)
    if (out/"finalists.npz").exists():return
    rng=np.random.default_rng([439021,seed]);shuf=np.random.default_rng([762341,seed])
    modes=("learned","sham")
    center={k:np.zeros((3,len(AXES))) for k in modes}
    width={k:np.ones_like(center[k]) for k in modes}
    best={k:center[k].copy() for k in modes}
    finalists={k:[] for k in modes}
    for j,stage in enumerate(STAGES):
        eps=rng.normal(size=(6,3,len(AXES)))
        if stage=="all":
            # Simultaneous common and role-dependent changes preserve useful shared settings.
            eps=.8*eps[:,:1]+.5*eps
            active=[0,1,2]
        else:
            active=[{"near":0,"far":1,"strip":2}[stage]]
            eps[:,[i for i in range(3) if i not in active]]=0.
        ids=rng.choice(144,20,replace=False)
        gate=("always","64","64","always","24","64")[j]
        for k in modes:
            c=center[k];w=width[k]
            vec=np.clip(np.concatenate([c[None],best[k][None],np.zeros_like(c[None]),c+w*eps,c-w*eps]),-3,3)
            pop=np.stack([decode(v) for v in vec])
            y,sw=outcomes("dense25",ids,pop,gate)
            rank=np.argsort(-y[:,:,0].mean(1),kind="stable") if k=="learned" else shuf.permutation(len(vec))
            elites=vec[rank[:4]];best[k]=elites[0].copy()
            center[k]=.28*c+.72*elites.mean(0)
            width[k][active]=np.maximum(.33,.35*w[active]+.65*elites[:,active].std(0))
            finalists[k].extend([best[k].copy(),center[k].copy()])
            np.savez_compressed(out/f"{k}_{j}.npz",ids=ids,vectors=vec,settings=pop,outcomes=y,
                                switches=sw,rank=rank,center=center[k],width=width[k],gate=gate)
        print("Density fit",seed,j+1,flush=True)
    np.savez_compressed(out/"finalists.npz",**finalists)


def screen(job):
    family,seed=job
    path=OUT/"screen"/f"{family}_{seed}.npz"
    if path.is_file():return path
    if family=="hand":
        bank=fixed_bank();names=list(bank);settings=np.stack(list(bank.values()))
    else:
        with np.load(OUT/"fits"/str(seed)/"finalists.npz") as z:
            settings=np.stack([decode(v) for v in z[family]])
        names=[f"{family}_{seed}_{i}" for i in range(len(settings))]
    ids=np.arange(144,192)
    reports=np.stack([outcomes("dense25",ids,settings,g)[0] for g in ("always","64")])
    scores=reports[:,:,:,0].mean((0,2))
    shortlisted=[];known=set()
    for i in np.argsort(-scores,kind="stable"):
        sign=reports[:,i,:,:].tobytes()
        if sign in known:continue
        known.add(sign);shortlisted.append(i)
        if len(shortlisted)==(8 if family=="hand" else 2):break
    np.savez_compressed(path,settings=settings,names=names,ids=ids,reports=reports,shortlist=shortlisted)
    return path


def finalist_job(item):
    key,settings,gate=item
    path=OUT/"selection"/f"{key}_{gate}.npz"
    if path.is_file():return
    arrays={}
    for name in ("dense25","nominal15"):
        ids=np.asarray(RANGES[name][1])
        y,sw=outcomes(name,ids,[settings],gate)
        arrays[name]=y[0];arrays[name+"_switch"]=sw[0];arrays[name+"_ids"]=ids
    np.savez_compressed(path,**arrays)


def select(ex):
    for d in ("screen","selection"): (OUT/d).mkdir(parents=True,exist_ok=True)
    jobs=[("hand",0),*((t,seed) for t in ("learned","sham") for seed in SEEDS)]
    paths=list(ex.map(screen,jobs))
    bank=fixed_bank();configs={};groups={};names={}
    def add(label,settings):
        key=hashlib.sha256(settings.tobytes()).hexdigest()[:20]
        configs[key]=settings;names.setdefault(key,label)
        return key
    base=add("original",bank["original"])
    prior=add("h148",bank["h148"])
    for (family,_),p in zip(jobs,paths):
        groups.setdefault(family,[base,prior])
        with np.load(p) as z:
            for i in z["shortlist"]:
                key=add(str(z["names"][i]),z["settings"][i])
                if key not in groups[family]:groups[family].append(key)
    conditions=list(gates())
    eval_jobs=[(key,v,g) for key,v in configs.items() for g in (["never"] if key==base else conditions[:-1])]
    list(ex.map(finalist_job,eval_jobs))
    def summarize(key,cut):
        with np.load(OUT/"selection"/f"{key}_{cut}.npz") as z:
            return {t:z[t].mean(0).tolist() for t in ("dense25","nominal15")}
    orig=summarize(base,"never")["nominal15"]
    ranking={}
    for fam,keys in groups.items():
        items=[]
        for key in keys:
            for cut in (["never"] if key==base else conditions[:-1]):
                rec=summarize(key,cut);nom=rec["nominal15"]
                items.append(dict(key=key,name=names[key],gate=cut,**rec,
                                  eligible=bool(nom[1]>=orig[1]-.0025 and nom[2]>=orig[2]-.0025)))
        ranking[fam]=items
    best={f:max((r for r in items if r["eligible"]),key=lambda r:r["dense25"][0]) for f,items in ranking.items()}
    winner=max(("learned","hand"),key=lambda f:best[f]["dense25"][0])
    policies={f:dict(settings=configs[r["key"]].tolist(),gate=r["gate"],name=r["name"]) for f,r in best.items()}
    policies["selected"]=policies[winner].copy()
    policies["fixed_dense"]={**policies["selected"],"gate":"always"}
    policies["original"]=dict(settings=configs[base].tolist(),gate="never",name="original")
    policies["h148"]=dict(settings=configs[prior].tolist(),gate="always",name="h148")
    save(OUT/"selected.json",dict(family=winner,policies=policies,selected_rows=best,rankings=ranking,
                                   gates=gates(),fields=FIELDS))
    print("Density development selection",winner,{f:(r["name"],r["gate"],r["dense25"],r["nominal15"]) for f,r in best.items()},flush=True)


def load_motor(name="selected"):
    if name=="original":return AdaptiveMotor(original(),(0,0,1,0),mode=0)
    selection=read(OUT/"selected.json")
    rec=selection["policies"][name]
    mode,gate=selection["gates"][rec["gate"]]
    return AdaptiveMotor(rec["settings"],gate,mode=mode)


def audit_job(job):
    key,arm,name=job
    path=OUT/"audit"/f"{key}_{name}.npz"
    if not path.is_file():
        rec=read(OUT/"selected.json")["policies"][arm]
        ids=np.asarray(RANGES[name][2])
        y,sw=outcomes(name,ids,[rec["settings"]],rec["gate"])
        np.savez_compressed(path,ids=ids,outcomes=y[0],switch=sw[0])
    return path


def audit(ex):
    dest=OUT/"audit";dest.mkdir(parents=True,exist_ok=True)
    policies=read(OUT/"selected.json")["policies"];keys={};first={}
    for arm,rec in policies.items():
        key=hashlib.sha256(json.dumps(rec,sort_keys=True).encode()).hexdigest()[:16]
        keys[arm]=key;first.setdefault(key,arm)
    list(ex.map(audit_job,[(k,a,n) for k,a in first.items() for n in TERRAINS]))
    rng=np.random.default_rng(990013);report={}
    for name in TERRAINS:
        arrays={};means={};switches={};deltas={}
        for arm,key in keys.items():
            with np.load(dest/f"{key}_{name}.npz") as z:
                arrays[arm]=z["outcomes"];s=z["switch"]
                means[arm]=dict(zip(FIELDS,z["outcomes"].mean(0).tolist()))
                switches[arm]=dict(maps=int((s>=0).any(1).sum()),rovers=int((s>=0).sum()),
                                   median_tick=float(np.median(s[s>=0])) if (s>=0).any() else None)
        n=len(arrays["original"]);idx=rng.integers(n,size=(10000,n))
        for a,b in (("selected","original"),("selected","hand"),("selected","h148"),
                    ("selected","sham"),("selected","fixed_dense"),("learned","sham"),("hand","original")):
            d=arrays[a]-arrays[b];boots=d[idx].mean(1)
            deltas[a+"-"+b]={f:[float(d[:,j].mean()),*np.quantile(boots[:,j],[.025,.975]).tolist()]
                              for j,f in enumerate(FIELDS)}
        report[name]=dict(maps=n,means=means,switches=switches,paired_intervals=deltas)
    save(OUT/"audit.json",dict(suite="Separate development audit; selection was restricted to earlier map IDs.",
                                seed=990013,bootstrap_maps=10000,keys=keys,suites=report))
    print("Development audit",[(n,rou["means"]["selected"]) for n,rou in report.items()],flush=True)


def fingerprint(path):
    data=Path(path).read_bytes()
    if path.suffix in (".py",".cpp",".hpp",".md",".json"):
        data=data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def seal():
    path=OUT/"seal.json"
    files={p for p in OUT.rglob("*") if p.is_file() and p!=path and p.suffix not in (".md",".partial")}
    files.update(Path(x) for x in ("lunar/ship_adaptive.py","native/ship_adaptive.cpp","tests/test_ship_adaptive.py",
            "native/ship_dense_hand.cpp","native/team_planner.cpp","native/bridge.cpp","native/features.cpp",
            "native/features.hpp","native/sim.cpp","native/sim.hpp","native/slot_bridge.cpp","lunar/maps.py",
            "lunar/ship_mission.py","lunar/slot_mission.py","lunar/slot_residual.py","lunar/slot_hand.py","lunar/slot_study.py",
            "results/slot/residual/selected.json","results/slot/hand/selected.json",
            "results/ship/roles/selected.json","results/ship/dense_hand/selected.json","results/ship/planner/selected.json"))
    record={p.as_posix():fingerprint(p) for p in sorted(files)}
    if path.exists() and read(path)!=record:raise ValueError("Adaptive archive differs from its frozen seal")
    save(path,record)


def verify():
    seal()
    # Confirm paired training map and candidate budgets, and replay each
    # optimizer's rankings from raw measurements or its independent sham RNG.
    for seed in SEEDS:
        sham=np.random.default_rng([762341,seed])
        for j in range(len(STAGES)):
            with np.load(OUT/"fits"/str(seed)/f"learned_{j}.npz") as real, np.load(OUT/"fits"/str(seed)/f"sham_{j}.npz") as control:
                np.testing.assert_array_equal(real["ids"],control["ids"])
                assert real["outcomes"].shape==control["outcomes"].shape==(15,20,len(FIELDS))
                np.testing.assert_array_equal(real["rank"],np.argsort(-real["outcomes"][:,:,0].mean(1),kind="stable"))
                np.testing.assert_array_equal(control["rank"],sham.permutation(15))
    # Replay independent lanes from each density, including switch times, from the deployable loaders.
    archive=read(OUT/"audit.json")
    for name in TERRAINS:
        for arm in ("original","learned","hand","sham","fixed_dense"):
            model=load_motor(arm)
            with np.load(OUT/"audit"/f"{archive['keys'][arm]}_{name}.npz") as data:
                ii=[1,3];ids=data["ids"][ii]
                rows=missions(pool(name)[ids],model,load_radio("residual"),map_ids=ids,batch=2,draw=DRAW)
                np.testing.assert_array_equal(data["outcomes"][ii],[[r[k] for k in FIELDS] for r in rows])
                np.testing.assert_array_equal(data["switch"][ii],model.last[...,2])
    print("Sealed archive, 48 optimizer rankings, and 30 individual mission rows verified.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd",choices=["prepare","calibrate","train","select","audit","run","seal","verify"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.cmd=="prepare": prepare()
    elif args.cmd=="verify":verify()
    elif args.cmd=="seal":seal()
    else:
        library()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            if args.cmd=="calibrate":calibrate(ex)
            if args.cmd in ("train","run"):
                protocol()
                list(ex.map(train,SEEDS))
            if args.cmd in ("select","run"):select(ex)
            if args.cmd in ("audit","run"):audit(ex)
