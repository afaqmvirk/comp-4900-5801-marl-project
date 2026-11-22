"""Run a deployed team under the established full-mission physics and radio quota."""
import json
from pathlib import Path
import numpy as np

from .slot_mission import evaluate
from .slot_study import radio as original_radio

ROOT=Path("results/ship")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".partial")
    temp.write_bytes((json.dumps(value,indent=2,allow_nan=False)+"\n").encode())
    temp.replace(path)


def load_radio(name):
    if name in ("hand","fork","residual","transfer"):
        return original_radio(name)
    if name=="h063":
        from .slot_hand import HandPolicy,bank
        return HandPolicy(bank()[63])
    if name.startswith("overlap-"):
        from .ship_radio import load_radio as load_overlap
        return load_overlap(name.removeprefix("overlap-"))
    if name in ("sweep-radio","sweep-radio-hand"):
        from .ship_radio_sweep import load_radio as load_sweep
        return load_sweep("hand" if name.endswith("-hand") else "selected")
    raise ValueError(f"Unknown radio {name}")


def load_motor(name):
    if name=="frontier":
        from .slot_hybrid import load_motor as motor
        return motor(101,"hand_nav")
    if name.startswith(("fixed_mix-","hybrid-")):
        from .slot_hybrid import load_motor as motor
        method,seed=name.split("-")
        return motor(int(seed),method)
    if name.startswith("survey-"):
        from .slot_survey import Survey, OUT
        s=name.removeprefix("survey-")
        vector=(read(OUT/"fit/hand.json")["vector"] if s=="hand"
                else read(OUT/"fit"/s/"selected.json")["learned"])
        return Survey(vector)
    if name in ("bank","bank-poi"):
        from .slot_banking_study import motor
        return motor("hand_bank" if name=="bank" else "hand_poi",0)
    if name.startswith("planner-"):
        if name=="planner-sham":
            from .ship_sham import load_motor as shuffled
            return shuffled()
        from .team_planner import load_motor as motor
        return motor(name.removeprefix("planner-"))
    if name.startswith("view-"):
        from .ship_learning import load_motor as motor
        return motor(name.removeprefix("view-"))
    if name.startswith("roles-"):
        from .ship_roles import load_motor as motor
        return motor(name.removeprefix("roles-"))
    if name.startswith("strip-"):
        from .ship_strip import load_motor as motor
        return motor(name.removeprefix("strip-"))
    raise ValueError(f"Unknown navigator {name}")


class ObserveRadio:
    """Expose private radio history at the same instant the original evaluator samples the motor."""
    def __init__(self,motor,radio):
        self.controller=motor
        self.radio=radio
        self.env=None
        self.tick=0

    def motor(self,env,local,mask,u):
        if env is not self.env:
            self.env=env
            self.tick=0
        self.radio.observe(env,local,self.tick)
        self.tick+=1
        return self.controller.motor(env,local,mask,u)


def missions(maps,motor,radio,**kwargs):
    if hasattr(radio,"observe"):
        motor=ObserveRadio(motor,radio)
    return evaluate(maps,radio,motor_policy=motor,**kwargs)


def run_team(maps,motor,radio,**kwargs):
    return missions(maps,load_motor(motor),load_radio(radio),**kwargs)
