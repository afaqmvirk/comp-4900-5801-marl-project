"""Train one addendum arm with lunar.proposal_train's frozen trainer, adding the blend weight w and the team size.

proposal_train.train() builds its Config without a blend weight (so w = 0.75) and its environment with three rovers.
This wrapper rebinds those two names inside proposal_train before calling its train(), so every other line of the
training path is the frozen one. The two values are also written to addendum_args.json in the run folder.
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

from . import proposal_train as pt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--variant", default="full", choices=["shared", "flat", "difference", "shaping", "full", "ippo"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=8388608)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--train-pool", default="data/train64.npz")
    p.add_argument("--val-pool", default="data/val64.npz")
    p.add_argument("--eval-every", type=int, default=524288)
    p.add_argument("--weight", type=float, default=0.75)
    p.add_argument("--team-size", type=int, default=3)
    a = p.parse_args()
    out = Path(a.output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "addendum_args.json").write_text(json.dumps({"weight": a.weight, "team_size": a.team_size}) + "\n")
    base_kwargs, base_config = pt.env_kwargs, pt.Config
    pt.env_kwargs = lambda comm="broadcast", team_size=a.team_size, blackout=False: base_kwargs(comm, team_size, blackout)
    pt.Config = functools.partial(base_config, weight=a.weight, team_size=a.team_size)
    pt.train(a.output, variant=a.variant, seed=a.seed, steps=a.steps, horizon=a.horizon, train_pool=a.train_pool,
             val_pool=a.val_pool, eval_every=a.eval_every)


if __name__ == "__main__":
    main()
