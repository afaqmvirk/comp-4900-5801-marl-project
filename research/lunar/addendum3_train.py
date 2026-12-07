"""Train one third-addendum arm with lunar.proposal_train's frozen trainer, without the critic's privileged inputs.

proposal_train.train() and advised2.Collector build the critic's input with learn.critic_input(local, privileged,
variant). It drops the 46 privileged inputs only for the "ippo" variant, and that variant is tied to the full reward.
With --critic local this wrapper rebinds critic_input inside proposal_train and advised2 so it returns the rover's
local input alone for every variant: --variant shared then trains the shared team reward without the privileged
inputs, and every other line of the training path is the frozen one. --critic central leaves both untouched. The
choice is written to addendum3_args.json in the run folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import advised2 as a2
from . import proposal_train as pt


def local_only(local, privileged, variant):
    """The critic sees what the actor sees: the main study's IPPO input, for any reward."""
    return local


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--variant", default="shared", choices=["shared", "flat", "difference", "shaping", "full", "ippo"])
    p.add_argument("--critic", default="local", choices=["local", "central"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=8388608)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--train-pool", default="data/train64.npz")
    p.add_argument("--val-pool", default="data/val64.npz")
    p.add_argument("--eval-every", type=int, default=524288)
    a = p.parse_args()
    out = Path(a.output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "addendum3_args.json").write_text(json.dumps({"variant": a.variant, "critic": a.critic}) + "\n")
    if a.critic == "local":
        pt.critic_input = a2.critic_input = local_only
    pt.train(a.output, variant=a.variant, seed=a.seed, steps=a.steps, horizon=a.horizon, train_pool=a.train_pool,
             val_pool=a.val_pool, eval_every=a.eval_every)


if __name__ == "__main__":
    main()
