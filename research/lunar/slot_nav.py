"""Adapt the published motor actor by PPO on actual shared-slot lander receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from .decision_experiment import actor, checkpoint, file_sha
from .evaluate import write_csv
from .learn import Config, Policy, Rollouts, network, optimize, save_atomic
from .maps import load_pool
from .slot_mission import ROOT, Transfer, evaluate

SEEDS = (101,202,303,404,505,606)
BUDGET = 1048576
INTERVAL = 131072


class TrainingWorld:
    """Expose the same rotating protocol to the established PPO collector."""
    def __init__(self, batch):
        from .slot_env import SlotEnv
        self.env = SlotEnv(batch, horizon=512, period=8)
        self.n = batch
        self.rows = np.arange(batch)
        self.radio = Transfer()
        self.t = np.zeros(batch, int)
        self.history = np.zeros((16,batch,3), np.int16)
        self.sum_direct = np.zeros((batch,3), np.int16)
        self.last = np.zeros((batch,3), int)
        self.delivered = np.zeros((batch,2), int)
        self.target = np.ones((batch,2), int)
        self.cached = None

    def start(self, indices):
        a = self.env.audit()
        self.target[indices] = np.stack((a["target"],a["poi_count"]),axis=1)[indices]
        self.delivered[indices] = 0
        self.t[indices] = 0
        self.history[:,indices] = 0
        self.sum_direct[indices] = 0
        self.last[indices] = 0
        self.cached = None

    def reset(self, grids):
        self.env.reset(grids)
        self.start(self.rows)

    def reset_at(self, indices, grids):
        self.env.reset_at(indices,grids)
        self.start(indices)

    def observe(self):
        if self.cached is None:
            local, mask = self.env.local()
            mask[...,3] = False
            privileged = np.broadcast_to(local.mean(axis=1,keepdims=True), local.shape)
            self.cached = local, privileged, mask
        return self.cached

    def step(self, actions):
        local = self.observe()[0]
        direct = (local[...,81]>.5).astype(np.int16)
        idx = self.t%16
        self.sum_direct += direct - self.history[idx,self.rows]
        self.history[idx,self.rows] = direct
        grant = np.zeros(self.n, np.int32)
        due = (self.t+1)%8==0
        if np.any(due):
            slot = self.env.slot()
            a = np.maximum(slot["requester"],0)
            b = np.maximum(slot["holder"],0)
            private = np.stack((slot["pending"],slot["pending_poi"],slot["direct"],slot["peer"],
                                self.sum_direct/np.minimum(16,self.t+1)[:,None],self.t[:,None]-self.last,
                                np.broadcast_to(self.t[:,None]/512,(self.n,3)),local[...,84]),axis=-1)
            c = (self.t>=256).astype(int)
            bit = self.radio.encode(c,private[self.rows,a])
            grant = self.radio.grant(c,private[self.rows,b],bit).astype(np.int32)
            elig_a = slot["eligible"][self.rows,a].astype(bool)
            elig_b = slot["eligible"][self.rows,b].astype(bool)
            sa = due & elig_a & (~elig_b | (grant==1))
            sb = due & elig_b & (~elig_a | (grant==0))
            self.last[self.rows[sa],a[sa]] = self.t[sa]+1
            self.last[self.rows[sb],b[sb]] = self.t[sb]+1
        _, done = self.env.step(actions,grant)
        parts = np.zeros((self.n,3,4), np.float32)
        if due.any():
            audit = self.env.audit()
            new = np.stack((audit["delivered"], audit["delivered_poi"]),axis=1)
            reward = 128.*((new-self.delivered)/self.target).sum(axis=1)
            parts[:,:,0] = reward[:,None]
            self.delivered = new
        self.t += 1
        self.cached = None
        return parts, done


def load_motor(seed):
    folder = ROOT/"navigation"/str(seed)
    state = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    policy = actor("primitive",seed)
    policy.actor.load_state_dict(state["actor"])
    return policy


def train(seed):
    torch.set_num_threads(1)
    torch.manual_seed(101003+seed)
    dest = ROOT/"navigation"/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"complete.json").is_file():
        return
    cfg = Config("data/train64.npz","data/val64.npz",str(dest),variant="shared",
                 seed=101003+seed, horizon=512, steps=BUDGET, batch=64, rollout=32, minibatch=1024,
                 reward_scale=1., lr=.00035)
    train_maps,val_maps = load_pool(cfg.train_pool),load_pool(cfg.val_pool)
    policy = actor("primitive",seed)
    critic = network(192,64,1,1.)
    optimizer = torch.optim.Adam([*policy.actor.parameters(),*critic.parameters()],lr=cfg.lr,eps=1.e-5)
    sim = TrainingWorld(cfg.batch)
    ran = 0
    best = -np.inf
    validation = []
    try:
        collector = Rollouts(sim,train_maps,cfg)
        while True:
            rows = evaluate(val_maps,sim.radio,navigator_seed=seed,draw=331711,motor_policy=policy)
            stats = {k:float(np.mean([r[k] for r in rows])) for k in ("objective","coverage","poi_coverage")}
            validation.append({"steps":ran,**stats})
            write_csv(dest/"validation.csv",validation)
            if stats["objective"]>best:
                best = stats["objective"]
                save_atomic(dict(actor=policy.actor.state_dict(), steps=ran, seed=seed),dest/"best.pt")
            if ran==BUDGET:
                break
            for _ in range(INTERVAL//(cfg.batch*cfg.rollout)):
                data,_ = collector.collect(policy.actor,critic,cfg.rollout)
                optimize(policy.actor,critic,optimizer,data,cfg)
                ran += cfg.batch*cfg.rollout
        save_atomic(dict(actor=policy.actor.state_dict(),steps=ran,seed=seed),dest/"last.pt")
        meta = dict(seed=seed, steps=ran, parent=file_sha(checkpoint("primitive",seed)),
                    best=file_sha(dest/"best.pt"), last=file_sha(dest/"last.pt"),
                    best_objective=best,lr=cfg.lr,train_pool=file_sha(cfg.train_pool),
                    val_pool=file_sha(cfg.val_pool),radio=file_sha(sim.radio.path))
        (dest/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")
        print("Finished shared-slot navigation",seed,validation[0]["objective"],best,flush=True)
    finally:
        sim.env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS,choices=SEEDS)
    args=p.parse_args()
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[var]="1"
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(train,args.seeds))


if __name__=="__main__":
    main()
