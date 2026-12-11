"""Replicate the original large-grid contrast on ten new pairs of training seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import os
import subprocess
import sys

from .evaluate import evaluate, write_csv
from .extension_maps import DATA, DRAW_SEED


ROOT = Path("results/extension/replication")
SEEDS = tuple(101*i for i in range(1,11))
STEPS = 1048576


def one(method,seed):
    folder = ROOT/"runs"/method/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    args = [sys.executable,"-m","lunar.learn","--variant",method,"--seed",str(seed),
            "--steps",str(STEPS),"--batch","64","--rollout","32","--minibatch","1024",
            "--eval-every","131072","--horizon","512","--train-pool","data/train64.npz",
            "--val-pool","data/val64.npz","--output",str(folder)]
    if (folder/"last.pt").exists():
        args.append("--resume")
    with (folder/"console.txt").open("a",encoding="utf-8") as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ, "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                            "OPENBLAS_NUM_THREADS":"1"})
    with (folder/"training.csv").open(newline="") as f:
        if int(list(csv.DictReader(f))[-1]["steps"])!=STEPS:
            raise ValueError(f"short training run {folder}")
    path = ROOT/"confirm"/method/f"{seed}.csv"
    if not path.exists():
        rows = evaluate(DATA/"confirm64.npz",folder/"best.pt",horizon=512,seed=DRAW_SEED)
        write_csv(path,rows)
    print(method,seed,"finished",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one,method,seed) for seed in SEEDS for method in ("full","shared")]
        for future in as_completed(futures):
            future.result()


if __name__=="__main__":
    main()
