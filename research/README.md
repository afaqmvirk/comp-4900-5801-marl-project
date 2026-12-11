# Research code

Everything here runs from this `research/` directory. It needs Python 3.12, a C++17 compiler (GCC or Clang; set `CXX` if it is not on the path) and the packages in `requirements.txt`. Training and evaluation run on the CPU, except the CNN arm, which used CUDA. The simulator is compiled and cached automatically the first time an environment is created.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
. .venv/Scripts/Activate.ps1
python -m pytest -q
```

On Linux or macOS, use `.venv/bin/python` and `source .venv/bin/activate`.

## Code map

| Part | Files |
|---|---|
| Simulator | `native/sim.cpp` (physics, sensing, radio and delivery), `native/features.cpp` (observations). `lunar/env.py` is the Python batch interface. `env_coord.py` and `env_maps.py` add the hand rule and CNN map planes. |
| Learning | `lunar/learn.py` (MAPPO/IPPO, reward variants), `proposal_train.py` (the proposal study's trainer), `mapnet.py` (CNN actor), `advised*.py`, `recurrent.py` |
| Baselines | `hand_coord.py` and `native/coord.cpp` (teammate-aware frontier rule), `decision_baselines.py`, `hand_search.py`, `hand_full.py`, `hybrid.py` |
| Proposal study | `proposal_study.py`, `addendum_study.py`, `addendum2_study.py`, `addendum3_study.py`, the `*_train.py` and `*_report.py` files, `film_traces*.py` (replays for the final video) |
| Original study | `study.py`, `analyze.py`, `release.py`, `figures.py`, `report.py`, `demo.py` |
| Shared tools | `maps.py` (terrain generation), `evaluate.py` (paired evaluation), `replay_check.py` (independent replay checker) |

Some modules are imported by the frozen studies or are part of their recorded code hashes. Do not edit them; see below.

## Proposal study and addenda

Each study was frozen before training. Its code and input hashes are recorded in `results/proposal/<study>/protocol.json`, and every subcommand checks them first. Check that nothing has changed:

```console
python -m lunar.proposal_study verify
python -m lunar.addendum_study verify
python -m lunar.addendum2_study verify
python -m lunar.addendum3_study verify
```

Each study's subcommands are `build`, `prepare`, `train-all`, `evaluate-all` and `analyze`. The main study and addendum 1 also have `evaluate-gpu`, and addendum 2 starts with `measure-horizon`. They run in that order, and the protocol files explain each step. The result write-ups are generated from the result files, not typed by hand:

```console
python -m lunar.proposal_report      # PROPOSAL_STUDY_RESULT.md
python -m lunar.addendum_report      # and addendum2_report, addendum3_report
```

`python -m lunar.film_traces all` and `python -m lunar.film_traces_long` re-run selected test missions exactly, check them against the test CSVs, and write the replays for the final video.

## Original study

The world and credit rules are in [METHODS.md](METHODS.md), the frozen comparisons in [PROTOCOL.md](PROTOCOL.md) and the training-budget choice in [CALIBRATION.md](CALIBRATION.md).

Run a released checkpoint:

```console
python -m lunar.demo
python -m lunar.evaluate --pool data/test.npz --checkpoint results/runs/base/full/11/best.pt --output results/_scratch/full-11.csv --audit
python -m lunar.evaluate --pool data/size64.npz --checkpoint results/runs/large/shared/22/best.pt --horizon 512 --output results/_scratch/large-22.csv
```

Verify the released checkpoints, terrain splits and replay traces:

```console
python -m lunar.release
python -m lunar.replay_check results/traces/*.json
```

Reproduce the study from scratch. Use a fresh directory containing the source, `data/` and an empty `results/`, because finished runs are skipped:

```console
python -m lunar.study tune
python -m lunar.study train --workers 4
python -m lunar.study baseline
python -m lunar.study eval --workers 4
python -m lunar.study traces
python -m lunar.analyze
python -m lunar.release --write
python -m lunar.figures
python -m lunar.report        # needs pdfLaTeX
```

One training run on its own:

```console
python -m lunar.learn --train-pool data/train.npz --val-pool data/val.npz --output results/_scratch/full-11 --variant full --seed 11 --steps 1048576 --batch 64 --rollout 32 --minibatch 1024 --eval-every 131072
```

`python -m lunar.maps --out results/_scratch/regenerated` regenerates every terrain split and checks the hashes in `data/manifest.json`.

## Where the results are

| Path | Contents |
|---|---|
| `results/proposal/` | Proposal study and addenda: protocols, maps, checkpoints, per-episode CSVs, analyses and independent audits |
| `results/runs/`, `results/episodes/` | Original study: per-seed training runs and checkpoints, per-episode test metrics |
| `results/summary.csv`, `contrasts.csv`, `seed_means.csv`, `sensitivity.csv` | Original study endpoint means, paired contrasts and robustness checks |
| `results/audit.json`, `checkpoints.csv`, `traces/`, `figures/`, `calibration/` | Original study audit counts, checkpoint hashes, replay traces, figures and the training-budget calibration |
| `results/advantage/hand/coordW512-final/` | Tuned hand rule used as the "best64/best32" baseline (frozen input to the proposal study) |
| `results/extension/credit/contrasts.csv` | Earlier 1M-step credit contrast, shown in the final video |
| `report/lunar-mapping.pdf` | Original study report |
