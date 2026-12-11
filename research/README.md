# Running the lunar mapping study

### Run the shipping mission

Open the [self-contained mission replay](results/ship/field/demo/mission.html?raw=1) in a browser. Play or scrub the first held-out mission to see the released team and its historical comparator explore the same terrain. Each counter changes when the lander receives a previously unreported cell or discovery.

To generate and play different maps, complete the setup below, then run the following from this directory.

```console
python -m lunar.adaptive_mission --serve
```

Open the local address printed by the command, pick a hazard level and select **New terrain**. Reusing the seed and hazard level reproduces the terrain. The following commands create a dense-terrain offline mission and verify the archive.

```console
python -m lunar.adaptive_mission --seed 42 --hazards 25 --html mission-42.html
python -m lunar.field_trial verify
python -m lunar.adaptive_mission --verify-demo
```

The [field results](FIELD_RESULT.md) include the current team comparison, control experiments and reproduction commands. The [first territorial release](SHIP_RESULT.md) establishes the contribution of training on ordinary terrains.

### Proposal study

The [proposal-completion study](PROPOSAL_STUDY_RESULT.md) and three frozen addenda run the project proposal's experiments and follow-ups. The first addendum tunes the difference-reward weight, tests the CNN actor and a five-rover team ([results](PROPOSAL_ADDENDUM_RESULT.md), [protocol](PROPOSAL_ADDENDUM_PROTOCOL.md)). The second tests longer training and missions ([results](PROPOSAL_ADDENDUM2_RESULT.md), [protocol](PROPOSAL_ADDENDUM2_PROTOCOL.md)). The third tests the critic's privileged inputs ([results](PROPOSAL_ADDENDUM3_RESULT.md), [protocol](PROPOSAL_ADDENDUM3_PROTOCOL.md)). [PROPOSAL_ADHERENCE.md](PROPOSAL_ADHERENCE.md) maps the proposal and instructor feedback to the experiments. These commands check the frozen code and inputs against their recorded hashes without changing files:

```console
python -m lunar.proposal_study verify
python -m lunar.addendum_study verify
python -m lunar.addendum2_study verify
python -m lunar.addendum3_study verify
```

### Earlier experiments

The [shared-radio mapping experiment](SHARED_RADIO.md) tests the learned one-bit protocol in the full three-rover mission and measures which learned radio and navigation decisions increase terrain and POI delivery by the deadline.

For the trained-vs-untrained comparisons, movement and radio interventions, and one-bit communication experiment, read [What the rovers learned](LEARNED_DECISIONS.md).

Read the [research report](report/lunar-mapping.pdf) for the findings, the [methods](METHODS.md) for the world and credit rules, and the [frozen protocol](PROTOCOL.md) for the comparisons. The [calibration record](CALIBRATION.md) explains the training budget and choice of endpoint. All commands below run from this `research/` directory with Python 3.12, a C++17 compiler (GCC or Clang), and the dependencies in `requirements.txt`. Training and inference use the CPU. The first environment creation builds and caches the simulator.

The eight follow-up experiments have a [results and reproduction guide](FOLLOWUP.md) and a [typeset follow-up report](report/followup/rover-followup.pdf).

### Setup on Windows PowerShell

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
. .venv/Scripts/Activate.ps1
python -m pytest -q
```

On Linux or macOS, use `.venv/bin/python` and `source .venv/bin/activate`. On macOS, install the PyPI torch distribution. The study host used Python 3.12.12, NumPy 2.2.6, PyTorch 2.8.0+cpu and GCC 13.2.0 on an Intel Core Ultra 7 265K. The encoder and simulator are in [native](native/). The Python interface is in [lunar/env.py](lunar/env.py).

### Run a released checkpoint

```console
python -m lunar.demo
python -m lunar.evaluate --pool data/test.npz --checkpoint results/runs/base/full/11/best.pt --output results/_scratch/full-11.csv --audit
python -m lunar.evaluate --pool data/size64.npz --checkpoint results/runs/large/shared/22/best.pt --horizon 512 --output results/_scratch/large-22.csv
```

The first command compares one learned rollout with the frontier and random controllers. The second evaluates all 100 nominal maps for the indicated seed, checks per-step coverage against the reported area and writes one row per map. The third runs a separately trained large-map checkpoint. For zero-shot transfer to 64×64, use a `base` checkpoint with that same pool and horizon. A fresh evaluation uses the study's stochastic per-map action streams by default.

### Reproduce the experiments

The training and evaluation commands expect relative paths under `data/` and `results/`. To rerun the whole study independently, use a fresh directory with the research source and frozen `data/`, and an empty `results/` directory. The release includes completed run markers, so invoking the batch launcher in the released tree skips finished work. A single independent training run can write to any fresh output directory.

```console
python -m lunar.learn --train-pool data/train.npz --val-pool data/val.npz --output results/_scratch/full-11 --variant full --seed 11 --steps 1048576 --batch 64 --rollout 32 --minibatch 1024 --eval-every 131072
python -m lunar.study tune
python -m lunar.study train --workers 4
python -m lunar.study baseline
python -m lunar.study eval --workers 4
python -m lunar.study traces
python -m lunar.analyze
python -m lunar.release --write
python -m lunar.figures
python -m lunar.report
```

To run a subset, use e.g. `python -m lunar.study train --scales base --methods full shared --seeds 11 22 --workers 2`. Training resumes from the last validation checkpoint using the saved optimizer, random generator and lane states. Set `CXX` if the compiler is not on the default path. The original terrain arrays are shipped with their [generation manifest](data/manifest.json). Running `python -m lunar.maps --out results/_scratch/regenerated` regenerates every split and checks content hashes and cross-split uniqueness. Generation wall times vary by machine.

### Read the evidence

| File or directory | Contents |
|---|---|
| [audit.json](results/audit.json) | Verified run, step, map and held-out episode counts |
| [summary.csv](results/summary.csv) | All endpoint means and 95% intervals by method, scale and deployment condition |
| [contrasts.csv](results/contrasts.csv) | Paired seed contrasts, communication interventions and reward-factorial effects |
| [seed_means.csv](results/seed_means.csv) | One row per checkpoint and evaluation condition |
| [sensitivity.csv](results/sensitivity.csv) | Additional paired seed-and-map resampling, individual seed wins and sign-flip checks for the main comparison |
| [checkpoints.csv](results/checkpoints.csv) | SHA-256 of each selected actor and resumable training checkpoint |
| [episodes](results/episodes/) | Raw metrics and terrain hash for each held-out rollout |
| [runs](results/runs/) | Per-seed training, validation, checkpoint and provenance files |
| [traces](results/traces/) | Actual action sequences for predesignated median and low-coverage missions |
| [figures](results/figures/) | Vector and raster research figures from the released measurements |

Each physical episode has one row. There are five independently trained policies per learned condition. The 100 paired terrains provide repeated observations of each policy. The 95% intervals for learned policies resample the five seed means. Handwritten and random controllers have map-based intervals. Relay-cell counts include only cells whose transmitting rover(s) lacked personal sight of the cell at first delivery.

Run `python -m lunar.release` to validate the released checkpoint inventory, map splits, source hashes and selection rule. The optional report build requires pdfLaTeX. The experiment's local run commits include an earlier presentation commit. The published research branch was replayed onto the repository's remote main so it contains only this study. Source hashes in each run identify the exact simulator and learning implementation. Repeating the full seed-11 base training run on the study host reproduced the selected actor and both numerical CSV logs byte for byte, and reproduced both final actor and critic tensors exactly.
