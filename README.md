# Bank Shots: Do Neural Networks Learn Ricochet Physics or Memorize Patterns?

Stanford CS230 final project — Austin Lieu, Bill Giang.

In a 2D arena, bullets bounce off walls. Given the walls, the shooter and enemy positions, the firing
angle, and a bounce limit B, a model predicts whether the bullet hits the enemy within B bounces, and
after how many bounces. We train on axis-aligned grid mazes with B ∈ {0, 1, 2}, then test on two shifts
never seen in training: **more bounces** (B = 3, 4) and **new wall angles** (random walls at least 10°
from horizontal/vertical). Two models differ only in how they see the arena: a **CNN** on a 64×64 image
and a **transformer** on one token per wall. A non-learned "ignore bounces" reference is perfect at
B = 0, so anything a model scores above it at B ≥ 1 comes from learned bounce reasoning.

All data comes from our own exact ray tracer (`sim.py`); there is no external dataset.

## Setup

Python 3.12 (TensorFlow does not support 3.14). CPU is enough.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduce everything

```bash
python check_sim.py               # 4 hand-checkable physics asserts + figs/sample_paths.png
python make_data.py               # builds data/*.npz (9 splits, ~1 min; data/ is not in git)
python run_all.py                 # baseline (3 seeds) + every ablation at seed 0: 16 runs, ~4 h on a laptop CPU
python run_all.py E B D A --seeds 1 2   # seeds 1, 2 for ablations A, B, D, E: 14 runs, ~2.75 h
python reference_baselines.py     # ignore-bounces reference -> results/reference_line_of_sight.json
python aggregate.py               # results/summary.{json,csv}: mean, sample std, n per variant
python fig_task.py                # Fig 1  task and data
python fig_main.py                # Fig 2  accuracy vs. bounce limit, 3 seeds
python fig_ablations.py           # Fig 3  ablations (two figures: data / model changes)
python fig_hitrecall.py           # Fig 4  share of hits caught by actual bounce count
python fig_curves.py              # Fig 5  training curves, transformer variants
python fig_qualitative.py         # Fig 6  every-quarter-degree shots in one scene (needs models/)
python fig_diagram.py             # Fig 7  model schematic
python make_tables.py             # figs/table_main.tex, figs/table_ablations.tex
```

Each figure is written to `figs/` (report size) and `figs/poster/` (poster size), as PDF and 300-dpi PNG.
`python run_all.py --list` shows which runs are done; `python run_all.py base A` runs only those groups.
Runs are deterministic for a given seed on one machine, but numbers can differ slightly across machines
(the milestone runs in `results/milestone/` came from a different laptop).

## Train or load a single model

```bash
python train.py --help                                  # every option
python train.py --model transformer --seed 0 --epochs 15 --save-model
python train.py --model cnn --seed 0 --epochs 12 --save-model
```

Each run writes `results/<model>_seed<seed>.json` (metrics on every split, per-epoch history) and, with
`--save-model`, the best weights to `models/<model>_seed<seed>.weights.h5`. To use saved weights:

```python
from train import build_transformer, load, make_dataset, predict
model = build_transformer()
model.load_weights("models/transformer_seed0.weights.h5")
hit, bounces = predict(model, make_dataset(load("new_angles"), "transformer"))  # 0/1 hit, bounce class (5 = miss)
```

Use `build_cnn()` and `"cnn"` for the CNN. Ablation models need the same flags they were trained with
(e.g. `build_transformer(fourier=6)`).

## Experiments (`run_all.py` groups)

| Group | Change from the baseline (one change each) | Question |
|---|---|---|
| base | none; seeds 0, 1, 2 (CNN 12 epochs, transformer 15) | how large is run-to-run noise? |
| A | train on B ∈ {0..4} (`train_b4`) | is the B = 3, 4 drop extrapolation failure, or are long bounce chains hard anyway? |
| B | train on mixed grid and angled walls (`train_mixed`) | is the CNN's new-angle weakness its pixel input or its training data? |
| C | transformer: 40 epochs (C1); 40 epochs at lr 3e-4 (C1b); dim 128, 6 layers, 8 heads at lr 3e-4 (C2) | is the transformer underfit for lack of training time or capacity? |
| D | extra head predicting the path's bounce points (training signal only) | is a hit/miss label too weak a signal? |
| E | transformer: Fourier features of coordinates and angle | is input precision the bottleneck? |

## Files

| File | Purpose |
|---|---|
| `sim.py` | arena generators and the vectorized ray tracer that labels every shot |
| `check_sim.py` | hand-verifiable physics checks |
| `make_data.py` | builds all splits (each with its own seed, so no scene is shared between splits) |
| `train.py` | data pipelines, both models, training, evaluation; `python train.py --help` |
| `run_all.py` | resumable experiment runner; logs in `results/logs/` |
| `reference_baselines.py` | ignore-bounces reference |
| `aggregate.py`, `make_tables.py`, `fig_*.py`, `figstyle.py` | summary, tables, figures |
| `results/` | one JSON per run (metrics, per-epoch history, environment); `results/milestone/` holds the milestone runs |
| `make_report_assets.py`, `milestone_numbers.py`, `fig_paths.py` | milestone figure, table, and numbers |
| `report/` | final report source |
