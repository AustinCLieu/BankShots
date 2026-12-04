# Bank Shots — project log (Bill's laptop)

Running record of what was done, why, and every fact the final report and poster will need.
Source material for writing the factual parts of the report.
Facts are stated as facts; anything unconfirmed is marked **(hypothesis)** or **(to check)**.

---

## 1. Machine setup — Bill's laptop (Dec 3, 2026)

| Item | Value |
|---|---|
| OS | Arch Linux, kernel 7.3.4 |
| CPU / RAM / GPU | 16 cores, 30 GB RAM, **no GPU** (CPU-only training, like Austin's laptop) |
| Python | 3.12.16 in `.venv` (system Python is 3.14, which TensorFlow does not ship wheels for, so a 3.12 venv was created with `uv`) |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| NumPy / Matplotlib | 2.5.5 / 3.11.2 |
| LaTeX | not installed; the report compiles on Overleaf |

**Why these versions:** none of the milestone results record Austin's library versions, so we
installed the current TensorFlow 2.x with Keras 3, which matches Austin's setup (TensorFlow
with Keras 3, CPU only). Every result JSON from now on records hostname, OS, and library versions, so
any cross-machine difference can be traced.

**Checks run**
- `python check_sim.py` → "all simulator checks passed" (direct hit, one bounce, 45° reflection, blocked shot).
- `python make_data.py` (18 s) → shot counts match Austin's exactly, so both laptops train on identical data:

| Split | Scenes | Shots | B values |
|---|---|---|---|
| train | 10,000 | 75,192 | 0,1,2 |
| val | 1,000 | 7,472 | 0,1,2 |
| test | 1,500 | 11,310 | 0,1,2 |
| more_bounces | 1,500 | 11,654 | 3,4 |
| new_angles | 1,500 | 11,198 | 0,1,2 |

All splits are 50% hits by construction (balancing).

- Side effect: `check_sim.py` re-renders `figs/sample_paths.png`; the new Matplotlib version draws it
  slightly differently. The committed copy was restored so it does not conflict with Austin's.

**Epoch timing on this laptop:** see section 5.

---

## 2. Division of work between the two laptops

**Update (Dec 3): plan changed — everything runs on Bill's laptop.** Austin has no code changes to
make, so all code changes and all runs (`base`, A, B, C, D, E) are done here. Consequence: all three
baseline seeds, **including seed 0**, are retrained on this laptop so the mean ± std comes from one
machine. The milestone's seed-0 JSONs (Austin's laptop) are kept as a cross-machine comparison, which
replaces the `base_bill` group. The original plan is kept below for the record.

- **Austin's laptop:** all code changes (`sim.py`, `make_data.py`, `train.py`, `run_all.py`), then runs
  groups `base` (seeds 1, 2 of both models), `A` (train on B≤4), `B` (mixed wall types).
- **Bill's laptop:** after Austin's push, runs `D` (bounce-point supervision), `E` (Fourier features),
  `C` (longer / bigger transformer), plus `base_bill` (seed-0 baselines on this machine).
- **Why all three baseline seeds come from one machine:** the milestone already saw the same CNN setup
  score 0.786 on one machine and 0.854 on another, so mixing machines inside the 3-seed mean would put
  machine differences into the error bars.
- **Why `base_bill`:** ablations D, E, C run here, so they are compared to a seed-0 baseline trained on
  this same machine. The difference between `base_bill` and Austin's seed 0 is itself a finding
  (cross-machine reproducibility) and goes in the results notes.

---

## 3. Related work — notes for the report

Factual summaries only. The "how ours differs" judgments are for the team to write (marked TODO).
All entries are in `report/references.bib`, each verified against its publisher page.

**Learned physics simulators**
- Battaglia et al. 2016, *Interaction Networks* (NeurIPS 29) — `battaglia2016interaction`. Graph-structured
  input of objects and pairwise relations; learns dynamics for n-body, rigid-body collisions, non-rigid
  systems; generalizes to different object counts.
- Sanchez-Gonzalez et al. 2020, *Learning to Simulate Complex Physics with Graph Networks* (ICML, PMLR 119)
  — `sanchezgonzalez2020learning`. Particles as graph nodes with learned message passing (GNS); trained on single-step
  prediction, rolls out for thousands of steps and to ≥10× more particles than seen in training.
- Relevance: both learn physics **one step at a time** and are applied repeatedly; our models predict the
  whole multi-bounce outcome **in one shot**. That is the same contrast as our stretch-goal rollout model.
- TODO(team): how ours differs / what we take from them.

**Physical prediction from pixels**
- Fragkiadaki et al. 2016, *Learning Visual Predictive Models of Physics for Playing Billiards* (ICLR)
  — `fragkiadaki2016billiards`. Object-centric visual prediction of billiard-ball motion from pixels, with
  glimpses centered on objects to make the learned physics translation-invariant; used to plan shots.
- Lerer, Gross, Fergus 2016, *Learning Physical Intuition of Block Towers by Example* (ICML, PMLR 48)
  — `lerer2016blocktowers`. CNNs trained on game-engine renders predict whether block towers fall; tested on
  towers with an extra block and on real photos.
- Bakhtin et al. 2019, *PHYRE: A New Benchmark for Physical Reasoning* (NeurIPS 32) — `bakhtin2019phyre`.
  2D classical-mechanics puzzles with a within-template vs. cross-template generalization split; the best agent (DQN-O)
  drops from 56.2 to 39.6 AUCCESS from PHYRE-B to PHYRE-2B in the cross-template setting.
- Relevance: same kind of question (does a network learn physics, judged by held-out generalization);
  our held-out shifts are more bounces and unseen wall angles.
- TODO(team): how ours differs.

**Architectures for sets and geometry**
- Zaheer et al. 2017, *Deep Sets* (NeurIPS 30) — `zaheer2017deepsets`. Permutation-invariant functions on sets.
- Qi et al. 2017, *PointNet* (CVPR) — `qi2017pointnet`. Permutation-invariant network on raw point sets.
- Vaswani et al. 2017, *Attention Is All You Need* (NeurIPS 30) — `vaswani2017attention`.
- Relevance: our transformer treats walls as an **unordered set** (no positional encoding, padding mask),
  which is the design principle of Deep Sets and PointNet.

**Input encodings (motivates Ablation E)**
- Tancik et al. 2020, *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*
  (NeurIPS 33) — `tancik2020fourier`. Networks fed raw low-dimensional coordinates fit fine detail poorly;
  mapping inputs through sinusoids of increasing frequency fixes this. Ablation E applies the same idea to wall
  and tank coordinates and to the firing angle.

**Shortcut learning and OOD generalization**
- Geirhos et al. 2020, *Shortcut Learning in Deep Neural Networks* (Nature Machine Intelligence 2:665–673)
  — `geirhos2020shortcut`. Networks often learn decision rules that work on the benchmark but fail under
  distribution shift. This is the "memorize patterns" side of our title question.

**Tank-game agents**
- Kennedy 2025, *Adversarial Deep Reinforcement Learning for Tank Duel Simulation Using Lidar-Based
  Observations*, Cal Poly MS thesis — `kennedy2025tank`. 2D tank-duel simulator (TankGame); PPO with a circular
  CNN on 360° lidar, then LSTM heads, then self-play fine-tuning. Relevance: the original project idea was a
  tank-duel RL agent like this; we narrowed it to the physics-generalization question (see section 4).

**Still to do:** merge the milestone's 11 verified references into `references.bib`, once that file is in the folder.

---

## 4. Decisions so far and why (for Methods, Discussion, poster Q&A)

### Project in plain terms
- **Title:** *Bank Shots: Do Neural Networks Learn Ricochet Physics or Memorize Patterns?*
- **Input:** arena walls, shooter position, enemy position, firing angle θ, bounce limit B.
  **Output:** does the bullet hit the enemy before using up its B bounces (binary), and after how many
  bounces (6 classes: 0–4 bounces, or miss).
- **Test of "physics vs. memorization":** train on one distribution, test on two unseen shifts:
  more bounces (train B ∈ {0,1,2}, test B ∈ {3,4}) and new wall angles (train on axis-aligned grid mazes,
  test on walls at random angles ≥10° from horizontal/vertical). A model that learned reflection should
  survive both; one that memorized should not.
- **Two models differing in how they see the arena:** CNN on pixels (756,231 params) and transformer on
  wall coordinates (143,943 params).
- **Non-learned reference, "ignore bounces":** predict hit only if the enemy is in the direct line of fire.
  Perfect at B=0, so anything a model scores above it at B≥1 is learned bounce reasoning.

### Project history and scope changes
1. Began as a tank-duel reinforcement-learning agent; narrowed to a physics-generalization study because it
   is answerable on a laptop and has a clean scientific question.
2. Proposal → milestone: training set cut from 1M shots to ~75k so it trains on a laptop CPU; B added as an
   explicit input so one model can be asked about more bounces than it trained on; bounce-point prediction
   deferred to a later step-by-step model.
3. Milestone (Nov 9): simulator, data generator, both models, reference, one seed each, one figure, one table.
4. Promised at the milestone but **descoped to future work**: full game with moving tanks, scripted bot,
   behavior cloning, DAgger, PPO. The report must say this plainly.
5. Stretch goal, not built: a one-bounce-at-a-time rollout model (future work, the direct next step).

### Design decisions and the reason for each (source for Methods and poster Q&A)
**Data**
- Own simulator, no external data: exact labels from ray tracing, unlimited data, full control over what is held out.
- Grid mazes for training: 4×4 grid, each internal edge is a wall with probability 0.35; all walls axis-aligned.
- Random-angle arenas for testing: 4–10 walls of length 0.25 at random positions, angles ≥10° from
  horizontal/vertical, so every internal wall orientation is unseen in training.
- Geometry: unit square; tanks ≥0.06 from any wall; enemy is a circle of radius 0.04; shooter and enemy ≥0.2 apart.
- 256 jittered firing angles per scene, keep up to 4 hits and the same number of misses. ~96% of random shots
  miss, so without balancing a model could score 96% by always saying "miss".
- Each split uses its own random seed, so no scene appears in two splits (no leakage).
- B is an input, scaled as B/4: this is what lets us ask a model trained on B≤2 about B=3,4.
- Angles given as (cos θ, sin θ) so 0 and 2π are the same input.

**CNN**
- 4 channels: walls, shooter dot, enemy disk, and a ray channel drawing the first 0.25 units of the firing
  direction (angle visible in the image as well as given as cos θ, sin θ).
- Four blocks of 3×3 conv, batch norm, ReLU, max pool with 32/64/64/128 filters.
- Flatten, not global average pooling, because the answer depends on where things are.
- Dense 256, then concatenate with (cos θ, sin θ, B/4), then dense 256 and 128 (checked against `train.py`).

**Transformer**
- Tokens: each wall's 4 endpoint coordinates embedded to 64 dims; one query token from shooter, enemy, cos θ, sin θ, B/4.
- Four encoder layers, 4 heads, feed-forward width 128, post-layer-norm.
- No positional encoding, on purpose: walls are an unordered set.
- Padding mask for up to 32 walls. The query token's output feeds the heads.

**Training**
- Two heads: hit logit and 6-way bounce class. Loss = BCE(hit) + 0.5·CE(bounce class). The bounce-class head
  is an auxiliary task pushing the model to represent the path, not just the outcome.
- Adam, lr 1e-3, batch 256. Keep the epoch with the best validation balanced accuracy.
- CNN 12 epochs, transformer 15 epochs (as at the milestone).
- Test and held-out splits were never used for model or hyperparameter choices.

**Evaluation**
- Balanced accuracy = mean of hit recall and miss recall; chance 0.5. Reported overall and per B.
- Also: hit recall grouped by the number of bounces the hit actually took; bounce-class accuracy on hits.
- Mean ± sample standard deviation (ddof=1) over seeds; single-seed results are labelled as such.

### Milestone results (one seed, Austin's laptop; kept in `results/milestone/`)
Balanced accuracy, chance 0.5:

| Model | Test (grid, B≤2) | More bounces (B=3,4) | New wall angles |
|---|---|---|---|
| Ignore bounces | 0.724 | 0.560 | 0.698 |
| CNN (pixels) | 0.854 | 0.684 | 0.756 |
| Transformer (walls) | 0.849 | 0.675 | 0.809 |

By B — Test 0/1/2: reference 1.000/0.670/0.584, CNN 0.972/0.869/0.756, transformer 0.982/0.861/0.743.
More bounces 3/4: reference 0.568/0.550, CNN 0.708/0.659, transformer 0.700/0.648.
New angles 0/1/2: reference 1.000/0.645/0.574, CNN 0.832/0.786/0.689, transformer 0.979/0.837/0.691.
Train balanced accuracy: CNN 0.885, transformer 0.851. Share of 2-bounce hits caught on train: CNN 0.653,
transformer 0.599.

What the milestone concluded: both models beat the reference at B=1,2 (some bounce reasoning learned); neither
holds up at B=3,4 (~0.68); the transformer looked underfit (train ≈ test; ~60% of 2-bounce hits caught even on
train); the CNN lost 9.7 points on new wall angles vs. 4.0 for the transformer, with the largest gap on direct
shots (B=0: 0.832 vs 0.979); one seed only, and an earlier CNN run on another machine scored 0.786 on test.

Open questions for the final experiments: which gaps are real vs. seed noise? Is the B=3,4 drop an
extrapolation failure or are deep bounce chains hard even when trained on? Does the CNN fail on angled walls
because of pixels or because it only saw axis-aligned walls? Is the transformer capacity-limited? Is hit/miss
too weak a training signal, or raw coordinates too coarse an input?

### Decisions made during the final push (Dec 3)

- **Scope:** the game with moving tanks, scripted bot, behavior cloning, DAgger, and PPO promised at the
  milestone are **descoped to future work** (one day left). The report must say this plainly.
- **Rollout model:** stretch goal only, not started.
- **Final experiments** (each one change from baseline; why each exists):
  - 3 seeds — the CNN/transformer test gap (0.854 vs 0.849) is smaller than the observed cross-machine noise.
  - A (train on B≤4) — is the B=3,4 drop extrapolation failure, or are long chains hard even in-distribution?
  - B (mixed wall types) — is the CNN's new-angle weakness its pixel input or its axis-aligned training data?
  - C (longer / bigger transformer) — is the transformer underfit (train 0.851 ≈ test 0.849)?
  - D (bounce-point supervision) — is hit/miss too weak a training signal?
  - E (Fourier features) — is the input precision of raw coordinates the bottleneck?
  - D and E test two different explanations of the same symptom (only ~60% of 2-bounce hits caught even
    on training data), so the pair tells the two apart.
- **Not chosen** (and why): wall normals as input (gives away part of the reflection formula); shooter-centered
  rotated coordinates (would put every wall angle in training, breaking the new-angles test); a shared per-bounce
  layer (too risky in one evening); CNN coordinate channels or higher resolution (Ablation B already probes the CNN).

---

## 4b. Code changes for the final experiments (Dec 3) — facts for the Methods section

**Data (`make_data.py`)**
- New splits, each with its own seed so no scene is shared:

| Split | Scenes | Shots | Seed | Arena | B |
|---|---|---|---|---|---|
| train_b4 | 10,000 | 76,440 | 11 | grid | 0–4 |
| val_b4 | 1,000 | 7,664 | 12 | grid | 0–4 |
| train_mixed | 10,000 | 74,822 | 21 | each scene grid or random-angle, p = 0.5 | 0–2 |
| val_mixed | 1,000 | 7,580 | 22 | same | 0–2 |

- Scene count (not shot count) is held equal to the baseline `train`. So `train_b4` has ~3/5 as many
  B≤2 examples as `train`; check whether this costs `test` accuracy (Ablation A caveat).
- Every shot now also stores its traced path: up to 5 vertices after the origin (each wall contact,
  then the end point: enemy contact for a hit, last wall for a miss), with a validity mask.
- **Verified:** after regeneration the five original splits are byte-identical in every field to
  before; vertex counts equal hit-bounce+1 for hits and B+1 for misses; every hit path ends on the
  enemy circle (radius 0.04); no stored vertex is NaN/inf or outside the unit square.
- Note (pre-existing, harmless): `trace` emits NumPy NaN warnings for a rare ray that slips through a
  wall junction; it affects only unsampled rays, never a stored example.

**Training (`train.py`)**: new flags, all off by default; with no flags the models and output names are
exactly the milestone ones (CNN 756,231 params, transformer 143,943 — checked).
- `--aux-points` (Ablation D): third head `Dense(10, sigmoid)` → (5, 2) vertices from the same feature
  vector as the other heads. Loss term = mean over valid vertices of the squared Euclidean distance,
  weight λ = 5. Total loss = BCE(hit) + 0.5·CE(bounce class) + 5·path term. Supervised on hits and misses.
  Adds 1,290 params (CNN 757,521; transformer 145,233). Reports mean vertex error (arena units) per split.
- `--fourier 6` (Ablation E, transformer): each coordinate x → [x, sin(2^k πx), cos(2^k πx)], k = 0..5;
  firing angle θ → sin(mθ), cos(mθ) for m = 1, 2, 4, 8, 16 (θ recovered from the cos/sin inputs, so the
  data pipeline is unchanged); B/4 unchanged. Params 150,599 (+6,656, all in the two input embeddings).
- `--dim 128 --layers 6 --heads 8` (Ablation C2): 813,959 params.
- Every result JSON now records: train/val split, epochs, best epoch, per-epoch seconds, total train
  seconds, architecture, aux settings, and hostname / OS / Python / TF / Keras / NumPy versions.
- `--save-model` writes best weights to `models/` (gitignored), used for the qualitative figure.

**Milestone results moved** to `results/milestone/` because seed 0 is retrained on this laptop and the new
file would otherwise overwrite them. They stay as the cross-machine comparison.

**Runner (`run_all.py`)**: groups base, A, B, D, E, C (and DE on request), resumable, UTF-8 logs in
`results/logs/`, `--seeds` for extra ablation seeds.

**Smoke tests (1 epoch, deleted afterwards), val balanced accuracy after epoch 1:**
- baseline transformer 0.783 (epoch-1 loss 0.9792, identical to the earlier timing run → training is
  deterministic on this machine)
- + path head 0.812; per-term losses hit 0.520, bounce 0.849, path 0.076 (×5 = 0.38): the path term is on
  the same scale as the others, neither swamping nor vanishing, so λ = 5 is kept
- + Fourier 0.675 (slower first epoch)
- C2 big transformer at lr 1e-3: **stuck at exactly 0.500 (predicts a single class) for 3 epochs**; train
  loss 1.317 → 1.251 → 1.305 (the bounce-class head learns a little; the hit head stays at ln 2 ≈ 0.693).
  ~65–70 s/epoch uncontended. Likely cause **(hypothesis)**: a deeper post-layer-norm transformer at lr 1e-3
  with no warmup is known to train unstably early on.
- Same C2 model at **lr 3e-4**: val 0.769 after epoch 1, 0.823 after epoch 2 → it trains.
- **Decision (Dec 3):** added `--lr` (default 1e-3, so every other run is unchanged). C2 is trained at
  lr 3e-4 (tag `big_lr3e4`). Because that changes two things at once (size and lr), a control was added:
  **C1b** = baseline-size transformer, 40 epochs, lr 3e-4 (tag `long_lr3e4`).
  Reading: C1 vs baseline = training length; C1b vs C1 = learning rate; C2 vs C1b = model size.
  The failed lr-1e-3 attempt is reported as a finding (the bigger model is not trainable with the
  baseline optimizer settings), not hidden.
- CNN with path head on train_mixed 0.523 (the baseline CNN is also ~0.51 after epoch 1 in the milestone log)

---

## 5. Experiment log (Bill's laptop)

| Time | Run | Result file | Notes |
|---|---|---|---|
| Dec 3 | 2-epoch timing of both baselines (not saved) | – | see timing below |
| Dec 3 | base: cnn seeds 0, 1, 2 (12 ep) | `results/cnn_seed{0,1,2}.json` | 25.7 / 22.3 / 22.4 min; best epochs 10 / 12 / 8 |
| Dec 3 | base: transformer seeds 0, 1, 2 (15 ep) | `results/transformer_seed{0,1,2}.json` | 3.7 / 3.8 / 3.7 min |

**Baseline final (3 seeds each, Bill's laptop; mean ± sample std, ddof=1). Facts only:**

| | Train | Test | More bounces | New angles |
|---|---|---|---|---|
| Ignore bounces | – | 0.724 | 0.560 | 0.698 |
| CNN | 0.887 ± 0.008 | 0.852 ± 0.005 | 0.663 ± 0.004 | 0.739 ± 0.068 |
| Transformer | 0.850 ± 0.004 | 0.847 ± 0.003 | 0.682 ± 0.008 | 0.808 ± 0.003 |

By B — Test B=0/1/2: CNN 0.967/0.869/0.754, transformer 0.978/0.858/0.743. More bounces B=3/4: CNN
0.695/0.629, transformer 0.703/0.659. New angles B=0/1/2: CNN 0.833 ± 0.128 / 0.762 ± 0.071 / 0.669 ± 0.032,
transformer 0.981 ± 0.002 / 0.830 ± 0.008 / 0.693 ± 0.002.

- Test gap CNN − transformer = 0.005, about the size of one seed's std: not distinguishable.
- Train − test: CNN 0.035, transformer 0.003 (milestone: 0.031 and 0.002).
- 2-bounce hits caught on the training split: CNN 0.675 ± 0.050, transformer 0.610 ± 0.055.
- New angles: transformer 0.808 ± 0.003 vs CNN 0.739 ± 0.068. The transformer is consistent across seeds; the CNN
  ranges 0.661–0.784, with the largest spread on direct shots (B=0).
- More bounces: CNN's **hit recall** varies hugely by seed (3-bounce hits caught: 0.41 / 0.73 / 0.78; 4-bounce:
  0.37 / 0.74 / 0.82), yet its **balanced accuracy** there is stable (0.663 ± 0.004). So seeds differ in how often they
  say "hit" at B=3,4 (trading hit recall for miss recall), not in overall discrimination **(interpretation to check:
  compare miss recall per seed)**. The transformer's hit recall at B=3,4 is stable (0.567 ± 0.011, 0.531 ± 0.017).
- Bounce-class accuracy on test hits: CNN 0.772 ± 0.021, transformer 0.777 ± 0.041.

**Interim observation (CNN, 3 seeds, Bill's laptop), facts only:**
- Test 0.847 / 0.856 / 0.853 and more_bounces 0.664 / 0.666 / 0.659: seeds agree within ~0.01.
- New angles 0.773 / **0.661** / 0.784: seed 1 is ~0.11–0.12 lower. The spread is largest on direct shots
  (new_angles B=0: mean 0.833 ± 0.128) — i.e. the CNN's out-of-distribution score depends strongly on the seed,
  while its in-distribution score does not.
- Seed-0 CNN here vs. Austin's milestone seed 0: test 0.847 vs 0.854, more_bounces 0.664 vs 0.684,
  new_angles 0.773 vs 0.756 (same code, data, seed; different machine/library versions).
- Seed-0 transformer here vs. milestone: test 0.844 vs 0.849, more_bounces 0.677 vs 0.675, new_angles 0.809 vs 0.809.

**Timing (Dec 3, 2 epochs each, seed 0, baseline settings, nothing saved):**

| Model | Params | Epoch 1 / 2 (Bill) | Epoch (Austin, milestone log) | Loss ep 1 / 2 (Bill) | Loss ep 1 / 2 (Austin) |
|---|---|---|---|---|---|
| Transformer | 143,943 | 19.1 s / 14.2 s | ~35 s | 0.9792 / 0.6997 | 0.9832 / 0.6973 |
| CNN | 756,231 | 112.5 s / 110.4 s | ~75 s (75–160 s over the run) | 1.2400 / 0.9755 | 1.2397 / 0.9793 |

- Parameter counts match the milestone exactly, so the models built here are identical.
- First-epoch losses agree with Austin's to about 0.004 but are not bit-identical: same code, data, and
  seed give slightly different numbers on different machines/library versions. Consistent with the
  cross-machine variance the milestone saw (0.786 vs 0.854).
- On this laptop the transformer is ~2.5× faster than on Austin's and the CNN ~1.5× slower.

**Rescaled estimates for this laptop's run list:**

| Group | Runs | Estimate |
|---|---|---|
| base_bill | CNN 12 ep + transformer 15 ep, seed 0 | ~23 + ~4 min |
| D | CNN + transformer with path head, seed 0 | ~24 + ~4 min |
| E | transformer with Fourier features, seed 0 | ~4 min |
| C1 | transformer, 40 epochs | ~10 min |
| C2 | dim 128, 6 layers, 8 heads, 40 epochs | unmeasured; likely ~30–60 min (time epoch 1) |
| **Total** | | **~1.5–2 h**, dominated by the two CNN runs |

---

## 6. Figures and tables — what exists and what each one shows

All built by script from `results/summary.json` (made by `aggregate.py`) or the raw result JSONs; no
number is typed by hand. Each saved as PDF + 300-dpi PNG at report size (`figs/`, 5.5 in wide, 7 pt) and
poster size (`figs/poster/`, 12 in wide, 16 pt). Style: transformer `#2a78d6` circles, CNN `#eb6834`
squares, ignore-bounces reference dashed grey, chance dotted; markers/hatches so color is never the only cue.

| # | File | Script | Content | Use |
|---|---|---|---|---|
| 1 | `fig_task` | `fig_task.py` | grid maze (training) vs. random-angle arena (held out), each with traced hits after 0, 1, 2 bounces. Shots chosen by rule: centre of a hitting-angle window, ≥0.05 from any wall end, and the held-out panel must bounce off an angled wall | report + poster |
| 2 | `fig_main` | `fig_main.py` | balanced accuracy vs. B, mean ± 1 std band over 3 seeds; left grid (B 0–2 from test, 3–4 from more_bounces, trained range shaded), right new angles; reference + chance | report + poster (main result) |
| 3a | `fig_ablations_data` | `fig_ablations.py` | "what we trained on": baseline vs. A (B≤4) vs. B (mixed walls), per model, on the three held-out splits | report + poster |
| 3b | `fig_ablations_model` | `fig_ablations.py` | "what we gave the model": baseline vs. D, E, (D+E), C1, C1b, C2 | report + poster |
| 4 | `fig_hitrecall` | `fig_hitrecall.py` | share of true hits caught vs. the number of bounces the hit actually took; test and more_bounces | report if space, poster |
| 5 | `fig_curves` | `fig_curves.py` | val balanced accuracy and train loss per epoch: baseline transformer (3 seeds), C1, C1b, C2 | appendix, poster |
| 6 | `fig_qualitative` | `fig_qualitative.py` | 1440 shots (every 0.25°) in one scene, colored true positive / missed hit / false alarm, both models; one success scene (test) and one failure scene (new angles), chosen by rule | poster, report if space |
| 7 | `fig_diagram` | `fig_diagram.py` | schematic of both input representations and the shared output heads, with parameter counts | poster |
| T1 | `table_main.tex` | `make_tables.py` | reference / CNN / transformer × test / more bounces / new angles, mean ± std, n seeds | report |
| T2 | `table_ablations.tex` | `make_tables.py` | every variant: what changed, n, train acc., three held-out splits | report |

Already committed: Fig 1, Fig 7 (and the milestone `acc_vs_bounces`, `sample_paths*`, `results_table.tex`).
The others are committed as soon as the runs that feed them finish.

**Fig 6 (qualitative) scene selection, seed-0 weights, first 40 scenes of each split, by rule:**
- Success: `test` scene 5 (grid, B=1): CNN 0.945, transformer 0.946 balanced accuracy over 1440 shots.
- Failure: `new_angles` scene 4 (B=2): CNN 0.534, transformer 0.547.
- Observation from the figure (to verify before claiming): in the failure scene, both models' false alarms
  fan out toward the enemy where an angled wall blocks the direct line, and most missed hits are multi-bounce
  paths off the angled walls / boundary.

## 7. Final results (Dec 3, evening)

All 10 ablation runs (A, B, D, E, C1, C1b, C2; seed 0) finished in 145.5 min with no failures. C2 took 40.1 min, so it
was not cut short. Every number, and the two readings of each ablation, are in `report/RESULTS_NOTES.md`.
Group DE (path head + Fourier) was not run because E hurt new angles. Seeds 1 and 2 for A, B, D and E were started
at 9:10 PM (`run_all.py E B D A --seeds 1 2`, about 2 h 45 min). C stays single-seed.
Seeds 1 and 2 finished at 11:53 PM (165 min, no failures). Summary, figures and tables were regenerated from all
30 runs; `report/RESULTS_NOTES.md` now holds the 3-seed numbers.
