# Bank Shots — results notes (final experiments)

Every number from the final runs, in plain language, for writing the Results and Discussion sections.
Source of truth: `results/summary.json` (from `python aggregate.py`). All runs were on Bill's laptop (CPU, 16 cores,
TF 2.22 / Keras 3.16), on Dec 3, 2026.

**Status:** final. Baseline and ablations A, B, D, E have 3 seeds (0, 1, 2). C (C1, C1b, C2) has seed 0 only and
must be reported as single-seed. All 30 runs finished with no failures.

The metric is balanced accuracy (mean of hit recall and miss recall; chance = 0.5). "±" means sample std over seeds
(ddof = 1). Model selection (best epoch) used only the validation split of each run's own training distribution.
Test, more_bounces and new_angles were never used for any choice.

Interpretation is the team's: statements marked **Fact** are read straight from the results. Statements marked
**Hypothesis** are possible explanations that have not been tested.

---

## 1. Baseline (3 seeds)

| | Train | Test (grid, B ≤ 2) | More bounces (B = 3, 4) | New wall angles |
|---|---|---|---|---|
| Ignore-bounces reference | – | 0.724 | 0.560 | 0.698 |
| CNN (pixels), 756k params | 0.887 ± 0.008 | 0.852 ± 0.005 | 0.663 ± 0.004 | 0.739 ± 0.068 |
| Transformer (walls), 144k params | 0.850 ± 0.004 | 0.847 ± 0.003 | 0.682 ± 0.008 | 0.808 ± 0.003 |

By bounce limit B (mean over 3 seeds):

| | test B=0 | B=1 | B=2 | more_b. B=3 | B=4 | new_angles B=0 | B=1 | B=2 |
|---|---|---|---|---|---|---|---|---|
| Reference | 1.000 | 0.670 | 0.584 | 0.568 | 0.550 | 1.000 | 0.645 | 0.574 |
| CNN | 0.967 | 0.869 | 0.754 | 0.695 | 0.629 | 0.833 | 0.762 | 0.669 |
| Transformer | 0.978 | 0.858 | 0.743 | 0.703 | 0.659 | 0.981 | 0.830 | 0.693 |

- **Fact:** in-distribution, the two models are tied (0.852 vs 0.847; the difference is about one seed std).
- **Fact:** both beat the reference at every B ≥ 1 on every split, so both learned some bounce reasoning.
  The margin over the reference shrinks as B grows: test B = 1 about +0.19, B = 2 about +0.16, B = 4 about +0.08–0.11.
- **Fact:** on more bounces the transformer is slightly ahead (0.682 vs 0.663, about 2–3 std).
- **Fact:** on new wall angles the transformer is clearly ahead and stable (0.808 ± 0.003). The CNN is lower and very
  seed-dependent (0.739 ± 0.068; seeds range 0.661 to 0.784). The CNN loses most at **B = 0** (0.833 ± 0.128 vs the
  transformer's 0.981): it often fails at shots with no bounce at all once walls are angled.
- **Fact:** the transformer barely overfits (train 0.850 vs test 0.847). The CNN overfits a little (0.887 vs 0.852).
- **Fact:** the CNN's more_bounces balanced accuracy is stable over seeds, but its recall on 3-bounce hits is not
  (0.41, 0.73, 0.78 for seeds 0, 1, 2).
  **Hypothesis:** the seeds differ mainly in how readily they say "hit" (decision threshold), not in what they learned.
- Seed 0 here vs. the milestone run (different machine): CNN 0.847/0.664/0.773 vs 0.854/0.684/0.756; transformer
  0.844/0.677/0.809 vs 0.849/0.675/0.809 (test / more bounces / new angles). Same picture; small numeric drift.

## 2. Ablations (3 seeds each except C, which is seed 0 only)

Mean ± sample std over seeds 0, 1, 2. C rows are single runs (n = 1).

| Variant | n | Train* | Test | More bounces | New angles |
|---|---|---|---|---|---|
| CNN baseline | 3 | 0.887 ± 0.008 | 0.852 ± 0.005 | 0.663 ± 0.004 | 0.739 ± 0.068 |
| A: CNN, train on B ≤ 4 | 3 | 0.805 ± 0.002 | 0.841 ± 0.002 | 0.694 ± 0.003 | 0.756 ± 0.002 |
| B: CNN, mixed walls | 3 | 0.859 ± 0.008 | 0.826 ± 0.007 | 0.649 ± 0.010 | 0.815 ± 0.005 |
| D: CNN, + path supervision | 3 | 0.904 ± 0.008 | 0.859 ± 0.007 | 0.685 ± 0.004 | 0.744 ± 0.026 |
| Transformer baseline | 3 | 0.850 ± 0.004 | 0.847 ± 0.003 | 0.682 ± 0.008 | 0.808 ± 0.003 |
| A: transformer, train on B ≤ 4 | 3 | 0.773 ± 0.001 | 0.846 ± 0.003 | 0.691 ± 0.003 | 0.804 ± 0.000 |
| B: transformer, mixed walls | 3 | 0.848 ± 0.002 | 0.846 ± 0.003 | 0.666 ± 0.004 | 0.840 ± 0.003 |
| D: transformer, + path supervision | 3 | 0.859 ± 0.005 | 0.852 ± 0.005 | 0.674 ± 0.004 | 0.813 ± 0.003 |
| E: transformer, + Fourier features | 3 | 0.868 ± 0.005 | 0.842 ± 0.002 | 0.672 ± 0.006 | 0.726 ± 0.019 |
| C1: transformer, 40 epochs | 1 | 0.875 | 0.859 | 0.686 | 0.816 |
| C1b: transformer, 40 ep, lr 3e-4 | 1 | 0.872 | 0.855 | 0.677 | 0.814 |
| C2: transformer dim 128 / 6 layers / 8 heads, 40 ep, lr 3e-4 (814k params) | 1 | 0.862 | 0.856 | 0.684 | 0.816 |

\*Train is accuracy on each run's own training split. For A this split includes B = 3, 4, so it is not comparable
to the others.

### A — train on B ∈ {0..4} (is B = 3, 4 hard because it is unseen, or hard anyway?)
- **Fact:** with B = 3, 4 *in the training data*, more-bounces accuracy rises only to 0.694 ± 0.003 (CNN) and
  0.691 ± 0.003 (transformer), from 0.663 / 0.682. By B: B = 3 0.714 / 0.713, B = 4 0.672 / 0.668.
- **Fact:** accuracy on the train_b4 training data itself is low (0.805 CNN, 0.773 transformer). Even fitting
  long bounce chains on data the models see is hard.
- **Fact:** test (B ≤ 2) is unchanged for the transformer (0.846) and slightly lower for the CNN (0.841 vs 0.852).
- **Fact (side effect):** the CNN's new-angles score becomes stable across seeds (0.756 ± 0.002 vs 0.739 ± 0.068).
- Two readings:
  - (a) Most of the B = 3, 4 drop is not extrapolation failure: long chains are hard for these models even when
    trained on. Not having seen B = 3, 4 explains only about +0.01 (transformer) to +0.03 (CNN).
  - (b) Training on B ≤ 4 with the same 10k scenes spreads the data over more B values, so each B gets less data.
    A bigger dataset might close more of the gap. Not tested.

### B — train on 50% grid + 50% angled walls (is the CNN's new-angle weakness its input or its data?)
- **Fact:** new wall angles improves for both models: CNN 0.739 ± 0.068 → 0.815 ± 0.005, transformer
  0.808 ± 0.003 → 0.840 ± 0.003.
- **Fact:** the CNN's B = 0 problem on new angles disappears (0.833 ± 0.128 → 0.961 ± 0.007), and its seed-to-seed
  spread on new angles shrinks from 0.068 to 0.005.
- **Fact:** test (pure grid) drops for the CNN (0.852 → 0.826, about 5 std) and is unchanged for the transformer
  (0.846). More bounces drops slightly for both (CNN 0.649, transformer 0.666).
- **Caveat:** new_angles is no longer fully out of distribution for these runs (the random-angle arena
  generator is in training, although the scenes are different, with separate seeds). Reported as "what training data
  buys", not as generalization.
- Two readings:
  - (a) The CNN's weakness on angled walls is mostly a data gap: with angled walls in training, pixels nearly
    catch up (0.815 vs the transformer's 0.840).
  - (b) The transformer still generalizes better *without* seeing angled walls (0.808) than the CNN does at
    baseline (0.739), so the representation matters when the data does not cover the shift. The CNN also pays more
    for the mixed data on grid test (−0.026 vs −0.001).

### C — more training time / capacity for the transformer (is it underfit for lack of time or size?) — single seed
- **Fact:** 40 epochs (C1) raises train 0.850 → 0.875 and test 0.847 → 0.859. Best epoch was 39 of 40, so it
  was still improving. Test 2-bounce hit recall rises 0.607 → 0.731.
- **Fact:** lr 3e-4 (C1b) gives about the same: train 0.872, test 0.855.
- **Fact:** the 5.7× bigger model (C2, 814k params) gives no extra gain over its control C1b: test 0.856 vs 0.855,
  more bounces 0.684 vs 0.677, new angles 0.816 vs 0.814. Its training loss does go lower (0.40 vs 0.44 at
  epoch 40; Fig 5), but validation accuracy does not follow.
- **Fact:** none of the C variants moves more bounces meaningfully (0.677–0.686 vs 0.682 ± 0.008).
- **Fact:** C1 more-bounces hit recall at 3–4 bounces drops (0.567 → 0.489, 0.531 → 0.425) while miss recall
  rises, so balanced accuracy is unchanged.
- **C2 learning rate:** at lr 1e-3 the C2 model stayed at chance (0.500) for 3 epochs, so C2 uses 3e-4. C1b is
  the control at that lr.
- Reading: the transformer's in-distribution underfitting is partly training time (+0.012 test after 40 epochs,
  about 4 baseline std, but n = 1). Size is not the limit. Longer training does not help extrapolation to more bounces.
- Timing: C1 11.2 min, C1b 9.4 min, C2 40.1 min. Not repeated with more seeds because of time (C2 alone is 40 min per seed).

### D — extra head predicting the path's bounce points (is the hit/miss label too weak a signal?)
- **Fact:** CNN: more bounces rises 0.663 ± 0.004 → 0.685 ± 0.004 (about 5 std; both B = 3 and B = 4 rise:
  0.695 → 0.713, 0.629 → 0.655). Test rises slightly (0.852 → 0.859). New angles unchanged (0.744 ± 0.026 vs
  0.739 ± 0.068). Test 2-bounce hit recall 0.608 → 0.697.
- **Fact:** transformer: test slightly up (0.847 → 0.852), more bounces slightly down (0.682 → 0.674), new angles
  unchanged (0.813 vs 0.808).
- **Note:** the seed-0 CNN new-angles drop (0.719) seen earlier was seed noise; the 3-seed mean is unchanged.
- Two readings:
  - (a) For the CNN, being told where the bullet goes helps it reason about longer chains a little. The transformer
    gets nothing from it.
  - (b) The effect is small in absolute terms (+0.02) and well below the reference-to-model gap, so the hit label
    is not the main bottleneck for either model.

### E — Fourier features of coordinates and angle, transformer (is input precision the bottleneck?)
- **Fact:** train goes up (0.850 → 0.868 ± 0.005) but test goes slightly down (0.842 ± 0.002) and **new angles falls
  sharply** (0.808 ± 0.003 → 0.726 ± 0.019; seeds 0.729, 0.743, 0.705). Holds on all three seeds.
- **Fact:** the drop is largest at **B = 0** on new angles (0.981 → 0.891 ± 0.022): direct shots past angled walls,
  which the baseline transformer handles almost perfectly.
- **Hypothesis (not tested):** grid walls lie on a fixed lattice: every endpoint coordinate is a multiple of 1/4
  (`sim.grid_arena`, a 4×4 grid). High-frequency sinusoids let the model key on exact lattice positions, which then
  break for walls off the lattice. That is a form of shortcut learning (Geirhos et al., 2020).
- Reading: input precision is not the bottleneck. Finer encoding fits training data better and generalizes worse
  to new geometry. Because E hurt, the combined D + E run (group DE) was not run.

## 3. Summary of what changed the held-out scores (3 seeds, except C)

| Question | Answer from the runs |
|---|---|
| Does more bounces fail only because B = 3, 4 are unseen? | Mostly no (A: training on them adds only +0.01 to +0.03; train_b4 itself is fit poorly) |
| Is the CNN's angled-wall weakness its input or its data? | Mostly data (B: +0.08 and seed spread gone), but the transformer generalizes better without angled walls, and loses nothing on grid test |
| Is the transformer underfit for lack of time or size? | Time, a little (C1 +0.012 test, n = 1); not size (C2 = C1b) |
| Is the hit label too weak a signal? | Small help for the CNN on more bounces (+0.02, D); none for the transformer |
| Is input precision the bottleneck? | No; Fourier features hurt new angles badly (E: −0.08, all seeds) |

## 4. Figures and tables generated from these results

- Fig 2 `figs/fig_main` — accuracy vs B, both models, 3 seeds (±1 std band), reference line, trained range shaded.
- Fig 3a `figs/fig_ablations_data` — baseline vs A vs B, per split, per model.
- Fig 3b `figs/fig_ablations_model` — baseline vs D, E, C1, C1b, C2 (transformer) and D (CNN).
- Fig 4 `figs/fig_hitrecall` — share of hits caught by actual bounce count, test vs more bounces.
- Fig 5 `figs/fig_curves` — validation accuracy and training loss per epoch, transformer baseline (3 seeds) vs C1, C1b, C2.
- Fig 6 `figs/fig_qualitative` — one success scene (test scene 5: CNN 0.945, transformer 0.946) and one failure
  scene (new_angles scene 4: 0.534 / 0.547), every 0.25°, seed-0 weights.
- Tables: `figs/table_main.tex` (baseline), `figs/table_ablations.tex` (all variants, n shown).

## 5. TODO(team)

- Final interpretation and wording of each reading above.
- Decide which ablation goes in the abstract (B and E have the largest effects).
