# Bank Shots — poster notes

Draft. The pitch, 30-second summary, and headline numbers are filled in only after the final runs;
interpretation and takeaways are the team's to write (marked TODO(team)).

## Pitch and spoken summary

- **One-sentence pitch:** TODO(team) — e.g. built around: "We test whether neural networks learn how bullets
  bounce, or just memorize the mazes they trained on, by asking them about more bounces and wall angles
  they have never seen."
- **30-second summary:** TODO(team), after results. Raw material: question → two models that see the arena
  differently → two held-out shifts → what held up and what broke → which ablation explained it.

## Suggested layout (left to right)

1. **Question** — physics or memorization? One line plus the title.
2. **Task and data** — Fig 1 (`figs/poster/fig_task`): input (walls, shooter, enemy, angle, B) → output
   (hit within B bounces; bounce count). Exact labels from our own ray tracer, 50/50 hits and misses.
3. **Two models** — Fig 7 (`figs/poster/fig_diagram`): pixels (CNN) vs. wall coordinates (transformer), same heads.
4. **Main result** — Fig 2 (`figs/poster/fig_main`): accuracy vs. B, 3 seeds, trained range shaded,
   ignore-bounces reference.
5. **Ablations** — Fig 3a/3b (`fig_ablations_data`, `fig_ablations_model`): what we trained on vs. what we gave the model.
6. **What goes wrong** — Fig 4 (`fig_hitrecall`: which hits are missed) and Fig 6 (`fig_qualitative`: one scene, every 0.25°).
7. **Takeaways** — TODO(team).
8. **Future work** — rollout model (one bounce at a time); the full tank game, bot, imitation learning, and RL were descoped.

## Headline numbers

From `results/summary.json` (3 seeds, mean ± std; balanced accuracy, chance 0.5). Which to show is TODO(team).

- In distribution (grid, B ≤ 2): CNN 0.852 ± 0.005, transformer 0.847 ± 0.003 (tied); ignore-bounces reference 0.724.
- More bounces (B = 3, 4): CNN 0.663, transformer 0.682; reference 0.560. Training on B = 3, 4 (A) only reaches 0.69.
- New wall angles: transformer 0.808 ± 0.003 vs CNN 0.739 ± 0.068; reference 0.698.
- Clearest ablation effects: mixed-wall training (B) lifts the CNN on new angles to 0.815 ± 0.005; Fourier features (E)
  drop the transformer on new angles to 0.726 ± 0.019.

## Likely questions and answers (from the design decisions)

**Why balanced accuracy?** It is the mean of hit recall and miss recall, so chance is exactly 0.5 and a
model cannot score well by always guessing one class. The splits are balanced 50/50 anyway, but balanced
accuracy stays meaningful within subgroups (e.g. per B) where the ratio can differ.

**Why the "ignore bounces" reference?** It predicts a hit only if the enemy is in the direct line of fire. It is
perfect at B = 0 and knows nothing about bounces, so any score a model gets above it at B ≥ 1 must come from
reasoning about bounces. It turns "the model is 75% accurate" into "the model gets X points from bounce reasoning".

**Why is B an input?** So one model can be asked about more bounces than it trained on (B = 3, 4). B is scaled
as B/4, so B = 3, 4 are inputs of 0.75 and 1.0, outside the trained range of 0 to 0.5.

**Why no positional encoding in the transformer?** The walls are an unordered set: listing them in a different
order describes the same arena. Without positional encoding (and with a padding mask), the model's output does not
depend on wall order, the same principle as Deep Sets and PointNet.

**Why balance hits and misses?** About 96% of random shots miss. Without balancing, a model could score 96% plain
accuracy by always saying "miss". We fire 256 jittered angles per scene and keep up to 4 hits and the same number of misses.

**Why only ~75k training shots?** The proposal planned 1M; we cut to 10,000 scenes (~75k shots) so a run trains
on a laptop CPU in 5–25 minutes, which made 3 seeds and 6 ablations possible in the time we had.

**Why is the transformer smaller (144k vs. 756k parameters)?** Its input is ~20 wall tokens of 4 numbers rather than
a 64×64×4 image, so it needs far fewer weights to read it; we sized each model to train in similar time. Ablation C
tests whether the transformer is capacity-limited (C2: 814k parameters).

**What does "underfitting" mean here?** At the milestone the transformer's train accuracy (0.851) was almost equal to
its test accuracy (0.849), and it caught only ~60% of 2-bounce hits even on the training data. A model that is
memorizing would score much higher on training data than on test. Ablations C, D, E test three different causes.

**Why were the game and agents cut?** The original plan (moving tanks, a scripted bot, behavior cloning, DAgger,
PPO) was too large for the time left. We kept the part that answers a clean scientific question on a laptop:
does a network learn bounce physics? The agent work is future work.

**What would the rollout model change?** Instead of predicting the whole multi-bounce outcome in one shot, it would
learn one bounce at a time (current position and direction → next wall hit and reflected direction) and be applied
B times. A single bounce is the same physics at any depth, so it should extrapolate to B = 3, 4; the risk is that
errors compound across steps.

**Why did C2 use a different learning rate?** At the baseline learning rate (1e-3) the bigger transformer stayed at
chance for 3 epochs (its hit/miss output never left 0.5). At 3e-4 it trains. To keep the comparison fair we added a
control (C1b: normal size, same 3e-4 and 40 epochs), so size and learning rate can be separated.

**Did you tune on the test sets?** No. Model selection (best epoch) uses only the validation split of the training
distribution. Test, more_bounces, and new_angles were never used for any choice.

**Why Fourier features (Ablation E)?** A hit can depend on about a degree of firing angle after several bounces.
Networks fed raw low-dimensional coordinates are known to fit fine detail poorly (Tancik et al., 2020); sinusoids at
increasing frequencies give the model a finer encoding of the same numbers without adding any physics.

**Why not give the model wall normals?** That hands it one ingredient of the reflection formula, which blurs what was
learned versus given. Every variant states exactly what it was given.
