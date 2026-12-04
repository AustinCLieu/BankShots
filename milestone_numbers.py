"""Print every number quoted in the milestone's Partial Results text."""
import json

c = json.load(open("results/milestone/cnn_seed0.json"))
t = json.load(open("results/milestone/transformer_seed0.json"))
r = json.load(open("results/reference_line_of_sight.json"))
f = lambda x: f"{x:.3f}"

for name, m in [("cnn", c), ("transformer", t)]:
    print(f"\n{name}")
    print("  train / test:", f(m["train"]["balanced_acc"]), "/", f(m["test"]["balanced_acc"]))
    print("  test by B:", {k: f(v) for k, v in m["test"]["by_B"].items()})
    print("  more_bounces:", f(m["more_bounces"]["balanced_acc"]))
    print("  new_angles:", f(m["new_angles"]["balanced_acc"]),
          " by B:", {k: f(v) for k, v in m["new_angles"]["by_B"].items()})
    print("  drop test->new_angles (points):",
          round(100 * (m["test"]["balanced_acc"] - m["new_angles"]["balanced_acc"]), 1))
    print("  % of 3-4 bounce hits caught:",
          {k: f(v) for k, v in m["more_bounces"]["hit_recall_by_hit_bounce"].items() if int(k) >= 3})
    print("  % of 2-bounce hits caught on TRAIN:", f(m["train"]["hit_recall_by_hit_bounce"]["2"]))

print("\nreference test by B:", {k: f(v) for k, v in r["test"]["by_B"].items()},
      " more_bounces:", f(r["more_bounces"]["balanced_acc"]))