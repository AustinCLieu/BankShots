"""Non-learned reference points for the shot-prediction task.

direct_line_of_sight : predict HIT if and only if the bullet would hit the enemy with 0 bounces
                       (i.e. ignore all bouncing). Perfect when B = 0; anything a learned model
                       gains above it for B >= 1 must come from reasoning about bounces.
chance               : balanced accuracy 0.5 (every split is exactly half hits).
The exact ray tracer itself scores 1.0 by construction (it produced the labels).
"""
import json, os
import numpy as np
from sim import trace
from train import balanced_acc

os.makedirs("results", exist_ok=True)
out = {}
for split in ["test", "more_bounces", "new_angles"]:
    d = dict(np.load(f"data/{split}.npz"))
    pred = np.zeros(len(d["hit"]), int)
    for s in np.unique(d["scene"]):
        idx = np.where(d["scene"] == s)[0]
        walls = d["walls"][s][d["wmask"][s]].astype(np.float64)
        h, _, _, _ = trace(walls, d["shooter"][s], d["angle"][idx], d["enemy"][s], max_bounces=0)
        pred[idx] = h
    B = d["B"][d["scene"]]
    out[split] = {"balanced_acc": balanced_acc(d["hit"], pred),
                  "by_B": {int(b): balanced_acc(d["hit"][B == b], pred[B == b]) for b in np.unique(B)}}
    print(split, json.dumps(out[split]))
json.dump(out, open("results/reference_line_of_sight.json", "w"), indent=1)