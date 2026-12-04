"""Aggregate every results/*.json run into mean, sample std (ddof=1), and n per (model, tag).

Writes results/summary.json and results/summary.csv. Figures and tables read these files, so no
number in the report is typed by hand.

Metric names are flat strings, e.g.
  test.balanced_acc              more_bounces.by_B.3        new_angles.hit_recall_by_hit_bounce.1
  test.bounce_class_acc_on_hits  test.path_vertex_err.mean  train_used.balanced_acc   best_epoch
`train_used` / `val_used` are the split the run actually trained / selected on (e.g. train_b4).
Groups are named by model and tag: "cnn", "transformer", "cnn_b4", "transformer_auxpts", ...
Files under results/milestone/ (milestone runs from Austin's laptop) and smoke-test runs are excluded.
The ignore-bounces reference is included as group "reference" (deterministic, n = 1).

Usage: python aggregate.py
"""
import csv, glob, json, os
from collections import defaultdict
import numpy as np

SPLIT_KEYS = ["balanced_acc", "bounce_class_acc_on_hits", "by_B", "hit_recall_by_hit_bounce", "path_vertex_err"]


def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}.{k}", v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)


def run_metrics(r):
    m = {}
    names = {"train_used": r.get("train_split", "train"), "val_used": r.get("val_split", "val")}
    for s in ["test", "more_bounces", "new_angles", "train", "val", "train_b4", "val_b4",
              "train_mixed", "val_mixed"]:
        if s in r:
            for k in SPLIT_KEYS:
                if k in r[s]:
                    flatten(f"{s}.{k}", r[s][k], m)
    for alias, s in names.items():
        for k in SPLIT_KEYS:
            if s in r and k in r[s]:
                flatten(f"{alias}.{k}", r[s][k], m)
    for k in ["params", "best_epoch", "train_seconds", "epochs"]:
        if k in r and r[k] is not None:
            m[k] = float(r[k])
    if r.get("history"):
        m["final_val_balanced_acc"] = r["history"][-1]["val_balanced_acc"]
        m["final_train_loss"] = r["history"][-1]["train_loss"]
    return m


def main():
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join("results", "*.json"))):
        if os.path.basename(f) in ("summary.json",):
            continue
        r = json.load(open(f, encoding="utf-8"))
        if "model" not in r or str(r.get("tag", "")).startswith("smoke"):
            continue
        g = r["model"] + (f"_{r['tag']}" if r.get("tag") else "")
        groups[g].append((r, f))

    summary = {}
    for g, runs in sorted(groups.items()):
        per = [run_metrics(r) for r, _ in runs]
        keys = sorted(set().union(*per))
        stats = {}
        for k in keys:
            v = np.array([p[k] for p in per if k in p])
            stats[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
                        "n": int(len(v))}
        r0 = runs[0][0]
        summary[g] = {"model": r0["model"], "tag": r0.get("tag", ""), "seeds": sorted(r["seed"] for r, _ in runs),
                      "files": [os.path.basename(f) for _, f in runs],
                      "hosts": sorted({r.get("env", {}).get("hostname", "unknown") for r, _ in runs}),
                      "train_split": r0.get("train_split", "train"), "val_split": r0.get("val_split", "val"),
                      "metrics": stats}

    ref_path = os.path.join("results", "reference_line_of_sight.json")
    if os.path.exists(ref_path):
        m = {}
        for s, v in json.load(open(ref_path, encoding="utf-8")).items():
            for k in SPLIT_KEYS:
                if k in v:
                    flatten(f"{s}.{k}", v[k], m)
        summary["reference"] = {"model": "reference", "tag": "", "seeds": [], "files": [os.path.basename(ref_path)],
                                "metrics": {k: {"mean": x, "std": None, "n": 1} for k, x in sorted(m.items())}}

    with open(os.path.join("results", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join("results", "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "mean", "std", "n"])
        for g, s in summary.items():
            for k, v in s["metrics"].items():
                w.writerow([g, k, f"{v['mean']:.6f}", "" if v["std"] is None else f"{v['std']:.6f}", v["n"]])
    for g, s in summary.items():
        t = s["metrics"].get("test.balanced_acc"); mb = s["metrics"].get("more_bounces.balanced_acc")
        na = s["metrics"].get("new_angles.balanced_acc")
        fmt = lambda x: "  n/a " if x is None else (f"{x['mean']:.3f}" + (f"±{x['std']:.3f}" if x["std"] is not None else ""))
        print(f"{g:28s} n={len(s['seeds']) or 1}  test {fmt(t):12s} more_bounces {fmt(mb):12s} new_angles {fmt(na)}")


if __name__ == "__main__":
    main()
