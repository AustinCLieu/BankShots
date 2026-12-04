"""Run the final-report experiments in order, resumably.

Usage:
  python run_all.py                    # every group, in the order below
  python run_all.py base A             # just these groups
  python run_all.py A D --seeds 1 2    # extra seeds for ablations that showed an effect
  python run_all.py --list             # print the run list and exit

Groups (one change from the baseline per ablation):
  base  CNN (12 epochs) and transformer (15 epochs), seeds 0, 1, 2; seed-0 weights saved for figures
  A     train on B in {0..4}               (train_b4 / val_b4)          tag b4
  B     train on mixed grid + angled walls (train_mixed / val_mixed)    tag mixed
  D     bounce-point supervision head, both models                      tag auxpts
  E     Fourier features, transformer                                   tag fourier
  C     C1:  transformer, 40 epochs (tag long)
        C2:  dim 128, 6 layers, 8 heads, 40 epochs, lr 3e-4 (tag big_lr3e4). At the baseline lr 1e-3 this
             model stayed at chance (0.500) for 3 epochs, so it is trained at 3e-4 instead.
        C1b: baseline-size transformer, 40 epochs, lr 3e-4 (tag long_lr3e4): the control that separates
             the effect of size (C2 vs C1b) from the effect of the lower learning rate (C1b vs C1).
  DE    path head + Fourier features together, transformer              tag auxpts_fourier

A run is skipped if its result JSON already exists, so the script can be stopped and restarted.
Each run's output goes to results/logs/<run>.log (UTF-8). A failed run is reported and skipped.
"""
import os, subprocess, sys, time

EPOCHS = {"cnn": 12, "transformer": 15}
ABLATIONS = {   # group: list of (model, tag, extra train.py args, epochs or None for the default)
    "A": [(m, "b4", ["--train-split", "train_b4", "--val-split", "val_b4"], None) for m in ["cnn", "transformer"]],
    "B": [(m, "mixed", ["--train-split", "train_mixed", "--val-split", "val_mixed"], None) for m in ["cnn", "transformer"]],
    "D": [(m, "auxpts", ["--aux-points"], None) for m in ["cnn", "transformer"]],
    "E": [("transformer", "fourier", ["--fourier", "6"], None)],
    "C": [("transformer", "long", [], 40),
          ("transformer", "long_lr3e4", ["--lr", "3e-4"], 40),
          ("transformer", "big_lr3e4", ["--dim", "128", "--layers", "6", "--heads", "8", "--lr", "3e-4"], 40)],
    "DE": [("transformer", "auxpts_fourier", ["--aux-points", "--fourier", "6"], None)],
}
ORDER = ["base", "A", "B", "D", "E", "C"]          # DE runs only when asked for by name
SPLITS_NEEDED = ["train", "val", "test", "more_bounces", "new_angles",
                 "train_b4", "val_b4", "train_mixed", "val_mixed"]


def runs_for(group, seeds):
    if group == "base":
        out = []
        for m in ["cnn", "transformer"]:
            for s in (seeds or [0, 1, 2]):
                out.append((m, "", s, ["--save-model"] if s == 0 else [], EPOCHS[m]))
        return out
    return [(m, tag, s, extra, ep or EPOCHS[m]) for (m, tag, extra, ep) in ABLATIONS[group]
            for s in (seeds or [0])]


def name_of(model, tag, seed):
    return f"{model}_{tag}_seed{seed}" if tag else f"{model}_seed{seed}"


def main():
    args = sys.argv[1:]
    seeds = None
    if "--seeds" in args:
        i = args.index("--seeds")
        seeds = [int(a) for a in args[i + 1:] if a.isdigit()]
        args = args[:i] + [a for a in args[i + 1:] if not a.isdigit()]
    listing = "--list" in args
    groups = [a for a in args if a != "--list"] or ORDER
    bad = [g for g in groups if g != "base" and g not in ABLATIONS]
    if bad:
        sys.exit(f"unknown group(s) {bad}; choose from {['base'] + list(ABLATIONS)}")
    plan = [r for g in groups for r in runs_for(g, seeds)]
    if listing:
        for m, tag, s, extra, ep in plan:
            done = os.path.exists(os.path.join("results", name_of(m, tag, s) + ".json"))
            print(f"{'done' if done else 'todo'}  {name_of(m, tag, s):32s} epochs={ep} {' '.join(extra)}")
        return

    # data/ is not in git; build any missing split (existing files are left alone)
    subprocess.run([sys.executable, "make_data.py"] + SPLITS_NEEDED, check=True)
    os.makedirs(os.path.join("results", "logs"), exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2")
    t_all, failed = time.time(), []
    for i, (m, tag, s, extra, ep) in enumerate(plan, 1):
        name = name_of(m, tag, s)
        if os.path.exists(os.path.join("results", name + ".json")):
            print(f"[{i}/{len(plan)}] {name}: result exists, skipping", flush=True)
            continue
        cmd = [sys.executable, "train.py", "--model", m, "--seed", str(s), "--epochs", str(ep)] + extra
        if tag:
            cmd += ["--tag", tag]
        print(f"[{i}/{len(plan)}] {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(os.path.join("results", "logs", name + ".log"), "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        mins, total = (time.time() - t0) / 60, (time.time() - t_all) / 60
        if rc != 0:
            failed.append(name)
            print(f"    FAILED (exit {rc}) after {mins:.1f} min; see results/logs/{name}.log", flush=True)
        else:
            print(f"    done in {mins:.1f} min (elapsed {total:.1f} min)", flush=True)
    print(f"finished in {(time.time() - t_all) / 60:.1f} min; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
