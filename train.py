"""Train the baselines and the CNN. Usage: python src/train.py [--classical] [--cnn]   (default: both)"""
import argparse, json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchvision
from imblearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from evaluate import report
from features import extract
from model import EPOCHS, SIZE, WEIGHTS, build, load_cnn, probabilities, to_tensor
from prepare_data import RESULTS, ROOT, SEED, labelled, split

K = 150  # features kept by the ANOVA filter


def train_classical():
    paths, y, groups, classes, _, _ = labelled()
    with ThreadPoolExecutor() as pool:
        X = np.stack([r[0] for r in pool.map(extract, paths)])
    tr, te = split(5, y, groups)[0]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    k = min(K, X.shape[1] // 2)
    prep = Pipeline(build("SVM (RBF)", "No correction", ytr, k).steps[:-1]).fit(Xtr, ytr)
    funnel = [int(X.shape[1]), int(prep["var"].get_support().sum()), int(len(prep["corr"].keep_)), int(k)]
    folds, cv = split(3, ytr, None if groups is None else groups[tr]), []
    for model in ("Logistic regression", "SVM (RBF)", "Random forest"):
        for strategy in ("No correction", "Class weighting", "Hybrid resampling"):
            m = []
            for a, b in folds:
                pred = build(model, strategy, ytr[a], k).fit(Xtr[a], ytr[a]).predict(Xtr[b])
                m.append((f1_score(ytr[b], pred, average="macro"), balanced_accuracy_score(ytr[b], pred),
                          accuracy_score(ytr[b], pred)))
            mean, sd = np.mean(m, 0), np.std(m, 0)
            cv.append({"model": model, "strategy": strategy, "f1": mean[0], "f1_sd": sd[0], "bacc": mean[1], "acc": mean[2]})
            print(cv[-1], flush=True)
    best = max(cv, key=lambda r: r["f1"])  # chosen on CV only, never on the test set
    pipe = build(best["model"], best["strategy"], ytr, k).fit(Xtr, ytr)
    sc = pipe.decision_function(Xte) if not hasattr(pipe, "predict_proba") else pipe.predict_proba(Xte)
    result = {"best": best, "n_train": len(tr), "n_test": len(te), **report(yte, pipe.predict(Xte), sc, ytr, classes)}
    RESULTS.mkdir(exist_ok=True)
    json.dump({"cv": cv, "funnel": funnel, "test": result}, open(RESULTS / "classical.json", "w"), indent=2, default=float)
    print("baseline test:", result["metrics"], flush=True)


def train_cnn():
    out = RESULTS
    out.mkdir(exist_ok=True)
    paths, y, groups, classes, _, _ = labelled()
    tr, te = split(5, y, groups)[0]                       # same hold-out as the classical models
    a, b = split(8, y[tr], None if groups is None else groups[tr])[0]
    fit, val = tr[a], tr[b]                               # validation picks the epoch, never the test set
    print("Loading images for the CNN...", flush=True)
    X = np.stack([load_cnn(p) for p in paths])
    weights = ROOT / "data" / "resnet18_imagenet.pth"
    if not weights.exists():
        print("Downloading ImageNet weights (45 MB)...", flush=True)
        urllib.request.urlretrieve(WEIGHTS, str(weights) + ".part")
        os.replace(str(weights) + ".part", weights)
    torch.manual_seed(SEED)
    m = torchvision.models.resnet18()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    m.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=False)
    m.fc = torch.nn.Linear(512, len(classes))
    rng_state = torch.get_rng_state()
    cw = np.sqrt(len(fit) / (len(classes) * np.bincount(y[fit])))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=0.05)
    steps = len(fit) // 64
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * max(steps, 1))
    ckpt, start, best, history, kept = out / "cnn_checkpoint.pt", 0, -1.0, [], None
    key = [len(fit), len(classes), SIZE, EPOCHS]
    if ckpt.exists():
        c = torch.load(ckpt, weights_only=False)
        if c["key"] == key:
            m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
            start, best, history, kept = c["epoch"], c["best"], c["history"], c["kept"]
    for ep in range(start, EPOCHS):
        m.train()
        torch.set_rng_state(rng_state)  # same augmentation stream every epoch: resumed and uninterrupted runs agree
        order, total = np.random.default_rng(SEED + ep).permutation(fit), 0.0
        for s in range(steps):
            i = order[s * 64:(s + 1) * 64]
            x = to_tensor(X[i])
            for op in (lambda v: v.flip(2), lambda v: v.flip(3), lambda v: v.transpose(2, 3)):
                pick = torch.rand(len(i)) < 0.5
                x[pick] = op(x[pick])
            x = x * (1 + 0.2 * (torch.rand(len(i), 1, 1, 1) - 0.5)) + 0.3 * (torch.rand(len(i), 1, 1, 1) - 0.5)
            loss = loss_fn(m(x), torch.from_numpy(y[i]).long())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item()
            if s % 20 == 0:
                print(f"CNN epoch {ep + 1}/{EPOCHS}, batch {s}/{steps}", flush=True)
        pv = probabilities(m, X[val]).argmax(1)
        score = float(f1_score(y[val], pv, average="macro"))
        if score > best:
            best, kept = score, {k: v.clone() for k, v in m.state_dict().items()}
        history.append({"epoch": ep + 1, "loss": total / max(steps, 1), "f1": score,
                        "acc": float(accuracy_score(y[val], pv))})
        print(history[-1], flush=True)
        torch.save({"key": key, "epoch": ep + 1, "model": m.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "history": history, "kept": kept}, ckpt)
    m.load_state_dict(kept)
    p = probabilities(m, X[te])
    result = {"best": {"model": "CNN ResNet18 (ImageNet transfer)", "strategy": "class-weighted loss"},
              "n_train": len(fit), "n_test": len(te), **report(y[te], p.argmax(1), p, y[fit], classes)}
    result = json.loads(json.dumps(result, default=float))
    torch.save({"state": kept, "classes": classes, "labels": {q.stem: classes[int(c)] for q, c in zip(paths, y)},
                "test": [paths[i].stem for i in te]}, out / "cnn.pt")
    (out / "cnn.json").write_text(json.dumps({"history": history, "test": result}, indent=2))
    ckpt.unlink(missing_ok=True)
    print("Saved results/cnn.pt", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--cnn", action="store_true")
    a = ap.parse_args()
    if a.classical or not a.cnn:
        train_classical()
    if a.cnn or not a.classical:
        train_cnn()
