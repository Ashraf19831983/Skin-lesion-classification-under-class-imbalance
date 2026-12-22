"""Recompute every test-set number, table and figure from results/. Usage: python src/evaluate.py [--images a.jpg ...]"""
import argparse, json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

from model import load_cnn, make_net, probabilities
from prepare_data import RESULTS, SEED, labelled, read, split

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(yte, pred, sc, ytr, classes):
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(1000):
        b = rng.integers(0, len(yte), len(yte))
        boot.append((f1_score(yte[b], pred[b], average="macro"), balanced_accuracy_score(yte[b], pred[b])))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    p, r, f1, n = precision_recall_fscore_support(yte, pred, labels=range(len(classes)), zero_division=0)
    return {
        "metrics": {"Macro F1": f1.mean(), "Balanced accuracy": balanced_accuracy_score(yte, pred),
                    "Macro ROC-AUC": np.mean([roc_auc_score(yte == i, sc[:, i]) for i in range(len(classes))]),
                    "MCC": matthews_corrcoef(yte, pred), "Accuracy": accuracy_score(yte, pred),
                    "Majority-class accuracy": float(np.mean(yte == np.bincount(ytr).argmax()))},
        "ci": {"Macro F1": [lo[0], hi[0]], "Balanced accuracy": [lo[1], hi[1]]},
        "per_class": [{"cls": c, "precision": p[i], "recall": r[i], "f1": f1[i], "support": int(n[i])}
                      for i, c in enumerate(classes)],
        "confusion": confusion_matrix(yte, pred).tolist(), "classes": classes}


def summary(r):
    m, ci = r["metrics"], r["ci"]["Macro F1"]
    mel = next(c["recall"] for c in r["per_class"] if c["cls"] == "MEL")
    return {"acc": m["Accuracy"], "bacc": m["Balanced accuracy"], "f1": m["Macro F1"], "f1_ci": ci,
            "auc": m["Macro ROC-AUC"], "mcc": m["MCC"], "mel_recall": mel}


def figures(classes, cm, hist, errors, paths):
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("CNN, test set (row-normalised colour)", fontsize=9)
    fig.tight_layout(); fig.savefig(RESULTS / "confusion_matrix.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    e = [h["epoch"] for h in hist]
    ax.plot(e, [h["f1"] for h in hist], label="validation macro F1")
    ax.plot(e, [h["acc"] for h in hist], label="validation accuracy")
    ax.plot(e, [h["loss"] for h in hist], label="training loss")
    ax.set_xlabel("epoch"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(RESULTS / "training_curve.png", dpi=200); plt.close(fig)
    if errors:
        fig, axs = plt.subplots(1, len(errors), figsize=(2.6 * len(errors), 2.9), squeeze=False)
        for ax, e_ in zip(axs[0], errors):
            ax.imshow(cv2.cvtColor(cv2.resize(read(paths[e_["i"]]), (192, 192)), cv2.COLOR_BGR2RGB)); ax.axis("off")
            ax.set_title(f"{e_['true']} predicted {e_['pred']}\np = {e_['conf']:.2f}", fontsize=9)
        fig.tight_layout(); fig.savefig(RESULTS / "failures.png", dpi=200); plt.close(fig)


def main():
    paths, y, groups, classes, excluded, meta = labelled()
    tr, te = split(5, y, groups)[0]
    ck = torch.load(RESULTS / "cnn.pt", map_location="cpu", weights_only=True)
    if set(ck["test"]) != {paths[i].stem for i in te}:
        raise SystemExit("results/cnn.pt was trained on a different split. Re-run src/train.py --cnn.")
    net = make_net(len(classes)); net.load_state_dict(ck["state"])
    p = probabilities(net, np.stack([load_cnn(paths[i]) for i in te])); pred = p.argmax(1)
    cnn = report(y[te], pred, p, y[tr], classes)
    base = json.load(open(RESULTS / "classical.json"))
    maj = int(np.bincount(y[tr]).argmax())
    major = report(y[te], np.full(len(te), maj), np.zeros((len(te), len(classes))), y[tr], classes)
    cm = np.array(cnn["confusion"])
    errors = []
    for t, q in (("MEL", "NV"), ("BKL", "MEL")):
        hit = [(float(p[k, classes.index(q)]), int(te[k])) for k in range(len(te))
               if classes[y[te][k]] == t and classes[pred[k]] == q]
        if hit:
            c, i = max(hit)
            errors.append({"i": i, "file": paths[i].name, "true": t, "pred": q, "conf": c})
    hist = json.load(open(RESULTS / "cnn.json"))["history"]
    figures(classes, cm, hist, errors, paths)
    rows = {"majority": summary(major), "baseline": summary(base["test"]), "cnn": summary(cnn)}
    names = {"majority": "Majority class (always NV)", "baseline": "Handcrafted features + SVM (baseline)",
             "cnn": "ResNet18 CNN (ImageNet transfer)"}
    md = ["| Method | Accuracy | Balanced acc. | Macro F1 (95% CI) | ROC-AUC | MCC | MEL recall |", "|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        md.append(f"| {names[k]} | {r['acc']:.3f} | {r['bacc']:.3f} | {r['f1']:.3f} ({r['f1_ci'][0]:.3f}-{r['f1_ci'][1]:.3f}) "
                  f"| {r['auc']:.3f} | {r['mcc']:.3f} | {r['mel_recall']:.3f} |")
    (RESULTS / "main_table.md").write_text("\n".join(md) + "\n")
    with open(RESULTS / "per_class.csv", "w") as f:
        f.write("class,method,precision,recall,f1,support\n")
        for name, r in (("baseline", base["test"]), ("cnn", cnn)):
            for c in r["per_class"]:
                f.write(f"{c['cls']},{name},{c['precision']:.4f},{c['recall']:.4f},{c['f1']:.4f},{c['support']}\n")
    with open(RESULTS / "cv_table.csv", "w") as f:
        f.write("model,strategy,macro_f1,macro_f1_sd,balanced_acc,accuracy\n")
        for c in base["cv"]:
            f.write(f"{c['model']},{c['strategy']},{c['f1']:.4f},{c['f1_sd']:.4f},{c['bacc']:.4f},{c['acc']:.4f}\n")
    json.dump({"classes": classes, "counts": np.bincount(y).tolist(), "n_train": len(tr), "n_test": len(te),
               "synthetic_excluded": json.load(open(RESULTS / "dataset_info.json"))["synthetic_skipped"] if (RESULTS / "dataset_info.json").exists() else excluded, "methods": rows, "cv": base["cv"], "funnel": base["funnel"],
               "best_baseline": base["test"]["best"], "history": hist, "confusion": cm.tolist(), "errors": errors,
               "split": "lesion-level" if meta else "image-level"}, open(RESULTS / "metrics.json", "w"), indent=2)
    print("\n".join(md))


def test_images(files):
    paths, y, groups, classes, _, _ = labelled()
    ck = torch.load(RESULTS / "cnn.pt", map_location="cpu", weights_only=True)
    net = make_net(len(classes)); net.load_state_dict(ck["state"])
    for f, q in zip(files, probabilities(net, np.stack([load_cnn(f) for f in files]))):
        true = ck["labels"].get(Path(f).stem, "unknown")
        print(f"{Path(f).name}: predicted {classes[int(q.argmax())]} (p={q.max():.2f}), true {true}, "
              f"{'held-out' if Path(f).stem in set(ck['test']) else 'seen in training / new'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*")
    a = ap.parse_args()
    test_images(a.images) if a.images else main()
