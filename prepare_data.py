"""Dataset discovery, labelling, hold-out split and image pre-processing."""
import csv, os
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
EXT = (".jpg", ".jpeg", ".png")


def read(path):  # works with non-ASCII Windows paths, unlike cv2.imread
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def find_images(root):
    items, synthetic = [], 0
    for folder, _, files in os.walk(root):
        d = Path(folder)
        images = [f for f in files if f.lower().endswith(EXT)]
        if d.name.lower() in ("augmented", "denoised", "normalized"):
            synthetic += len(images)
            continue
        cls = (d.parent.name if d.name.lower() == "real" else d.name).upper()
        if cls in CLASSES:
            items += [(cls, d / f) for f in images]
    return items, synthetic


def labelled(source=RAW):
    items, excluded = find_images(source)
    if not items:
        raise SystemExit("No images in data/raw. Run data/download_data.py first.")
    items.sort(key=lambda t: (t[0], t[1].name))
    classes = sorted({c for c, _ in items})
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    paths = [p for _, p in items]
    y = np.array([classes.index(c) for c, _ in items])
    src = Path(source)
    meta = next((f for f in (src / "HAM10000_metadata.csv", src / "processed_images" / "HAM10000_metadata.csv",
                             src.parent / "HAM10000_metadata.csv") if f.exists()), None)
    groups = None
    if meta:
        lesion = {r["image_id"]: r["lesion_id"] for r in csv.DictReader(open(meta))}
        groups = np.array([lesion.get(p.stem, p.stem) for p in paths])
    return paths, y, groups, classes, excluded, meta


def split(n, yy, gg):
    cv = StratifiedGroupKFold if gg is not None else StratifiedKFold
    return list(cv(n, shuffle=True, random_state=SEED).split(yy, yy, gg))


def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    hair = cv2.threshold(hat, 15, 255, cv2.THRESH_BINARY)[1]            # DullRazor hair mask
    clean = cv2.medianBlur(cv2.inpaint(img, hair, 3, cv2.INPAINT_TELEA), 3)
    f = clean.astype(np.float32)                                        # Shades-of-Gray constancy
    illum = np.power(np.power(f, 6).mean((0, 1)), 1 / 6)
    norm = np.clip(f * (illum.mean() / (illum + 1e-6)), 0, 255).astype(np.uint8)
    light = cv2.GaussianBlur(cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)[:, :, 0], (5, 5), 0)
    mask = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    if n > 1:  # keep the large component closest to the image centre (ignores dark corners)
        centre = np.array(img.shape[1::-1]) / 2
        i = max(range(1, n), key=lambda k: st[k, 4] / (1 + np.linalg.norm(cen[k] - centre) / 8) ** 2)
        mask = np.uint8(lab == i) * 255
    if not 0.02 < (mask > 0).mean() < 0.95:
        mask = np.zeros_like(gray)
        cv2.circle(mask, (img.shape[1] // 2, img.shape[0] // 2), img.shape[0] // 3, 255, -1)
    return norm, mask


if __name__ == "__main__":  # python src/prepare_data.py : class counts and the 80/20 hold-out
    paths, y, groups, classes, excluded, meta = labelled()
    tr, te = split(5, y, groups)[0]
    print(f"{len(y)} images, split: {'lesion-level' if meta else 'image-level'} (seed {SEED})")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "data_summary.csv", "w") as f:
        f.write("class,total,train,test\n")
        for i, c in enumerate(classes):
            row = (c, int((y == i).sum()), int((y[tr] == i).sum()), int((y[te] == i).sum()))
            f.write("%s,%d,%d,%d\n" % row)
            print("%-6s total %5d  train %5d  test %4d" % row)
