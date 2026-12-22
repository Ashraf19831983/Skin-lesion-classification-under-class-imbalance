"""Handcrafted feature extraction (colour, texture, shape, gradients) and a correlation filter."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin

from prepare_data import preprocess, read

GROUPS = ["Colour moments", "Colour histogram", "GLCM texture", "LBP texture", "Shape / asymmetry", "HOG"]


def extract(path):
    img = cv2.resize(read(path), (64, 64), interpolation=cv2.INTER_AREA)
    img, mask = preprocess(img)
    m = mask > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    moments = []
    for space in (img, hsv, cv2.cvtColor(img, cv2.COLOR_BGR2LAB)):
        for region in (space[m], space[~m]):
            region = region.astype(float) if len(region) else space.reshape(-1, 3).astype(float)
            mu, sd = region.mean(0), region.std(0)
            moments += [*mu, *sd, *np.cbrt(((region - mu) ** 3).mean(0))]
    hist = np.concatenate([cv2.calcHist([hsv], [c], mask, [b], [0, r]).ravel() / max(m.sum(), 1)
                           for c, b, r in ((0, 16, 180), (1, 8, 256), (2, 8, 256))])
    glcm = graycomatrix(gray // 8, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], 32, True, True)
    tex = np.concatenate([graycoprops(glcm, p).mean(1) for p in
                          ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")])
    lbp = np.concatenate([np.histogram(local_binary_pattern(gray, p, r, "uniform"), p + 2, (0, p + 2),
                                       density=True)[0] for p, r in ((8, 1), (16, 2))])
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    area, per = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
    _, _, w, h = cv2.boundingRect(cnt)
    shape = [m.mean(), per ** 2 / (4 * np.pi * area + 1e-6), area / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-6),
             area / (w * h), min(w, h) / max(w, h),
             (m ^ m[:, ::-1]).sum() / m.sum(), (m ^ m[::-1]).sum() / m.sum()]
    edges = hog(gray, 8, (16, 16), (2, 2))
    parts = [moments, hist, tex, lbp, shape, edges]
    return np.concatenate(parts).astype(np.float32), [len(p) for p in parts]


class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        c = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep = []
        for j in range(c.shape[1]):
            if not keep or c[j, keep].max() < self.threshold:
                keep.append(j)
        self.keep_ = np.array(keep)
        return self

    def transform(self, X):
        return X[:, self.keep_]
