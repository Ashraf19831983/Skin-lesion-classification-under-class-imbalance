"""Classifiers with imbalance strategies (scikit-learn) and the ResNet18 transfer-learning CNN."""
import cv2
import numpy as np
import torch
import torchvision
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CorrelationFilter
from prepare_data import SEED, read

SIZE, EPOCHS = 96, 12
WEIGHTS = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
           "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def build(model, strategy, y, k):
    steps = [("var", VarianceThreshold(1e-8)), ("corr", CorrelationFilter()),
             ("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=k))]
    if strategy == "Hybrid resampling":  # resampling acts on training folds only
        counts = np.bincount(y)
        target = int(np.sort(counts)[-2])
        steps += [("under", RandomUnderSampler(sampling_strategy={int(counts.argmax()): min(2 * target, counts.max())},
                                               random_state=SEED)),
                  ("smote", SMOTE(sampling_strategy={i: max(int(c), target) for i, c in enumerate(counts)
                                                     if i != counts.argmax()}, random_state=SEED))]
    w = "balanced" if strategy == "Class weighting" else None
    clf = {"Logistic regression": LogisticRegression(max_iter=2000, C=0.1, class_weight=w),
           "SVM (RBF)": SVC(C=5, gamma="scale", class_weight=w, cache_size=500),
           "Random forest": RandomForestClassifier(200, min_samples_leaf=2, class_weight=w,
                                                   n_jobs=-1, random_state=SEED)}[model]
    return Pipeline(steps + [("clf", clf)])


def load_cnn(path):
    return cv2.cvtColor(cv2.resize(read(path), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


def to_tensor(batch):
    return torch.from_numpy(((batch / 255.0 - MEAN) / STD).astype(np.float32)).permute(0, 3, 1, 2)


def probabilities(m, X):  # test-time augmentation over the four flips
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = to_tensor(X[i:i + 64])
            out.append(sum(torch.softmax(m(v), 1) for v in (x, x.flip(2), x.flip(3), x.flip(2, 3))) / 4)
    return torch.cat(out).numpy()


def make_net(n_classes):
    return torchvision.models.resnet18(num_classes=n_classes)
