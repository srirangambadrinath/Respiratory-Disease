from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize


@dataclass
class EvalResults:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray
    auc: float
    fpr: Dict[int, np.ndarray]
    tpr: Dict[int, np.ndarray]
    n_classes: int


def evaluate_multiclass(
    model: Pipeline, X_test: np.ndarray, y_test: np.ndarray, classes: List[int]
) -> EvalResults:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    # ROC / AUC (One-vs-Rest)
    # Binarize labels
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)
    
    fpr = {}
    tpr = {}
    
    if n_classes == 2:
        # Binary case handling if needed, but safe to treat generically
        # If binary, y_prob might be (n_samples, 2)
        if y_test_bin.shape[1] == 1:
             y_test_bin = np.hstack([1 - y_test_bin, y_test_bin])
        
        auc_score = roc_auc_score(y_test, y_prob[:, 1], multi_class="ovr")
        
        # Calculate curve for positive class
        f, t, _ = roc_curve(y_test, y_prob[:, 1], pos_label=classes[1])
        fpr[0], tpr[0] = f, t # Map to generic index for consistency
    else:
        auc_score = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
        for i in range(n_classes):
             f, t, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
             fpr[i] = f
             tpr[i] = t
             
    return EvalResults(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        confusion=cm,
        auc=auc_score,
        fpr=fpr,
        tpr=tpr,
        n_classes=n_classes,
    )
