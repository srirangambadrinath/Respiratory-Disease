from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline
    best_score: float


def build_pipelines() -> Dict[str, Pipeline]:
    scaler = StandardScaler()
    models = {
        "rf": RandomForestClassifier(),
        "svm": SVC(probability=True),
        "gb": GradientBoostingClassifier(),
    }
    pipelines: Dict[str, Pipeline] = {}
    for name, clf in models.items():
        pipelines[name] = Pipeline([
            ("scaler", scaler),
            ("clf", clf),
        ])
    return pipelines


def get_param_grids() -> Dict[str, Dict[str, list]]:
    return {
        "rf": {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 10, 20],
        },
        "svm": {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", "auto"],
            "clf__kernel": ["rbf"],
        },
        "gb": {
            "clf__n_estimators": [200, 400],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3],
        },
    }


def train_models(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, TrainedModel]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pipes = build_pipelines()
    grids = get_param_grids()

    trained: Dict[str, TrainedModel] = {}
    for name, pipe in pipes.items():
        grid = grids[name]
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X, y)
        best_pipe = gs.best_estimator_
        best_score = float(gs.best_score_)
        trained[name] = TrainedModel(name=name, pipeline=best_pipe, best_score=best_score)
    return trained


def select_best(trained: Dict[str, TrainedModel]) -> TrainedModel:
    return max(trained.values(), key=lambda tm: tm.best_score)
