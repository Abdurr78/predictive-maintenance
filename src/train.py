"""Train and compare models. Machines are split so test machines are unseen."""
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED


def split_by_machine(df):
    train = df[df.machine_id < 60]
    val = df[(df.machine_id >= 60) & (df.machine_id < 80)]
    test = df[df.machine_id >= 80]
    return train, val, test


def train_models(train, cols):
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                   class_weight="balanced", random_state=SEED)),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_depth=3, random_state=SEED),
    }
    for model in models.values():
        model.fit(train[cols], train.label)

    # anomaly detector: learns only what healthy machines look like
    iso = make_pipeline(SimpleImputer(), IsolationForest(random_state=SEED))
    iso.fit(train.loc[train.label == 0, cols])
    models["isolation_forest"] = iso
    return models


def risk_score(name, model, X):
    if name == "isolation_forest":
        return -model.score_samples(X)
    return model.predict_proba(X)[:, 1]
