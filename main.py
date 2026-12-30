"""Run the whole project: python main.py"""
from pathlib import Path

import pandas as pd

from src.data_generation import generate_data
from src.evaluate import best_threshold, cost, metrics, top_features
from src.features import build_features, feature_columns
from src.train import risk_score, split_by_machine, train_models


def main():
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    raw = generate_data()
    raw.to_csv("data/sensor_data.csv", index=False)
    print(f"Rows: {len(raw):,} | at-risk rate: {raw.label.mean():.1%}")

    df = build_features(raw)
    cols = feature_columns(df)
    train, val, test = split_by_machine(df)
    models = train_models(train, cols)

    results, val_pr = {}, {}
    for name, model in models.items():
        val_scores = risk_score(name, model, val[cols])
        threshold = best_threshold(val.label, val_scores)
        val_pr[name] = metrics(val.label, val_scores, threshold)["pr_auc"]
        results[name] = metrics(test.label, risk_score(name, model, test[cols]),
                                threshold)

    table = pd.DataFrame(results).T
    table.to_csv("results/metrics.csv")
    print("\nTest results (unseen machines):\n", table.round(3))

    best = max(val_pr, key=val_pr.get)  # chosen on validation, not test
    print(f"\nSelected model: {best}")
    print(f"Cost with no model: {cost(test.label, test.label * 0)}")
    print(f"Cost if always alerting: {cost(test.label, test.label * 0 + 1)}")

    importance = top_features(models[best], test[cols], test.label)
    importance.to_csv("results/feature_importance.csv")
    print("\nTop features:\n", importance.round(3))


if __name__ == "__main__":
    main()
