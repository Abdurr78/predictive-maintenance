# Predictive Maintenance on Simulated Sensor Data

Predicts whether a machine will fail within the next 7 days.

**Data:** synthetic, 10,000 daily records from 100 simulated machines (11.8% at-risk).

## Run
    pip install -r requirements.txt
    python main.py

## Structure
    main.py                  runs everything
    src/config.py            settings
    src/data_generation.py   sensor simulation and labels
    src/features.py          rolling features (past data only)
    src/train.py             machine-level split and 4 models
    src/evaluate.py          metrics, threshold, feature importance

## Method
- 60 machines train, 20 validation, 20 test (no machine appears in two sets).
- Threshold and model are chosen on validation. A missed at-risk day costs 10x a false alarm (assumed).

## Results (random forest, test set)
PR-AUC 0.66, recall 77%, precision 56%. Recall and precision are per machine-day.

## Limitations
Results come from simulated data and do not show real-world performance.
