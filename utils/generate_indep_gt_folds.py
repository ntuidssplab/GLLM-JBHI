#!/usr/bin/env python3
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

RISK_CSV = Path("Data/explainer_data/tcga_overall_survival.csv")  # adjust if you renamed it
OUT_PATH = Path("Data/explainer_data/folds.json")
N_SPLITS = 5
SEED = 42

def main() -> None:
    risk_df = pd.read_csv(RISK_CSV, index_col=0)
    if risk_df.shape[1] != 1:
        raise ValueError("risk CSV must contain exactly one target column")
    labels = risk_df.iloc[:, 0]
    patient_ids = labels.index.astype(str).to_numpy()

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(patient_ids, labels)):
        train_ids = patient_ids[train_idx].tolist()
        test_ids = patient_ids[test_idx].tolist()
        folds.append({"train": train_ids, "test": test_ids})
        print(f"Fold {fold_idx}: {len(train_ids)} train / {len(test_ids)} test")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(folds, f, indent=2)

    print(f"Wrote {OUT_PATH} with {len(folds)} folds")

if __name__ == "__main__":
    main()
