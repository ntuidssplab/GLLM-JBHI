#!/usr/bin/env python3
"""Thin CLI for running the attribution-free Rule 2 evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from independent_ground_truth_scane import (
    BiomarkerSimilarityRule,
    GiStarBuilder,
    OutcomeAssociationRule,
    compute_scane_matrix,
)


def _load_labels(path: Path) -> pd.Series:
    df = pd.read_csv(path, dtype=str)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    if "y" not in df.columns:
        raise ValueError("labels_train must contain a 'y' column")
    series = df["y"].astype(int)
    series.index = series.index.astype(str)
    return series


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run Rule 2 with attribution-free statistics.")
    parser.add_argument("--expr_train", required=True, help="CSV of training expr (patients x genes)")
    parser.add_argument("--expr_test", required=True, help="CSV of test expr (patients x genes)")
    parser.add_argument("--labels_train", required=True, help="CSV with patient_id,y for training set")
    parser.add_argument("--esm_embeddings", required=True, help="CSV of gene embeddings (rows=genes)")
    parser.add_argument("--biomarker_similarity", required=True, help="CSV with columns Gene,b")
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--alpha_fdr", type=float, default=0.05)
    parser.add_argument("--min_effect", type=float, default=0.33)
    parser.add_argument("--out", required=True, help="Output JSON path for {patient: [genes]}")
    args = parser.parse_args(argv)

    expr_train = pd.read_csv(Path(args.expr_train), index_col=0)
    expr_test = pd.read_csv(Path(args.expr_test), index_col=0)
    labels_train = _load_labels(Path(args.labels_train))
    embeddings = pd.read_csv(Path(args.esm_embeddings), index_col=0)
    biomarker_series = (
        pd.read_csv(Path(args.biomarker_similarity))
        .set_index("Gene")["b"]
    )

    U_train = compute_scane_matrix(expr_train, embeddings)
    U_test = compute_scane_matrix(expr_test, embeddings)

    rule1 = BiomarkerSimilarityRule(b_series=biomarker_series, tau=args.tau)
    rule2 = (
        OutcomeAssociationRule(alpha_fdr=args.alpha_fdr, min_effect=args.min_effect)
        .fit(U_train, labels_train)
    )
    builder = GiStarBuilder(rule1, rule2, min_rules=2)
    patient_sets = builder.build_patient_sets(U_test)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as outf:
        json.dump({pid: sorted(genes) for pid, genes in patient_sets.items()}, outf, indent=2)


if __name__ == "__main__":
    main()
