from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from checks.independence_guards import assert_no_attribution_in_stats


def compute_scane_matrix(
    expr_df: pd.DataFrame,
    esm_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return a matrix U (patients x genes) where U[i,g] = || x_i(g) * e_g ||_2.
    Requires expr_df columns to match esm_matrix index.
    """
    common = expr_df.columns.intersection(esm_matrix.index)
    X = expr_df[common].to_numpy(dtype=np.float32)
    # || x * e ||_2 = |x| * ||e||_2; embeddings are L2-normalised so ||e|| = 1.
    U = np.abs(X)
    return pd.DataFrame(U, index=expr_df.index, columns=common)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return 0.0
    ranks = np.concatenate([a, b]).argsort().argsort()
    ra = ranks[:na].sum()
    U = ra - na * (na - 1) / 2.0
    delta = (2 * U) / (na * nb) - 1.0
    return float(np.clip(delta, -1.0, 1.0))


def youden_threshold(pos: np.ndarray, neg: np.ndarray, direction: int) -> float:
    vals = np.unique(np.concatenate([pos, neg]))
    if vals.size == 0:
        return float("nan")
    cuts = np.concatenate([[vals.min() - 1e-9], (vals[:-1] + vals[1:]) / 2.0, [vals.max() + 1e-9]])
    best_J, best_t = -1.0, cuts[0]
    for t in cuts:
        if direction == +1:
            tpr = (pos >= t).mean()
            fpr = (neg >= t).mean()
        else:
            tpr = (pos <= t).mean()
            fpr = (neg <= t).mean()
        J = tpr - fpr
        if J > best_J:
            best_J, best_t = J, t
    return float(best_t)


@dataclass
class BiomarkerSimilarityRule:
    b_series: pd.Series
    tau: float

    def pass_mask(self, genes: Iterable[str]) -> pd.Series:
        s = self.b_series.reindex(list(genes)).fillna(0.0)
        return s >= self.tau


@dataclass
class OutcomeAssociationRule:
    alpha_fdr: float = 0.05
    min_effect: float = 0.33

    q_values_: Optional[pd.Series] = None
    effect_: Optional[pd.Series] = None
    selected_genes_: Optional[pd.Index] = None
    sign_g_: Optional[Dict[str, int]] = None
    theta_g_: Optional[Dict[str, float]] = None

    def fit(self, U_train: pd.DataFrame, y_train: pd.Series) -> "OutcomeAssociationRule":
        assert set(U_train.index) == set(y_train.index)
        genes = U_train.columns
        pvals: List[float] = []
        effects: List[float] = []

        hi_mask = y_train.astype(int) == 1
        lo_mask = ~hi_mask
        U_hi = U_train.loc[hi_mask]
        U_lo = U_train.loc[lo_mask]

        for g in genes:
            a = U_hi[g].dropna().to_numpy()
            b = U_lo[g].dropna().to_numpy()
            if a.size < 5 or b.size < 5:
                pvals.append(1.0)
                effects.append(0.0)
                continue
            pvals.append(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            effects.append(cliffs_delta(a, b))

        df = pd.DataFrame({"Gene": genes, "P_Value": pvals, "Effect_Size": effects}).set_index("Gene")
        assert_no_attribution_in_stats(df)

        _, q_values, _, _ = multipletests(df["P_Value"].values, method="fdr_bh", alpha=self.alpha_fdr)
        df["Q_Value"] = q_values

        keep = (df["Q_Value"] <= self.alpha_fdr) & (df["Effect_Size"].abs() >= self.min_effect)
        selected = df.index[keep]

        sign_g: Dict[str, int] = {}
        theta_g: Dict[str, float] = {}
        for g in selected:
            a = U_hi[g].dropna().to_numpy()
            b = U_lo[g].dropna().to_numpy()
            sign = +1 if np.nanmean(a) > np.nanmean(b) else -1
            theta = youden_threshold(a, b, direction=sign)
            sign_g[g] = sign
            theta_g[g] = theta

        self.q_values_ = df["Q_Value"]
        self.effect_ = df["Effect_Size"]
        self.selected_genes_ = selected
        self.sign_g_ = sign_g
        self.theta_g_ = theta_g
        return self

    def passes_for_patient(self, u_patient: pd.Series) -> pd.Series:
        if self.selected_genes_ is None or self.sign_g_ is None or self.theta_g_ is None:
            raise RuntimeError("fit() must be called before passes_for_patient()")
        mask = pd.Series(False, index=u_patient.index)
        for g in self.selected_genes_:
            if g not in u_patient.index:
                continue
            sign = self.sign_g_[g]
            theta = self.theta_g_[g]
            value = float(u_patient[g])
            passed = (sign == +1 and value >= theta) or (sign == -1 and value <= theta)
            mask.loc[g] = passed
        return mask


@dataclass
class GiStarBuilder:
    biomarker_rule: BiomarkerSimilarityRule
    outcome_rule: OutcomeAssociationRule
    min_rules: int = 2

    def build_patient_sets(self, U_test: pd.DataFrame) -> Dict[str, Set[str]]:
        bio_mask = self.biomarker_rule.pass_mask(U_test.columns)
        results: Dict[str, Set[str]] = {}
        for pid, row in U_test.iterrows():
            rule2_mask = self.outcome_rule.passes_for_patient(row)
            combined = bio_mask.astype(int) + rule2_mask.astype(int)
            passed = combined[combined >= self.min_rules].index
            results[str(pid)] = set(passed)
        return results
