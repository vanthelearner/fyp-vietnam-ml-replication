from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def dm_test(
    e1: pd.Series | np.ndarray,
    e2: pd.Series | np.ndarray,
    *,
    alternative: str = "two_sided",
    h: int = 1,
    power: int = 2,
) -> tuple[float, float]:
    err_1 = np.asarray(pd.Series(e1).dropna(), dtype=float)
    err_2 = np.asarray(pd.Series(e2).dropna(), dtype=float)
    if len(err_1) != len(err_2):
        raise ValueError("e1 and e2 must have the same length after dropping missing values.")
    n_obs = len(err_1)
    if n_obs < 3:
        return np.nan, np.nan

    d = np.abs(err_1) ** power - np.abs(err_2) ** power
    d_bar = float(np.mean(d))
    gamma_0 = float(np.var(d, ddof=1))
    variance = gamma_0
    if h > 1:
        for lag in range(1, h):
            cov = np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]
            variance += 2.0 * cov
    variance = variance / n_obs
    if variance <= 0:
        return np.nan, np.nan

    dm_stat = d_bar / np.sqrt(variance)
    harvey_adj = np.sqrt((n_obs + 1 - 2 * h + (h * (h - 1) / n_obs)) / n_obs)
    dm_stat = harvey_adj * dm_stat

    if alternative == "two_sided":
        p_value = 2.0 * (1.0 - student_t.cdf(np.abs(dm_stat), df=n_obs - 1))
    elif alternative == "less":
        p_value = student_t.cdf(dm_stat, df=n_obs - 1)
    elif alternative == "greater":
        p_value = 1.0 - student_t.cdf(dm_stat, df=n_obs - 1)
    else:
        raise ValueError("alternative must be 'two_sided', 'less', or 'greater'")
    return float(dm_stat), float(p_value)


def run_pairwise_dm_tests(model_predictions: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    model_names = list(model_predictions.keys())
    stat_matrix = pd.DataFrame(index=model_names, columns=model_names, dtype=float)
    pvalue_matrix = pd.DataFrame(index=model_names, columns=model_names, dtype=float)
    common_rows = pd.DataFrame(index=model_names, columns=model_names, dtype=float)
    display_matrix = pd.DataFrame(index=model_names, columns=model_names, dtype=object)

    join_cols = ["id", "eom", "target_month", "actual"]
    for row_model in model_names:
        for col_model in model_names:
            left = model_predictions[row_model][join_cols + ["prediction"]].rename(columns={"prediction": "pred_left"})
            right = model_predictions[col_model][join_cols + ["prediction"]].rename(columns={"prediction": "pred_right"})
            merged = left.merge(right, on=join_cols, how="inner")
            common_rows.loc[row_model, col_model] = float(len(merged))
            if row_model == col_model:
                stat_matrix.loc[row_model, col_model] = 0.0
                pvalue_matrix.loc[row_model, col_model] = 1.0
                display_matrix.loc[row_model, col_model] = "0"
                continue
            if merged.empty:
                stat_matrix.loc[row_model, col_model] = np.nan
                pvalue_matrix.loc[row_model, col_model] = np.nan
                display_matrix.loc[row_model, col_model] = ""
                continue

            err_left = merged["actual"] - merged["pred_left"]
            err_right = merged["actual"] - merged["pred_right"]
            if np.allclose(err_left, err_right):
                stat = 0.0
                p_value = 1.0
            else:
                stat, p_value = dm_test(err_left, err_right, alternative="two_sided", h=1, power=2)
            stat_matrix.loc[row_model, col_model] = stat
            pvalue_matrix.loc[row_model, col_model] = p_value
            stars = ""
            if pd.notna(p_value):
                if p_value <= 0.01:
                    stars = "*"
                elif p_value <= 0.05:
                    stars = "**"
                elif p_value <= 0.10:
                    stars = "***"
            display_matrix.loc[row_model, col_model] = "" if pd.isna(stat) else f"{stat:.3f}{stars}"

    return {
        "dm_statistic": stat_matrix.reset_index(names="row_model"),
        "dm_pvalue": pvalue_matrix.reset_index(names="row_model"),
        "dm_display": display_matrix.reset_index(names="row_model"),
        "common_rows": common_rows.reset_index(names="row_model"),
    }
