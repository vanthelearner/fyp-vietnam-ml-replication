from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Every sector dummy produced by the dissertation merge notebook starts with this prefix.
SECTOR_PREFIX = "sector_"

# The raw bundle keeps the dissertation ML-ready CSV files under this suffix.
RAW_PANEL_SUFFIX = "_ML_Master.csv"

# The three characteristics used by the OLS-3 benchmark.
OLS3_FEATURES = ("log_mkt_cap", "book_to_market", "mom1m")

# These are the dissertation columns we treat as candidate stock characteristics.
# The prepared panel derives the final model matrix from this dictionary.
CONTINUOUS_FEATURE_SPECS = {
    "log_mkt_cap": {
        "source": "cur_mkt_cap",
        "transform": "log_positive",
        "description": "Log of current market capitalisation at the formation month.",
    },
    "book_to_market": {
        "source": "px_to_book_ratio",
        "transform": "positive_inverse",
        "description": "Book-to-market built as 1 / price-to-book.",
    },
    "mom1m": {
        "source": "mom1m",
        "transform": "identity",
        "description": "One-month momentum.",
    },
    "mom12m": {
        "source": "mom12m",
        "transform": "identity",
        "description": "Twelve-month momentum.",
    },
    "chmom": {
        "source": "chmom",
        "transform": "identity",
        "description": "Change in momentum.",
    },
    "mom36m": {
        "source": "mom36m",
        "transform": "identity",
        "description": "Thirty-six-month momentum.",
    },
    "retvol": {
        "source": "retvol",
        "transform": "identity",
        "description": "Return volatility.",
    },
    "turn": {
        "source": "turn",
        "transform": "identity",
        "description": "Turnover.",
    },
    "sd_turn": {
        "source": "sd_turn",
        "transform": "identity",
        "description": "Turnover volatility.",
    },
    "dolvol": {
        "source": "dolvol",
        "transform": "identity",
        "description": "Dollar volume proxy from the dissertation data.",
    },
    "beta": {
        "source": "beta",
        "transform": "identity",
        "description": "Market beta.",
    },
    "betasq": {
        "source": "betasq",
        "transform": "identity",
        "description": "Squared beta.",
    },
    "ep": {
        "source": "ep",
        "transform": "identity",
        "description": "Earnings-to-price ratio.",
    },
    "sp": {
        "source": "sp",
        "transform": "identity",
        "description": "Sales-to-price ratio.",
    },
    "age": {
        "source": "age",
        "transform": "identity",
        "description": "Firm age from the repaired merge output.",
    },
}


@dataclass(slots=True)
class PrepareConfig:
    id_col: str = "ticker"
    date_col: str = "date"
    ret_col: str = "ret"
    raw_target_col: str = "target_return_1m"
    rf_date_col: str = "observation_date"
    rf_value_col: str = "VN_1Y_BOND"
    target_col: str = "target"
    target_raw_col: str = "ret_lead1m_raw"
    target_excess_col: str = "ret_exc_lead1m_raw"
    rf_month_col: str = "rf_1m"
    min_feature_coverage: float = 0.75
    winsor_limits: tuple[float, float] = (0.01, 0.99)
    candidate_features: tuple[str, ...] = tuple(CONTINUOUS_FEATURE_SPECS.keys())
    include_sector_dummies: bool = True
    drop_reference_sector: bool = True
    weight_col: str = "cur_mkt_cap"
    trading_days_per_year: int = 252


@dataclass(slots=True)
class SplitConfig:
    train_months: int = 60
    val_months: int = 24
    test_months: int = 12
    step_months: int = 12


@dataclass(slots=True)
class HuberConfig:
    max_iter: int = 1000
    epsilon: float = 1.35


@dataclass(slots=True)
class MacroConfig:
    factor_filename: str = "vnm_all_factors_monthly_vw_cap.csv"
    selected_factors: tuple[str, ...] = (
        "be_me",
        "bev_mev",
        "ocf_at_chg1",
        "qmj_prof",
        "qmj_safety",
        "beta_dimson_21d",
        "rvol_21d",
        "zero_trades_21d",
    )
    sample_start: str = "2008-01-31"
    sample_end: str = "2024-12-31"
    factor_prefix: str = "macro_"
    require_complete_macro_rows: bool = True
    scale_macro_with_train_window: bool = True
    run_group: str = "macro_2008_2024_vn1y"


@dataclass(slots=True)
class ElasticNetConfig:
    alpha_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(float(x) for x in np.linspace(0.00001, 0.004, 20))
    )
    l1_ratio: float = 0.50
    max_iter: int = 10000
    selection: str = "cyclic"
    random_state: int = 42


@dataclass(slots=True)
class PLSConfig:
    component_grid: tuple[int, ...] = field(default_factory=lambda: tuple(range(1, 20)))


@dataclass(slots=True)
class PCRConfig:
    component_grid: tuple[int, ...] = (1, 2, 3, 5, 7, 9, 11, 15, 17, 22, 25, 29, 33, 40, 45, 49)


@dataclass(slots=True)
class GBRTConfig:
    depth_grid: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    n_estimators_grid: tuple[int, ...] = (100,)
    learning_rate_grid: tuple[float, ...] = (0.01, 0.10)
    max_features_grid: tuple[str, ...] = ("sqrt",)
    min_samples_split_grid: tuple[int, ...] = (5000, 8000, 10000)
    min_samples_leaf_grid: tuple[int, ...] = (50, 100, 200)
    huber_delta: float = 1.35
    random_state: int = 42


@dataclass(slots=True)
class RandomForestConfig:
    depth_grid: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    max_features_grid: tuple[int, ...] = (3, 6, 12, 24, 46, 49)
    n_estimators: int = 100
    bootstrap: bool = True
    random_state: int = 42
    n_jobs: int = -1


@dataclass(slots=True)
class NeuralNetConfig:
    hidden_layers: tuple[int, ...] = (32,)
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 4096
    patience: int = 5
    random_state: int = 42
    verbose: int = 0


@dataclass(slots=True)
class PortfolioConfig:
    n_buckets: int = 10
    long_bucket: int = 10
    short_bucket: int = 1
    annualisation: int = 12
