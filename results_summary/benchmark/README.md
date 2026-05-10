# VN30-style benchmark construction

This folder contains the aggregate VN30-style local market benchmark evidence used in the dissertation.

## Main files

- `benchmark_summary.csv`: benchmark performance summary.
- `model_strategy_summary.csv`: copied model strategy summaries for comparison.
- `combined_curve_data.csv`: monthly cumulative benchmark and model curves in one format for later figures.
- `benchmark_curve_data.csv`: monthly VN30-style benchmark curve data.
- `benchmark_vs_model_snapshot.csv`: compact comparison table between the VN30-style benchmark and selected model portfolios.

## VN30 proxy rules

The benchmark is a VN30-style local market proxy constructed from the study's Vietnam stock universe. It selects the top 30 stocks by `cur_mkt_cap` at each six-month rebalance formation date.
The first portfolio month follows the formation date, matching the model prediction window.
Formation weights are value weights based on market capitalization and are renormalized if a selected holding has no return in a later holding month.

The eligibility screen requires positive market capitalization, a valid one-month-ahead return, at least 4
monthly observations in the previous 8 calendar months, and at least 2
non-zero realized monthly returns over that same lookback window. This avoids including stale or pre-listing placeholder rows as index constituents.
