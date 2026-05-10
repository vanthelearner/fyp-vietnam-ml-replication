# Input Data Dictionary

This file documents the expected schema for the restricted input files. The public repository does not include the raw or processed stock-level data.

## `data/raw/ml_ready/Vietnam_ML_Master.csv`

Expected shape in the final run: 116,600 rows and 65 columns.

Core identifiers and returns:

```text
date, ticker, target_return_1m, ret
```

Price, volume, liquidity, and market-cap fields:

```text
px_last, px_open, px_high, px_low, day_to_day_tot_return_gross_dvds,
eqy_sh_out, px_volume, cur_mkt_cap, px_bid, px_mid, px_ask,
average_bid_ask_spread, average_bid_ask_spread_%,
time_wavg_bid_ask_spread, time_wavg_bid_ask_spread_pct,
vwap_bid_vol_percentage, vwap_ask_vol_percentage
```

Technical and risk fields:

```text
rsi_3d, rsi_9d, rsi_14d, rsi_30d, volatility_30d,
beta_adj_overridable, volatility_90d, rel_shr_px_momentum
```

Accounting and valuation fields:

```text
revenue_per_sh, book_val_per_sh, is_eps, px_to_book_ratio,
average_price_to_book_ratio, pe_ratio, px_to_sales_ratio,
bs_tot_cap, total_equity, tot_common_eqy, bs_tot_asset,
eqy_dps, age
```

Constructed predictor fields:

```text
mom1m, mom12m, chmom, mom36m, retvol, turn, sd_turn, mvel1,
dolvol, beta, betasq, ep, sp
```

Sector dummy fields:

```text
sector_Basic Materials, sector_Communications, sector_Consumer, Cyclical,
sector_Consumer, Non-cyclical, sector_Diversified, sector_Energy,
sector_Financial, sector_Industrial, sector_Technology, sector_Utilities
```

## `data/reference/risk_free.csv`

Expected shape in the final run: 4,996 rows and 2 columns.

```text
observation_date,VN_1Y_BOND
```

## `data/reference/vnm_all_factors_monthly_vw_cap.csv`

Expected shape in the final run: 21,267 rows and 9 columns.

```text
location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret
```

## Processed Panel

The preparation step writes:

```text
data/processed/vietnam/macro_2008_2024_vn1y/prepared_panel.csv
```

In this path name, `vn1y` denotes the Vietnam one-year risk-free-rate specification.

Expected final shape: 99,585 rows and 87 columns. Important added fields include:

```text
eom, rf_1m, ret_exc, ret_lead1m_raw, ret_exc_lead1m_raw,
target_month, log_mkt_cap, book_to_market, portfolio_weight,
target, id, actual_raw, actual_excess_raw, benchmark_prediction,
macro_be_me
```
