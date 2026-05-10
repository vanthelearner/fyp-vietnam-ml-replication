from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from urllib.request import Request, urlopen


SCRIPT_PATH = Path(__file__).resolve()
MODELS_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_PANEL_PATH = MODELS_ROOT / "data/processed/vietnam/macro_2008_2024_vn1y/prepared_panel.csv"
DEFAULT_OUTPUT_BASE = MODELS_ROOT / "outputs/vietnam/macro_2008_2024_vn1y"
DEFAULT_OUTPUT_DIR = MODELS_ROOT / "outputs/benchmarks/vn30_sp500_2016_2024"
DEFAULT_SP500_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct VN30-style and S&P 500 benchmark series.")
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_OUTPUT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sp500-csv", type=Path, default=None)
    parser.add_argument("--sp500-url", default=DEFAULT_SP500_URL)
    parser.add_argument("--no-sp500-download", action="store_true")
    parser.add_argument("--rebalance-months", type=int, default=6)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--lookback-months", type=int, default=8)
    parser.add_argument("--min-history-obs", type=int, default=4)
    parser.add_argument("--min-nonzero-ret", type=int, default=2)
    return parser.parse_args()


def to_float(value: str | None) -> float | None:
    if value is None or value == "" or value == ".":
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    if math.isnan(out):
        return None
    return out


def month_ordinal(value: str) -> int:
    d = datetime.strptime(value, "%Y-%m-%d")
    return d.year * 12 + d.month


def mean(values: list[float | None]) -> float | None:
    clean = [x for x in values if x is not None]
    return sum(clean) / len(clean) if clean else None


def sample_stdev(values: list[float | None]) -> float | None:
    clean = [x for x in values if x is not None]
    if len(clean) < 2:
        return None
    m = sum(clean) / len(clean)
    return math.sqrt(sum((x - m) ** 2 for x in clean) / (len(clean) - 1))


def annualized_sharpe(mean_return: float | None, monthly_vol: float | None) -> float | None:
    if mean_return is None or monthly_vol is None or monthly_vol <= 0:
        return None
    return mean_return / monthly_vol * math.sqrt(12)


def cumulative_return(values: list[float | None]) -> float | None:
    clean = [x for x in values if x is not None]
    if not clean:
        return None
    out = 1.0
    for value in clean:
        out *= 1.0 + value
    return out - 1.0


def cumulative_path(values: list[float | None]) -> list[float | None]:
    out = []
    level = 1.0
    for value in values:
        if value is None:
            out.append(None)
            continue
        level *= 1.0 + value
        out.append(level - 1.0)
    return out


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fieldnames})


def get_test_months(model_output: Path) -> list[str]:
    strategy_path = model_output / "gbrt_baseline/strategy_monthly.csv"
    rows = load_csv(strategy_path)
    months = sorted({row["portfolio_month"] for row in rows if row["strategy"] == "long_short_top_minus_bottom"})
    if not months:
        raise RuntimeError(f"No test months found in {strategy_path}")
    return months


def index_panel(rows: list[dict[str, str]], test_months: set[str]) -> tuple[dict[str, list[dict[str, str]]], dict[str, dict[str, dict[str, str]]], dict[str, str]]:
    rows_by_date: dict[str, list[dict[str, str]]] = defaultdict(list)
    rows_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    rows_by_target_id: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    formation_date_by_target: dict[str, str] = {}

    for row in rows:
        rows_by_date[row["date"]].append(row)
        rows_by_id[row["id"]].append(row)
        if row["target_month"] in test_months:
            rows_by_target_id[row["target_month"]][row["id"]] = row
            formation_date_by_target[row["target_month"]] = row["date"]

    for id_rows in rows_by_id.values():
        id_rows.sort(key=lambda r: r["date"])

    return rows_by_date, rows_by_target_id, formation_date_by_target


def is_eligible_for_rebalance(
    row: dict[str, str],
    rows_by_id: dict[str, list[dict[str, str]]],
    *,
    lookback_months: int,
    min_history_obs: int,
    min_nonzero_ret: int,
) -> bool:
    market_cap = to_float(row.get("cur_mkt_cap"))
    next_return = to_float(row.get("target_return_1m"))
    if market_cap is None or market_cap <= 0 or next_return is None:
        return False

    current_month = month_ordinal(row["date"])
    oldest_month = current_month - lookback_months + 1
    recent_rows = [
        hist
        for hist in rows_by_id[row["id"]]
        if oldest_month <= month_ordinal(hist["date"]) <= current_month
    ]
    nonzero_returns = [
        hist
        for hist in recent_rows
        if (to_float(hist.get("ret")) is not None and abs(to_float(hist.get("ret")) or 0.0) > 1e-10)
    ]
    return len(recent_rows) >= min_history_obs and len(nonzero_returns) >= min_nonzero_ret


def build_vn30_proxy(
    *,
    panel_rows: list[dict[str, str]],
    test_months: list[str],
    rebalance_months: int,
    top_n: int,
    lookback_months: int,
    min_history_obs: int,
    min_nonzero_ret: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    rows_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in panel_rows:
        rows_by_id[row["id"]].append(row)
    for id_rows in rows_by_id.values():
        id_rows.sort(key=lambda r: r["date"])

    rows_by_date, rows_by_target_id, formation_date_by_target = index_panel(panel_rows, set(test_months))

    monthly_rows: list[dict[str, object]] = []
    membership_rows: list[dict[str, object]] = []
    rebalance_rows: list[dict[str, object]] = []
    current_holdings: list[tuple[str, float]] = []
    current_weights: dict[str, float] = {}
    current_rebalance_date = ""

    for month_index, portfolio_month in enumerate(test_months):
        if month_index % rebalance_months == 0:
            current_rebalance_date = formation_date_by_target[portfolio_month]
            candidates = []
            eligible_count = 0
            for row in rows_by_date[current_rebalance_date]:
                if is_eligible_for_rebalance(
                    row,
                    rows_by_id,
                    lookback_months=lookback_months,
                    min_history_obs=min_history_obs,
                    min_nonzero_ret=min_nonzero_ret,
                ):
                    eligible_count += 1
                    candidates.append((row["id"], to_float(row.get("cur_mkt_cap")) or 0.0, row))
            candidates.sort(key=lambda item: item[1], reverse=True)
            selected = candidates[:top_n]
            total_cap = sum(market_cap for _, market_cap, _ in selected)
            current_holdings = [(stock_id, market_cap) for stock_id, market_cap, _ in selected]
            current_weights = {stock_id: market_cap / total_cap for stock_id, market_cap, _ in selected if total_cap > 0}

            rebalance_rows.append(
                {
                    "rebalance_date": current_rebalance_date,
                    "first_portfolio_month": portfolio_month,
                    "eligible_universe": eligible_count,
                    "selected_assets": len(selected),
                    "top_n": top_n,
                    "lookback_months": lookback_months,
                    "min_history_obs": min_history_obs,
                    "min_nonzero_ret": min_nonzero_ret,
                }
            )
            for rank, (stock_id, market_cap, row) in enumerate(selected, start=1):
                membership_rows.append(
                    {
                        "rebalance_date": current_rebalance_date,
                        "first_portfolio_month": portfolio_month,
                        "rank": rank,
                        "id": stock_id,
                        "cur_mkt_cap": market_cap,
                        "formation_weight": current_weights.get(stock_id),
                        "px_last": to_float(row.get("px_last")),
                        "ret": to_float(row.get("ret")),
                        "target_return_1m": to_float(row.get("target_return_1m")),
                    }
                )

        month_map = rows_by_target_id[portfolio_month]
        available = []
        missing_ids = []
        for stock_id, market_cap in current_holdings:
            row = month_map.get(stock_id)
            if row is None:
                missing_ids.append(stock_id)
                continue
            raw_return = to_float(row.get("actual_raw"))
            excess_return = to_float(row.get("actual_excess_raw"))
            if raw_return is None:
                missing_ids.append(stock_id)
                continue
            available.append(
                {
                    "id": stock_id,
                    "formation_market_cap": market_cap,
                    "formation_weight": current_weights.get(stock_id, 0.0),
                    "return": raw_return,
                    "excess_return": excess_return,
                }
            )

        total_weight = sum(row["formation_weight"] for row in available)
        return_ew = mean([row["return"] for row in available])
        excess_ew = mean([row["excess_return"] for row in available])
        return_vw = None
        excess_vw = None
        if total_weight > 0 and available:
            return_vw = sum(row["return"] * row["formation_weight"] / total_weight for row in available)
            excess_values = [row for row in available if row["excess_return"] is not None]
            total_excess_weight = sum(row["formation_weight"] for row in excess_values)
            if total_excess_weight > 0:
                excess_vw = sum(row["excess_return"] * row["formation_weight"] / total_excess_weight for row in excess_values)

        monthly_rows.append(
            {
                "portfolio_month": portfolio_month,
                "rebalance_date": current_rebalance_date,
                "selected_assets": len(current_holdings),
                "holdings_available": len(available),
                "missing_holdings": len(missing_ids),
                "return_ew": return_ew,
                "return_vw": return_vw,
                "excess_return_ew": excess_ew,
                "excess_return_vw": excess_vw,
                "weight_sum_available": total_weight,
            }
        )

    for return_column in ("return_ew", "return_vw", "excess_return_ew", "excess_return_vw"):
        path = cumulative_path([to_float(str(row[return_column])) if row[return_column] is not None else None for row in monthly_rows])
        for row, cumulative_value in zip(monthly_rows, path):
            row[f"cum_{return_column}"] = cumulative_value

    return monthly_rows, membership_rows, rebalance_rows


def summarize_vn30(monthly_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output_rows = []
    specs = [
        ("vn30_proxy_ew", "return_ew", "excess_return_ew"),
        ("vn30_proxy_vw", "return_vw", "excess_return_vw"),
    ]
    for benchmark, raw_col, excess_col in specs:
        raw = [to_float(str(row[raw_col])) if row[raw_col] is not None else None for row in monthly_rows]
        excess = [to_float(str(row[excess_col])) if row[excess_col] is not None else None for row in monthly_rows]
        raw_vol = sample_stdev(raw)
        output_rows.append(
            {
                "series": benchmark,
                "source": "top_30_market_cap_from_vietnam_panel",
                "months": len([x for x in raw if x is not None]),
                "start": monthly_rows[0]["portfolio_month"] if monthly_rows else "",
                "end": monthly_rows[-1]["portfolio_month"] if monthly_rows else "",
                "mean_monthly_return": mean(raw),
                "mean_monthly_excess_return": mean(excess),
                "monthly_volatility": raw_vol,
                "annualized_sharpe": annualized_sharpe(mean(excess), raw_vol),
                "cumulative_return": cumulative_return(raw),
            }
        )
    return output_rows


def fetch_sp500_csv(sp500_url: str) -> list[dict[str, str]]:
    request = Request(sp500_url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8")
    reader = csv.DictReader(text.splitlines())
    return list(reader)


def load_sp500_rows(sp500_csv: Path | None, sp500_url: str, allow_download: bool) -> list[dict[str, str]]:
    if sp500_csv is not None and sp500_csv.exists():
        return load_csv(sp500_csv)
    if allow_download:
        return fetch_sp500_csv(sp500_url)
    return []


def previous_month_key(month_end: str) -> str:
    d = datetime.strptime(month_end, "%Y-%m-%d").date()
    if d.month == 1:
        return date(d.year - 1, 12, 1).strftime("%Y-%m")
    return date(d.year, d.month - 1, 1).strftime("%Y-%m")


def build_sp500_proxy(sp500_rows: list[dict[str, str]], test_months: list[str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not sp500_rows:
        return [], []

    month_end_prices: dict[str, tuple[str, float]] = {}
    for row in sp500_rows:
        raw_date = row.get("observation_date") or row.get("DATE") or row.get("date")
        raw_value = row.get("SP500") or row.get("sp500") or row.get("value")
        value = to_float(raw_value)
        if raw_date is None or value is None:
            continue
        obs_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
        month_key = obs_date.strftime("%Y-%m")
        if month_key not in month_end_prices or raw_date > month_end_prices[month_key][0]:
            month_end_prices[month_key] = (raw_date, value)

    monthly_rows = []
    for portfolio_month in test_months:
        month_key = portfolio_month[:7]
        prior_key = previous_month_key(portfolio_month)
        return_value = None
        obs_date = ""
        if month_key in month_end_prices and prior_key in month_end_prices:
            obs_date, price = month_end_prices[month_key]
            _, prior_price = month_end_prices[prior_key]
            if prior_price > 0:
                return_value = price / prior_price - 1.0
        monthly_rows.append(
            {
                "portfolio_month": portfolio_month,
                "observation_date": obs_date,
                "sp500_price_return": return_value,
            }
        )

    cumulative = cumulative_path([to_float(str(row["sp500_price_return"])) if row["sp500_price_return"] is not None else None for row in monthly_rows])
    for row, cumulative_value in zip(monthly_rows, cumulative):
        row["cum_sp500_price_return"] = cumulative_value

    raw = [to_float(str(row["sp500_price_return"])) if row["sp500_price_return"] is not None else None for row in monthly_rows]
    vol = sample_stdev(raw)
    summary_rows = [
        {
            "series": "sp500_price_proxy",
            "source": "FRED_SP500_price_index",
            "months": len([x for x in raw if x is not None]),
            "start": monthly_rows[0]["portfolio_month"] if monthly_rows else "",
            "end": monthly_rows[-1]["portfolio_month"] if monthly_rows else "",
            "mean_monthly_return": mean(raw),
            "mean_monthly_excess_return": None,
            "monthly_volatility": vol,
            "annualized_sharpe": annualized_sharpe(mean(raw), vol),
            "cumulative_return": cumulative_return(raw),
        }
    ]
    return monthly_rows, summary_rows


def collect_model_strategy_summaries(model_output: Path) -> list[dict[str, object]]:
    rows = []
    for model_dir in sorted(path for path in model_output.iterdir() if path.is_dir()):
        summary_path = model_dir / "strategy_summary.csv"
        if not summary_path.exists():
            continue
        for row in load_csv(summary_path):
            rows.append(
                {
                    "model": model_dir.name,
                    "strategy": row["strategy"],
                    "months": int(float(row["months"])),
                    "mean_excess_return_ew": to_float(row.get("mean_excess_return_ew")),
                    "mean_excess_return_vw": to_float(row.get("mean_excess_return_vw")),
                    "mean_return_ew": to_float(row.get("mean_return_ew")),
                    "mean_return_vw": to_float(row.get("mean_return_vw")),
                    "vol_return_ew": to_float(row.get("vol_return_ew")),
                    "vol_return_vw": to_float(row.get("vol_return_vw")),
                    "sharpe_ew": to_float(row.get("sharpe_ew")),
                    "sharpe_vw": to_float(row.get("sharpe_vw")),
                }
            )
    return rows


def collect_model_strategy_monthly_curves(model_output: Path) -> list[dict[str, object]]:
    rows = []
    for model_dir in sorted(path for path in model_output.iterdir() if path.is_dir()):
        monthly_path = model_dir / "strategy_monthly.csv"
        if not monthly_path.exists():
            continue
        for row in load_csv(monthly_path):
            for weighting in ("ew", "vw"):
                rows.append(
                    {
                        "series": model_dir.name,
                        "type": "model",
                        "strategy": row["strategy"],
                        "weighting": weighting,
                        "portfolio_month": row["portfolio_month"],
                        "return": to_float(row.get(f"return_{weighting}")),
                        "excess_return": to_float(row.get(f"excess_return_{weighting}")),
                    }
                )

    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["series"]), str(row["strategy"]), str(row["weighting"]))].append(row)

    output = []
    for key_rows in grouped.values():
        key_rows.sort(key=lambda row: str(row["portfolio_month"]))
        raw_path = cumulative_path([row["return"] for row in key_rows])
        excess_path = cumulative_path([row["excess_return"] for row in key_rows])
        for row, raw_cum, excess_cum in zip(key_rows, raw_path, excess_path):
            out = dict(row)
            out["cumulative_return"] = raw_cum
            out["cumulative_excess_return"] = excess_cum
            output.append(out)
    output.sort(key=lambda row: (str(row["series"]), str(row["strategy"]), str(row["weighting"]), str(row["portfolio_month"])))
    return output


def build_benchmark_curve_data(
    vn30_monthly: list[dict[str, object]],
    sp500_monthly: list[dict[str, object]],
) -> list[dict[str, object]]:
    output = []
    for weighting in ("ew", "vw"):
        raw_col = f"return_{weighting}"
        excess_col = f"excess_return_{weighting}"
        for row in vn30_monthly:
            output.append(
                {
                    "series": f"vn30_proxy_{weighting}",
                    "type": "benchmark",
                    "strategy": "long_only_index_proxy",
                    "weighting": weighting,
                    "portfolio_month": row["portfolio_month"],
                    "return": row[raw_col],
                    "excess_return": row[excess_col],
                    "cumulative_return": row[f"cum_{raw_col}"],
                    "cumulative_excess_return": row[f"cum_{excess_col}"],
                }
            )
    for row in sp500_monthly:
        output.append(
            {
                "series": "sp500_price_proxy",
                "type": "benchmark",
                "strategy": "long_only_index_proxy",
                "weighting": "price",
                "portfolio_month": row["portfolio_month"],
                "return": row["sp500_price_return"],
                "excess_return": None,
                "cumulative_return": row["cum_sp500_price_return"],
                "cumulative_excess_return": None,
            }
        )
    output.sort(key=lambda row: (str(row["series"]), str(row["strategy"]), str(row["weighting"]), str(row["portfolio_month"])))
    return output


def build_comparison_snapshot(benchmark_summary: list[dict[str, object]], model_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    snapshot = []
    for row in benchmark_summary:
        snapshot.append(
            {
                "series": row["series"],
                "type": "benchmark",
                "strategy": "long_only_index_proxy",
                "months": row["months"],
                "mean_monthly_return": row["mean_monthly_return"],
                "mean_monthly_excess_return": row["mean_monthly_excess_return"],
                "monthly_volatility": row["monthly_volatility"],
                "annualized_sharpe": row["annualized_sharpe"],
                "cumulative_return": row["cumulative_return"],
            }
        )

    top_long_short = sorted(
        [row for row in model_rows if row["strategy"] == "long_short_top_minus_bottom"],
        key=lambda row: row["sharpe_ew"] if row["sharpe_ew"] is not None else -999.0,
        reverse=True,
    )[:8]
    top_long_only = sorted(
        [row for row in model_rows if row["strategy"] == "long_only_top"],
        key=lambda row: row["sharpe_vw"] if row["sharpe_vw"] is not None else -999.0,
        reverse=True,
    )[:8]
    for row in top_long_short + top_long_only:
        ew = row["strategy"] == "long_short_top_minus_bottom"
        snapshot.append(
            {
                "series": row["model"],
                "type": "model",
                "strategy": row["strategy"],
                "months": row["months"],
                "mean_monthly_return": row["mean_return_ew"] if ew else row["mean_return_vw"],
                "mean_monthly_excess_return": row["mean_excess_return_ew"] if ew else row["mean_excess_return_vw"],
                "monthly_volatility": row["vol_return_ew"] if ew else row["vol_return_vw"],
                "annualized_sharpe": row["sharpe_ew"] if ew else row["sharpe_vw"],
                "cumulative_return": None,
            }
        )
    return snapshot


def write_readme(path: Path, args: argparse.Namespace, sp500_available: bool) -> None:
    text = f"""# VN30 and S&P 500 benchmark construction

This folder is generated by `02 models/scripts/construct_vn30_sp500_benchmarks.py`.

## Main files

- `vn30_proxy_monthly.csv`: monthly equal-weight and value-weight returns for a VN30-style proxy.
- `vn30_proxy_membership.csv`: six-month rebalance membership and formation weights.
- `vn30_proxy_rebalances.csv`: rebalance diagnostics and eligibility counts.
- `sp500_proxy_monthly.csv`: same-window S&P 500 price-return proxy, if source data are available.
- `benchmark_summary.csv`: benchmark performance summary.
- `model_strategy_summary.csv`: copied model strategy summaries for comparison.
- `combined_curve_data.csv`: monthly cumulative benchmark and model curves in one format for later figures.
- `benchmark_vs_model_snapshot.csv`: compact comparison table for chat review.

## VN30 proxy rules

The proxy selects the top {args.top_n} stocks by `cur_mkt_cap` at each six-month rebalance formation date.
The first portfolio month follows the formation date, matching the model prediction window.
Formation weights are value weights based on market capitalization and are renormalized if a selected holding has no return in a later holding month.

The eligibility screen requires positive market capitalization, a valid one-month-ahead return, at least {args.min_history_obs}
monthly observations in the previous {args.lookback_months} calendar months, and at least {args.min_nonzero_ret}
non-zero realized monthly returns over that same lookback window. This avoids including stale or pre-listing placeholder rows as index constituents.

## S&P 500 proxy

S&P 500 status: {"available" if sp500_available else "not available"}.
When available, it is a price-return proxy from FRED's `SP500` series. It is not a total-return index and does not subtract a US risk-free rate.
Use it only as a provisional visual comparison until the final S&P 500 source data are supplied.
"""
    (path / "README.md").write_text(text, encoding="utf-8")


def fmt_number(value: object, digits: int = 3) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "NA"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    test_months = get_test_months(args.model_output)
    panel_rows = load_csv(args.panel)
    vn30_monthly, vn30_membership, vn30_rebalances = build_vn30_proxy(
        panel_rows=panel_rows,
        test_months=test_months,
        rebalance_months=args.rebalance_months,
        top_n=args.top_n,
        lookback_months=args.lookback_months,
        min_history_obs=args.min_history_obs,
        min_nonzero_ret=args.min_nonzero_ret,
    )
    vn30_summary = summarize_vn30(vn30_monthly)

    sp500_rows = load_sp500_rows(args.sp500_csv, args.sp500_url, not args.no_sp500_download)
    sp500_monthly, sp500_summary = build_sp500_proxy(sp500_rows, test_months)

    benchmark_summary = vn30_summary + sp500_summary
    model_strategy_summary = collect_model_strategy_summaries(args.model_output)
    model_curve_data = collect_model_strategy_monthly_curves(args.model_output)
    benchmark_curve_data = build_benchmark_curve_data(vn30_monthly, sp500_monthly)
    comparison_snapshot = build_comparison_snapshot(benchmark_summary, model_strategy_summary)

    write_csv(
        args.output_dir / "vn30_proxy_monthly.csv",
        vn30_monthly,
        [
            "portfolio_month",
            "rebalance_date",
            "selected_assets",
            "holdings_available",
            "missing_holdings",
            "return_ew",
            "return_vw",
            "excess_return_ew",
            "excess_return_vw",
            "weight_sum_available",
            "cum_return_ew",
            "cum_return_vw",
            "cum_excess_return_ew",
            "cum_excess_return_vw",
        ],
    )
    write_csv(
        args.output_dir / "vn30_proxy_membership.csv",
        vn30_membership,
        ["rebalance_date", "first_portfolio_month", "rank", "id", "cur_mkt_cap", "formation_weight", "px_last", "ret", "target_return_1m"],
    )
    write_csv(
        args.output_dir / "vn30_proxy_rebalances.csv",
        vn30_rebalances,
        ["rebalance_date", "first_portfolio_month", "eligible_universe", "selected_assets", "top_n", "lookback_months", "min_history_obs", "min_nonzero_ret"],
    )
    write_csv(
        args.output_dir / "sp500_proxy_monthly.csv",
        sp500_monthly,
        ["portfolio_month", "observation_date", "sp500_price_return", "cum_sp500_price_return"],
    )
    write_csv(
        args.output_dir / "benchmark_summary.csv",
        benchmark_summary,
        ["series", "source", "months", "start", "end", "mean_monthly_return", "mean_monthly_excess_return", "monthly_volatility", "annualized_sharpe", "cumulative_return"],
    )
    write_csv(
        args.output_dir / "model_strategy_summary.csv",
        model_strategy_summary,
        ["model", "strategy", "months", "mean_excess_return_ew", "mean_excess_return_vw", "mean_return_ew", "mean_return_vw", "vol_return_ew", "vol_return_vw", "sharpe_ew", "sharpe_vw"],
    )
    curve_fieldnames = ["series", "type", "strategy", "weighting", "portfolio_month", "return", "excess_return", "cumulative_return", "cumulative_excess_return"]
    write_csv(args.output_dir / "benchmark_curve_data.csv", benchmark_curve_data, curve_fieldnames)
    write_csv(args.output_dir / "model_strategy_monthly_curves.csv", model_curve_data, curve_fieldnames)
    write_csv(args.output_dir / "combined_curve_data.csv", benchmark_curve_data + model_curve_data, curve_fieldnames)
    write_csv(
        args.output_dir / "benchmark_vs_model_snapshot.csv",
        comparison_snapshot,
        ["series", "type", "strategy", "months", "mean_monthly_return", "mean_monthly_excess_return", "monthly_volatility", "annualized_sharpe", "cumulative_return"],
    )
    write_readme(args.output_dir, args, bool(sp500_monthly))

    print(f"Wrote benchmark outputs to: {args.output_dir}")
    print(f"Test window: {test_months[0]} to {test_months[-1]} ({len(test_months)} months)")
    for row in benchmark_summary:
        print(
            f"{row['series']}: mean_return={row['mean_monthly_return']:.6f}, "
            f"mean_excess={row['mean_monthly_excess_return'] if row['mean_monthly_excess_return'] is not None else 'NA'}, "
            f"sharpe={fmt_number(row['annualized_sharpe'])}, cumulative={fmt_number(row['cumulative_return'])}"
        )


if __name__ == "__main__":
    main()
