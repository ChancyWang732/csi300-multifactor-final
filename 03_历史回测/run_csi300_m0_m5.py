from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INDEX_FILE = ROOT / "csi300_daily_2024_2025.csv"
FACTORS_FILE = ROOT / "csi300_oos_signals.csv"
DETAIL_FILE = ROOT / "csi300_oos_open_detail.csv"
COEFFICIENT_FILE = ROOT / "frozen_coefficients.csv"

TOP_N = 100
BUY_COST = 0.001
SELL_COST = 0.001
BASE = ["BP_z", "Size_z", "MOM_z"]
MODELS = {"M0": BASE, "M5": [*BASE, "Alpha101_z"]}
COMMON_FACTORS = [*BASE, "Alpha101_z"]


def read_inputs():
    index = pd.read_csv(INDEX_FILE, parse_dates=["date"])
    index = index.loc[index["date"].between("2024-01-01", "2025-12-31")].copy()
    if set(index["code"]) != {"sh.000300"} or index["date"].duplicated().any():
        raise ValueError("指数表应每个交易日一行，指数代码为 sh.000300。")

    first = index.sort_values("date").assign(month=index["date"].dt.to_period("M"))
    first = first.drop_duplicates("month").set_index("month")
    if not first.index.equals(pd.period_range("2024-01", "2025-12", freq="M")):
        raise ValueError("指数日线须覆盖 2024 年 1 月至 2025 年 12 月的每个月。")
    if list(first["date"].iloc[[0, -1]]) != list(pd.to_datetime(["2024-01-02", "2025-12-01"])):
        raise ValueError("请核对正式回测的起止交易日。")
    if not (np.isfinite(first["open"]) & first["open"].gt(0)).all():
        raise ValueError("指数月初开盘价存在缺失或无效值。")

    # 与前100只实验使用相同的22个持有期，全部用统一日期开盘价。
    first = first.loc[:pd.Period("2025-11", freq="M")]
    calendar = pd.DataFrame({
        "signal_month": first.index[:-1] - 1,
        "entry_date": first["date"].to_numpy()[:-1],
        "exit_date": first["date"].to_numpy()[1:],
        "index_ret": first["open"].to_numpy()[1:] / first["open"].to_numpy()[:-1] - 1,
    })

    # 因子输入只读取在信号日已知的字段。
    factor_cols = ["date", "code", "common_sample_eligible", *COMMON_FACTORS]
    factors = pd.read_csv(FACTORS_FILE, parse_dates=["date"], usecols=factor_cols)
    if factors.duplicated(["date", "code"]).any():
        raise ValueError("因子表内存在重复的信号日期和股票代码。")
    factors["signal_month"] = factors["date"].dt.to_period("M")
    factors = factors.merge(calendar, on="signal_month", how="inner", validate="many_to_one")
    common = factors.loc[factors["common_sample_eligible"].eq(True)].copy()
    common = common.loc[np.isfinite(common[COMMON_FACTORS]).all(axis=1)]
    by_month = common.groupby("signal_month")["date"].agg(["size", "nunique"]).reindex(calendar["signal_month"])
    if not (by_month["size"].ge(TOP_N) & by_month["nunique"].eq(1)).all():
        raise ValueError(f"每月必须有一个信号日期且至少有 {TOP_N} 只符合条件的股票。")

    opens = pd.read_csv(DETAIL_FILE, parse_dates=["date", "entry_date", "exit_date"])
    opens = opens.rename(columns={"entry_date": "observed_entry", "exit_date": "observed_exit"})
    weights = pd.read_csv(COEFFICIENT_FILE)
    return calendar, common, opens, weights


def select_and_price(model, features, candidates, opens, weights):
    coefficients = weights.loc[weights["model"].eq(model)].set_index("term", verify_integrity=True)
    coefficients = coefficients["coefficient"].reindex(["const", *features])
    if not np.isfinite(coefficients).all():
        raise ValueError(f"{model} 的固定系数缺失。")

    scored = candidates.assign(score=candidates[features] @ coefficients[features] + coefficients["const"])
    ranked = scored.sort_values(["date", "score", "code"], ascending=[True, False, True])
    picked = ranked.groupby("date", sort=False).head(TOP_N)
    picked = picked.merge(opens, on=["date", "code"], how="left", validate="one_to_one")
    prices = picked[["entry_adj_open", "exit_adj_open"]]
    aligned = (
        picked["entry_date"].eq(picked["observed_entry"])
        & picked["exit_date"].eq(picked["observed_exit"])
        & picked["price_source"].notna()
    )
    problems = picked.loc[~(aligned & (np.isfinite(prices) & prices.gt(0)).all(axis=1))]
    if not problems.empty:
        columns = ["date", "code", "entry_date", "observed_entry", "exit_date", "observed_exit"]
        raise ValueError(f"{model} 的入选股票缺少统一交易日的有效开盘价。\n"
                         + problems[columns].head(15).to_string(index=False))

    # 两个来源的复权基准不同。每期收益只比较同一行、同一来源的买卖价。
    observed = pd.concat([
        picked[["code", "price_source", "entry_date", "entry_adj_open"]].rename(
            columns={"entry_date": "day", "entry_adj_open": "price"}
        ),
        picked[["code", "price_source", "exit_date", "exit_adj_open"]].rename(
            columns={"exit_date": "day", "exit_adj_open": "price"}
        ),
    ])
    price_spread = observed.groupby(["code", "day", "price_source"])["price"].agg(["min", "max"])
    if not np.isclose(price_spread["min"], price_spread["max"], rtol=1e-8, atol=1e-10).all():
        raise ValueError(f"{model} 的跨期复权开盘价存在冲突。")

    picked["stock_ret"] = picked["exit_adj_open"] / picked["entry_adj_open"] - 1
    picked["target_weight"] = 1 / TOP_N
    picked["model"] = model
    return picked


def backtest(picked, model):
    rows = []
    previous_weights = pd.Series(dtype=float)  # 期初为现金
    for date, group in picked.groupby("date", sort=True):
        by_code = group.set_index("code")
        target = by_code["target_weight"]
        change = target.subtract(previous_weights, fill_value=0)
        buy = float(change.clip(lower=0).sum())
        sell = float(-change.clip(upper=0).sum())
        fee = BUY_COST * buy + SELL_COST * sell
        gross = float(target @ by_code["stock_ret"])
        net = (1 - fee) * (1 + gross) - 1
        previous_weights = target * (1 + by_code["stock_ret"]) / (1 + gross)

        first = group.iloc[0]
        rows.append({
            "model": model, "signal_date": date, "entry_date": first["entry_date"],
            "exit_date": first["exit_date"], "n_stocks": len(group),
            "buy_ratio": buy, "sell_ratio": sell, "trade_ratio": buy + sell,
            "cost_ratio": fee, "gross_ret": gross, "net_ret": net,
            "index_ret": first["index_ret"],
        })

    monthly = pd.DataFrame(rows)
    monthly["active_ret"] = monthly["net_ret"] - monthly["index_ret"]
    monthly["gross_nav"] = (1 + monthly["gross_ret"]).cumprod()
    monthly["net_nav"] = (1 + monthly["net_ret"]).cumprod()
    monthly["index_nav"] = (1 + monthly["index_ret"]).cumprod()
    return monthly


def performance(returns, benchmark):
    nav = np.r_[1.0, (1 + returns).cumprod().to_numpy()]
    active = returns - benchmark
    te = active.std(ddof=1) * np.sqrt(12)
    return {
        "periods": len(returns), "cumulative_return": nav[-1] - 1,
        "annualized_return": nav[-1] ** (12 / len(returns)) - 1,
        "annualized_volatility": returns.std(ddof=1) * np.sqrt(12),
        "max_drawdown_monthly": (nav / np.maximum.accumulate(nav) - 1).min(),
        "excess_cumulative_vs_index": nav[-1] - (1 + benchmark).prod(),
        "annualized_tracking_error": te,
        "information_ratio": 12 * active.mean() / te if te > 0 else np.nan,
    }


def main():
    calendar, candidates, opens, coefficients = read_inputs()
    holdings = []
    all_months = []
    summary = []
    nav = pd.DataFrame({"date": [calendar["entry_date"].iloc[0], *calendar["exit_date"]]})

    for model, features in MODELS.items():
        portfolio = select_and_price(model, features, candidates, opens, coefficients)
        monthly = backtest(portfolio, model)
        holdings.append(portfolio[[
            "model", "date", "entry_date", "exit_date", "code", "score", "target_weight",
            "entry_adj_open", "exit_adj_open", "stock_ret", "price_source",
        ]])
        all_months.append(monthly)
        stats = performance(monthly["net_ret"], monthly["index_ret"])
        summary.append({
            "model": model, **stats,
            "gross_cumulative_return": monthly["gross_nav"].iloc[-1] - 1,
            "average_trade_ratio": monthly["trade_ratio"].mean(),
        })
        nav[model] = np.r_[1.0, monthly["net_nav"].to_numpy()]

    index_ret = calendar["index_ret"]
    summary.append({"model": "CSI300", **performance(index_ret, index_ret)})
    nav["CSI300"] = np.r_[1.0, (1 + index_ret).cumprod().to_numpy()]
    summary = pd.DataFrame(summary)
    summary["cumulative_difference_vs_M0"] = summary["cumulative_return"] - summary.loc[0, "cumulative_return"]

    output = ROOT / "backtest_results"
    output.mkdir(exist_ok=True)
    tables = {
        "m0_m5_top100_holdings.csv": pd.concat(holdings, ignore_index=True),
        "m0_m5_top100_monthly.csv": pd.concat(all_months, ignore_index=True),
        "m0_m5_top100_summary.csv": summary,
        "m0_m5_top100_nav.csv": nav,
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for model, color in [("M0", "#416B94"), ("M5", "#C45732"), ("CSI300", "#575A60")]:
        ax.plot(nav["date"], nav[model], label=model, color=color, linewidth=2)
    ax.axhline(1, linewidth=0.8, color="#9BA2AD", alpha=0.6)
    ax.set(ylabel="NAV (start = 1)", title="CSI 300 | Top 100: M0 vs M5 (historical comparison)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output / "m0_m5_top100_nav.png", dpi=220)
    plt.close(fig)

    print(f"M0 与 M5 的前 {TOP_N} 只等权补充比较，完整持有期：{len(calendar)}")
    print(f"开始：{nav['date'].iloc[0].date()}  结束：{nav['date'].iloc[-1].date()}")
    print(summary.round(5).to_string(index=False))
    print(f"结果文件夹：{output}")


if __name__ == "__main__":
    main()
