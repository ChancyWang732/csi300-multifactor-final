from pathlib import Path
import json

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "inputs"
OUT = ROOT / "results"
FACTORS = ["BP_z", "Size_z", "MOM_z", "Alpha101_z"]
SHORT = ["BP", "Size", "Momentum", "Alpha101"]
MODELS = ["M0", "M5"]
MONTHS_PER_YEAR = 12
TRADE_COST = 0.001
KEYS = ["signal_date", "code"]


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def read_inputs():
    months = pd.read_csv(DATA / "m0_m5_top100_monthly.csv", parse_dates=["signal_date", "entry_date", "exit_date"])
    holds = pd.read_csv(DATA / "m0_m5_top100_holdings.csv", parse_dates=["date"]).rename(columns={"date": "signal_date"})
    panel = pd.read_csv(DATA / "csi300_alpha101_factor_panel.csv", parse_dates=["date"]).rename(columns={"date": "signal_date"})
    calendar = months.loc[months.model.eq("M0")].sort_values("entry_date")
    other = months.loc[months.model.eq("M5")].sort_values("entry_date")
    equal = ["signal_date", "entry_date", "exit_date", "index_ret"]
    pd.testing.assert_frame_equal(calendar[equal].reset_index(drop=True), other[equal].reset_index(drop=True))
    assert len(calendar) == 22 and calendar.n_stocks.eq(100).all() and other.n_stocks.eq(100).all()
    assert holds.groupby(["model", "signal_date"]).size().eq(100).all()
    assert not panel.duplicated(KEYS).any()
    return months, holds, panel, calendar


def calculate_metrics(months, calendar):
    table = []
    for name in [*MODELS, "CSI300"]:
        subset = months.loc[months.model.eq(name)].sort_values("entry_date")
        returns = (calendar.index_ret if name == "CSI300" else subset.net_ret).reset_index(drop=True)
        bench = calendar.index_ret.reset_index(drop=True)
        active = returns - bench
        wealth = np.r_[1.0, (1 + returns).cumprod().to_numpy()]
        date = pd.DatetimeIndex([calendar.entry_date.iloc[0], *calendar.exit_date])
        drawdown = wealth / np.maximum.accumulate(wealth) - 1
        trough = int(drawdown.argmin())
        peak = int(wealth[:trough + 1].argmax())
        std = returns.std(ddof=1)
        tracking = active.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)
        metrics = {
            "model": name, "periods": len(returns), "cumulative_return": wealth[-1] - 1,
            "annual_return_geometric": wealth[-1] ** (MONTHS_PER_YEAR / len(returns)) - 1,
            "annual_volatility": std * np.sqrt(MONTHS_PER_YEAR),
            "sharpe_rf_0": returns.mean() / std * np.sqrt(MONTHS_PER_YEAR),
            "sharpe_rf_2": (returns.mean() - (1.02 ** (1 / MONTHS_PER_YEAR) - 1)) / std * np.sqrt(MONTHS_PER_YEAR),
            "max_drawdown_open_monthly": drawdown.min(), "drawdown_peak_date": date[peak], "drawdown_trough_date": date[trough],
            "cumulative_excess_vs_index": wealth[-1] - (1 + bench).prod(),
            "annual_tracking_error": tracking if name != "CSI300" else np.nan,
            "information_ratio": MONTHS_PER_YEAR * active.mean() / tracking if tracking > 0 else np.nan,
        }
        if name != "CSI300":
            metrics["gross_cumulative_return"] = (1 + subset.gross_ret).prod() - 1
            metrics["mean_two_way_trade_ratio"] = subset.trade_ratio.mean()
        table.append(metrics)
    metrics = pd.DataFrame(table)
    metrics["cumulative_excess_vs_M0"] = metrics.cumulative_return - metrics.loc[0, "cumulative_return"]
    return metrics


def fit_attribution(months, holds, panel, calendar):
    rows, stocks = [], []
    for day in calendar.signal_date:
        available = panel.loc[panel.signal_date.eq(day) & panel.common_sample_eligible.eq(True)]
        labels = available.dropna(subset=[*FACTORS, "next_ret_aligned"])
        matrix = np.column_stack([np.ones(len(labels)), labels[FACTORS]])
        target = labels.next_ret_aligned.to_numpy()
        coefs, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        assert rank == matrix.shape[1]
        r2 = 1 - ((target - matrix @ coefs) ** 2).sum() / ((target - target.mean()) ** 2).sum()
        for name in MODELS:
            hold = holds.loc[holds.model.eq(name) & holds.signal_date.eq(day)]
            holdings = hold.merge(labels[KEYS + ["code_name", *FACTORS, "next_ret_aligned"]], on=KEYS, validate="one_to_one")
            assert len(holdings) == len(hold) == 100
            assert np.allclose(holdings.stock_ret, holdings.next_ret_aligned)
            weight = holdings.target_weight.to_numpy()
            assert np.isclose(weight.sum(), 1)
            exposure = weight @ holdings[FACTORS].to_numpy()
            components = exposure * coefs[1:]
            month = months.loc[months.model.eq(name) & months.signal_date.eq(day)].iloc[0]
            residuals = holdings.stock_ret.to_numpy() - coefs[0] - holdings[FACTORS].to_numpy() @ coefs[1:]
            resid = weight @ residuals
            cost = month.net_ret - month.gross_ret
            assert np.isclose(coefs[0] + components.sum() + resid, month.gross_ret, atol=1e-11)
            rows.append({"model": name, "signal_date": day, "entry_date": month.entry_date,
                         "exit_date": month.exit_date, "n_regression": len(labels), "r2": r2,
                         "gross_ret": month.gross_ret, "net_ret": month.net_ret, "index_ret": month.index_ret,
                         "intercept": coefs[0], "residual": resid, "cost_impact": cost,
                         **dict(zip(SHORT, components)),
                         **{f"exposure_{key}": value for key, value in zip(SHORT, exposure)},
                         **{f"coefficient_{key}": value for key, value in zip(SHORT, coefs[1:])}})
            holdings["relative_stock_contribution"] = weight * (holdings.stock_ret - month.index_ret)
            holdings["stock_gross_contribution"] = weight * holdings.stock_ret
            stocks.append(holdings[KEYS+["model","code_name","target_weight","stock_ret",
                                         "relative_stock_contribution","stock_gross_contribution"]])
    return pd.DataFrame(rows), pd.concat(stocks, ignore_index=True)


def linked_attribution(monthly):
    new = monthly.loc[monthly.model.eq("M5")].sort_values("entry_date").reset_index(drop=True)
    base = monthly.loc[monthly.model.eq("M0")].sort_values("entry_date").reset_index(drop=True)
    parts = ["intercept", *SHORT, "residual", "cost_impact"]
    periods, summary = [], []
    comparisons = {"M5_absolute": np.zeros(len(new)), "M5_vs_M0": base.net_ret.to_numpy(),
                   "M5_vs_CSI300": new.index_ret.to_numpy()}
    before = (1 + new.net_ret).cumprod().shift(fill_value=1)
    for group, reference in comparisons.items():
        if group == "M5_vs_M0":
            values = new[parts] - base[parts]
        else:
            values = new[parts].copy()
            values["intercept"] -= reference
        actual = new.net_ret.to_numpy() - reference
        np.testing.assert_allclose(values.sum(axis=1), actual, atol=1e-10)
        after = pd.Series(1 + reference[::-1]).cumprod().shift(fill_value=1).to_numpy()[::-1]
        linked = values.mul(before.to_numpy() * after, axis="index")
        total = (1 + new.net_ret).prod() - np.prod(1 + reference)
        assert np.isclose(linked.to_numpy().sum(), total)
        periodic = new[["signal_date","entry_date","exit_date"]].assign(comparison=group,monthly_difference=actual)
        periods.append(periodic.join(values.add_prefix("monthly_")).join(linked.add_prefix("linked_")))
        summary.append({"comparison": group, **linked.sum().to_dict(), "total": total})
    return pd.concat(periods, ignore_index=True), pd.DataFrame(summary)


def estimate_capacity(holds, months):
    market = pd.read_csv(DATA / "liquidity_snapshots.csv", parse_dates=["date"])
    expected = market.amount / (market.volume * market.close)
    diagnostic = market.assign(implied_ratio=expected).groupby("source").implied_ratio.median().to_dict()
    assert 0.09 < diagnostic["teacher_sh"] < 0.11 and 0.9 < diagnostic["baostock_sz"] < 1.1
    multiplier = market.source.map({"teacher_sh": 1000, "baostock_sz": 1})
    market["amount_cny"] = (market.amount * multiplier).where(market.amount.gt(0) & market.volume.gt(0))
    market["month"] = market.date.dt.to_period("M")
    selected = holds.loc[holds.model.eq("M5")]
    recorded = months.loc[months.model.eq("M5")].set_index("signal_date")
    previous = pd.Series(dtype=float)
    rows, order_rows = [], []
    for signal, block in selected.groupby("signal_date", sort=True):
        block = block.set_index("code")
        target = block.target_weight
        delta = target.subtract(previous, fill_value=0)
        delta = delta.loc[delta.abs().gt(1e-10)]
        stats = recorded.loc[signal]
        assert np.isclose(delta.abs().sum(), stats.trade_ratio)
        assert np.isclose(delta.clip(lower=0).sum(), stats.buy_ratio)
        assert np.isclose(-delta.clip(upper=0).sum(), stats.sell_ratio)
        previous = target * (1 + block.stock_ret) / (1 + stats.gross_ret)

        window = pd.period_range(end=signal.to_period("M"), periods=3, freq="M")
        available = market.loc[market.date.le(signal) & market.month.isin(window) & market.code.isin(delta.index)]
        proxy = available.groupby("code").amount_cny.agg(["median", "count"]).reindex(delta.index)
        orders = pd.DataFrame({"change_weight": delta, "liquidity_cny": proxy["median"], "observations": proxy["count"]})
        orders["unit_capacity_at_1pct_cny"] = 0.01 * orders.liquidity_cny / orders.change_weight.abs()
        covered = orders.liquidity_cny.notna()
        limit = orders.unit_capacity_at_1pct_cny.min()
        bottleneck = orders.unit_capacity_at_1pct_cny.idxmin() if covered.any() else ""
        rows.append({"signal_date": signal, "entry_date": stats.entry_date, "orders": len(orders),
                     "covered_orders": int(covered.sum()), "order_weight_coverage": orders.loc[covered].change_weight.abs().sum() / delta.abs().sum(),
                     "orders_with_three_snapshots": int(orders.observations.eq(3).sum()), "full_coverage": covered.all(),
                     "capacity_1pct_cny": limit, "capacity_3pct_cny": limit * 3, "capacity_5pct_cny": limit * 5,
                     "bottleneck_code": bottleneck, "two_way_turnover": stats.trade_ratio})
        order_rows.append(orders.rename_axis("code").reset_index().assign(signal_date=signal))
    return pd.DataFrame(rows), pd.concat(order_rows, ignore_index=True), diagnostic


def fee_scenarios(months):
    net = months.loc[months.model.eq("M5"),"net_ret"]
    result = []
    for annual in [0.0, 0.007, 0.01, 0.015]:
        annual_factor = (1 - annual) ** (1 / MONTHS_PER_YEAR)
        ending = ((1 + net) * annual_factor).prod() - 1
        result.append({"annual_product_fee_assumption": annual, "cumulative_return": ending,
                       "reduction_vs_trade_cost_only": (1 + net).prod() - 1 - ending})
    return pd.DataFrame(result)


def make_figures(linked, component):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((name for name in ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
                         if name in installed), None)
    if chinese_font:
        plt.rcParams["font.family"] = chinese_font
    rel = linked.loc[linked.comparison.eq("M5_vs_M0")].copy()
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    strength = rel.monthly_difference * 100
    ax.bar(rel.entry_date.dt.strftime("%Y-%m"), strength, color=np.where(strength >= 0, "#197565", "#A64637"))
    ax.axhline(0, color="#394B58", linewidth=0.8)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.set(title="各期 M5 相对 M0 的净收益差" if chinese_font else "M5 minus M0 by holding period",
           ylabel="月度净收益差（百分点）" if chinese_font else "Monthly return difference (pp)")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "m5_vs_m0_monthly.png", dpi=220)
    plt.close(fig)

    rel = component.set_index("comparison").loc["M5_vs_M0", [*SHORT, "residual", "cost_impact"]] * 100
    rel = rel.rename(index=({"Momentum": "动量", "Alpha101": "Alpha#101", "residual": "残差", "cost_impact": "交易成本"}
                            if chinese_font else {"Alpha101": "Alpha#101", "residual": "Residual", "cost_impact": "Trading costs"}))
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(rel.index, rel, color=np.where(rel >= 0, "#197565", "#A64637"))
    ax.axvline(0, color="#394B58", linewidth=0.8)
    ax.set(title="M5 相对 M0 的累计收益归因" if chinese_font else "Linked attribution | M5 minus M0",
           xlabel="对累计收益差的贡献（百分点）" if chinese_font else "Contribution to cumulative return difference (pp)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(OUT / "m5_linked_attribution.png", dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    monthly, holds, panel, calendar = read_inputs()
    sharpe = calculate_metrics(monthly, calendar)
    attrib, stocks = fit_attribution(monthly, holds, panel, calendar)
    active, linked = linked_attribution(attrib)
    cap, orders, diagnostic = estimate_capacity(holds, monthly)
    fees = fee_scenarios(monthly)
    files = {
        "chapter4_metrics.csv": sharpe, "chapter5_factor_monthly.csv": attrib,
        "chapter5_stock_contributions.csv": stocks, "chapter5_linked_monthly.csv": active,
        "chapter5_linked_summary.csv": linked, "chapter6_capacity_by_month.csv": cap,
        "chapter6_order_liquidity.csv": orders, "chapter6_product_fees.csv": fees,
    }
    for name, table in files.items():
        csv(table,name)
    (OUT/"liquidity_unit_check.json").write_text(json.dumps(diagnostic, ensure_ascii=False),encoding="utf-8")
    make_figures(active, linked)


if __name__ == "__main__":
    main()
