from pathlib import Path

import numpy as np
import pandas as pd


FOLDER = Path(__file__).resolve().parent
PANEL_FILE = FOLDER.parent / "01_因子数据与检验" / "csi300_alpha101_factor_panel.csv"
INDEX_FILE = FOLDER / "csi300_index_validation.csv"
TOP_N = 100
COST_RATE = 0.001  # 按买入、卖出各自成交金额计 10 个基点
TRAIN_END = pd.Timestamp("2023-01-01")
VALIDATION_END = pd.Timestamp("2024-01-01")
BASE = ["BP_z", "Size_z", "MOM_z"]
MODELS = {"M0": BASE, "M5": BASE + ["Alpha101_z"]}
LABEL = "next_ret_aligned"


def design_matrix(frame, columns):
    return np.column_stack([np.ones(len(frame)), frame[columns].to_numpy()])


def fit_monthly_coefficients(train, features):
    monthly = []
    for date, cross in train.groupby("date"):
        x = design_matrix(cross, features)
        coefs, _, rank, _ = np.linalg.lstsq(x, cross[LABEL].to_numpy(), rcond=None)
        if rank != x.shape[1]:
            raise ValueError(f"{date.date()}：训练矩阵不满秩，请检查因子。")
        monthly.append(coefs)
    if not monthly:
        raise ValueError("训练期没有完整样本。")
    return np.mean(monthly, axis=0)


def output_csv(table, name):
    table.to_csv(FOLDER / name, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def main():
    panel = pd.read_csv(PANEL_FILE, parse_dates=["date"])
    if panel.duplicated(["date", "code"]).any():
        raise ValueError("因子面板的日期＋股票代码有重复。")

    benchmark = pd.read_csv(INDEX_FILE, usecols=["date", "open"], parse_dates=["date"])
    index_open = benchmark.set_index("date", verify_integrity=True)["open"]
    first_day = benchmark.groupby(benchmark["date"].dt.to_period("M"))["date"].min()

    signal_month = panel["date"].dt.to_period("M")
    panel["planned_entry"] = (signal_month + 1).map(first_day)
    panel["planned_exit"] = (signal_month + 2).map(first_day)

    last_signal_month = VALIDATION_END.to_period("M") - 3
    in_scope = signal_month.le(last_signal_month)
    if panel.loc[in_scope, ["planned_entry", "planned_exit"]].isna().any().any():
        raise ValueError("指数日线未覆盖需要的历史交易日。")

    # 用原共同样本标记复现已验证口径，标签只用于拟合或事后评价。
    eligible = panel.loc[panel["common_sample_eligible"].eq(True)]
    train = eligible.loc[eligible["planned_exit"].lt(TRAIN_END)].dropna(subset=[LABEL])
    valid = eligible.loc[
        eligible["planned_entry"].ge(TRAIN_END)
        & eligible["planned_exit"].lt(VALIDATION_END)
    ].copy()
    if valid["date"].nunique() != 11:
        raise ValueError("2023 年验证期应该覆盖 11 个完整的计划持有期。")

    historical_mean = train.groupby("date")[LABEL].mean().mean()
    coef_tables = []
    scores = []
    holdings = []
    returns = []
    for model, features in MODELS.items():
        fixed = fit_monthly_coefficients(train, features)
        coef_tables.append(
            pd.DataFrame({
                "model": model, "term": ["const", *features], "coefficient": fixed
            })
        )
        pred = valid.assign(model=model, score=design_matrix(valid, features) @ fixed)
        pred = pred.sort_values(["date", "score", "code"], ascending=[True, False, True])
        scores.append(pred[["model", "date", "code", "score", LABEL]])

        pre_trade = pd.Series(dtype=float)  # 初始全部为现金
        for date, group in pred.groupby("date", sort=True):
            if len(group) < TOP_N:
                raise ValueError(f"{model} {date.date()}：可评分股票少于 {TOP_N} 只。")

            selected = group.head(TOP_N).copy()
            missing = selected.loc[selected[LABEL].isna(), "code"]
            if not missing.empty:
                raise ValueError(
                    f"{model} {date.date()}：入选股票缺少统一持有期收益 "
                    f"{', '.join(missing)}。请查原始日线和成交状态。"
                )

            target = pd.Series(1 / TOP_N, index=selected["code"])
            change = target.subtract(pre_trade, fill_value=0)
            buy = change.clip(lower=0).sum()
            sell = -change.clip(upper=0).sum()
            trade_ratio = buy + sell
            cost = COST_RATE * trade_ratio

            stock_return = selected.set_index("code")[LABEL].reindex(target.index)
            gross = (target * stock_return).sum()
            net = (1 - cost) * (1 + gross) - 1
            pre_trade = target * (1 + stock_return) / (1 + gross)

            observable = group.dropna(subset=[LABEL])
            ic = observable["score"].rank().corr(observable[LABEL].rank())
            errors = observable[LABEL] - observable["score"]
            naive_errors = observable[LABEL] - historical_mean
            # 先按已知分数分组，组内收益以事后取得标签的股票为限。
            ranks = np.array_split(np.arange(len(group)), 5)
            diagnostics = {}
            for level, indices in enumerate(reversed(ranks), start=1):
                realized = group.iloc[indices][LABEL]
                diagnostics[f"g{level}_ret"] = realized.mean()
                diagnostics[f"g{level}_n"] = realized.count()
            diagnostics["g5_minus_g1"] = diagnostics["g5_ret"] - diagnostics["g1_ret"]
            entry = group["planned_entry"].iloc[0]
            exit_ = group["planned_exit"].iloc[0]
            index_return = index_open.loc[exit_] / index_open.loc[entry] - 1

            returns.append({
                "model": model, "date": date, "entry_date": entry, "exit_date": exit_,
                "n_stocks": len(selected), "rank_ic": ic, "prediction_n": len(observable),
                "squared_error": errors.pow(2).sum(),
                "baseline_squared_error": naive_errors.pow(2).sum(),
                "buy_ratio": buy, "sell_ratio": sell,
                "trade_ratio": trade_ratio, "cost_ratio": cost,
                "gross_ret": gross, "net_ret": net, "index_ret": index_return,
                "g5_excess_vs_index": diagnostics["g5_ret"] - index_return,
                **diagnostics,
            })
            selected["target_weight"] = 1 / TOP_N
            holdings.append(selected[[
                "model", "date", "planned_entry", "planned_exit", "code",
                "score", "target_weight", LABEL,
            ]])

    monthly = pd.DataFrame(returns)
    monthly["gross_nav"] = (1 + monthly["gross_ret"]).groupby(monthly["model"]).cumprod()
    monthly["net_nav"] = (1 + monthly["net_ret"]).groupby(monthly["model"]).cumprod()
    monthly["index_nav"] = (1 + monthly["index_ret"]).groupby(monthly["model"]).cumprod()
    summary = monthly.groupby("model", sort=False).agg(
        months=("date", "count"),
        mean_rank_ic=("rank_ic", "mean"),
        prediction_n=("prediction_n", "sum"),
        squared_error=("squared_error", "sum"),
        baseline_squared_error=("baseline_squared_error", "sum"),
        average_g5_minus_g1=("g5_minus_g1", "mean"),
        average_g5_excess_vs_index=("g5_excess_vs_index", "mean"),
        average_trade_ratio=("trade_ratio", "mean"),
        final_gross_nav=("gross_nav", "last"),
        final_net_nav=("net_nav", "last"),
        final_index_nav=("index_nav", "last"),
    ).reset_index()
    summary["rmse"] = (summary["squared_error"] / summary["prediction_n"]).pow(0.5)
    summary["oos_r2_vs_historical_mean"] = 1 - summary["squared_error"] / summary["baseline_squared_error"]
    base_squared_error = summary.loc[summary["model"].eq("M0"), "squared_error"].iloc[0]
    summary["oos_r2_vs_m0"] = 1 - summary["squared_error"] / base_squared_error
    base_monthly = monthly.loc[monthly["model"].eq("M0")].set_index("date")
    for column in ["rank_ic", "net_ret"]:
        better = monthly[column].gt(monthly["date"].map(base_monthly[column]))
        wins = better.groupby(monthly["model"]).sum()
        summary[f"{column}_months_above_m0"] = summary["model"].map(wins)
    summary["gross_return"] = summary.pop("final_gross_nav") - 1
    summary["net_return"] = summary.pop("final_net_nav") - 1
    summary["index_return"] = summary.pop("final_index_nav") - 1
    summary["net_excess_vs_index"] = summary["net_return"] - summary["index_return"]
    summary["net_excess_vs_base"] = summary["net_return"] - summary["net_return"].iloc[0]

    output_csv(pd.concat(coef_tables), "validation_coefficients_M0_M5.csv")
    output_csv(pd.concat(scores), "validation_top100_scores.csv")
    output_csv(pd.concat(holdings), "validation_top100_holdings.csv")
    output_csv(monthly, "validation_top100_monthly.csv")
    output_csv(summary, "validation_top100_summary.csv")
    print(f"训练月数：{train['date'].nunique()}；验证月数：{valid['date'].nunique()}")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
