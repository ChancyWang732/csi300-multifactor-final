from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
data = pd.read_csv(
    folder / "csi300_alpha101_factor_panel.csv",
    parse_dates=["date", "entry_date", "exit_date"],
)

factors = ["Alpha101_z"]
target = "next_ret_aligned"
periods = {
    "train": ("2019-01-01", "2023-01-01"),
    "validation": ("2023-01-01", "2024-01-01"),
}

rows = []
for period, (start, end) in periods.items():
    sample = data.loc[data["entry_date"].ge(start) & data["exit_date"].lt(end)]
    sample = sample.loc[sample["common_sample_eligible"].eq(True)]
    for month, cross in sample.groupby("date"):
        cross = cross.dropna(subset=factors + [target]).sort_values("code")
        if len(cross) < 5:
            continue
        for factor in factors:
            x, y = cross[factor], cross[target]
            groups = pd.qcut(x.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            returns = y.groupby(groups, observed=True).mean()
            row = {
                "period": period, "date": month, "factor": factor,
                "n": len(cross), "IC": x.corr(y),
                "Rank_IC": x.rank().corr(y.rank()),
            }
            row.update({f"G{i}": returns.loc[i] for i in range(1, 6)})
            row["G5_minus_G1"] = returns.loc[5] - returns.loc[1]
            rows.append(row)

monthly = pd.DataFrame(rows)
summary = monthly.groupby(["period", "factor"]).agg(
    months=("Rank_IC", "count"),
    mean_IC=("IC", "mean"),
    mean_Rank_IC=("Rank_IC", "mean"),
    std_Rank_IC=("Rank_IC", "std"),
    mean_G5_minus_G1=("G5_minus_G1", "mean"),
).reset_index()
summary["Rank_ICIR"] = summary["mean_Rank_IC"] / summary["std_Rank_IC"].where(
    summary["std_Rank_IC"].gt(0)
)

monthly.to_csv(folder / "alpha101_ic_monthly.csv", index=False, encoding="utf-8-sig")
summary.to_csv(folder / "alpha101_ic_summary.csv", index=False, encoding="utf-8-sig")
print(summary.round(4).to_string(index=False))
