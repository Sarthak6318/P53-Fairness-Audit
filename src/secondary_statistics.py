import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAPS = 1000

primary = pd.read_csv(DATA / "predictions.csv")
secondary = pd.read_csv(DATA / "secondary_predictions.csv")

rng = np.random.default_rng(SEED)

def calc_fpr_fnr(group, model):
    y = group["reference_gender"]
    p = group[f"{model}_prediction"]

    tp = ((y == "Female") & (p == "Female")).sum()
    tn = ((y == "Male") & (p == "Male")).sum()
    fp = ((y == "Male") & (p == "Female")).sum()
    fn = ((y == "Female") & (p == "Male")).sum()

    return (
        fp / (fp + tn) if fp + tn else np.nan,
        fn / (fn + tp) if fn + tp else np.nan
    )

ci_rows = []

for model in ["fairface", "deepface"]:
    valid_all = secondary.dropna(
        subset=[f"{model}_prediction"]
    )

    for race, group in valid_all.groupby("race"):
        if len(group) == 0:
            continue

        estimates = {"FPR": [], "FNR": []}

        for _ in range(BOOTSTRAPS):
            sample = group.iloc[
                rng.integers(0, len(group), len(group))
            ]

            fpr, fnr = calc_fpr_fnr(sample, model)
            estimates["FPR"].append(fpr)
            estimates["FNR"].append(fnr)

        fpr, fnr = calc_fpr_fnr(group, model)

        for metric, estimate in [
            ("FPR", fpr), ("FNR", fnr)
        ]:
            values = np.asarray(estimates[metric], dtype=float)
            values = values[np.isfinite(values)]

            ci_rows.append({
                "Model": model,
                "Race": race,
                "Metric": metric,
                "Estimate": estimate,
                "CI_Lower": np.quantile(values, 0.025),
                "CI_Upper": np.quantile(values, 0.975),
                "Bootstrap_iterations": BOOTSTRAPS,
                "Seed": SEED
            })

pd.DataFrame(ci_rows).to_csv(
    OUT / "secondary_confidence_intervals.csv",
    index=False
)

# Paired comparison: primary vs secondary
paired_rows = []

for model in ["fairface", "deepface"]:

    pcol = f"{model}_prediction"

    merged = primary[
        ["image_id", "reference_gender", pcol]
    ].merge(
        secondary[["image_id", pcol, "detected"]],
        on="image_id",
        suffixes=("_primary", "_secondary")
    )

    valid = merged.dropna(
        subset=[f"{pcol}_primary", f"{pcol}_secondary"]
    )

    valid = valid[valid["detected"].astype(bool)]

    y = valid["reference_gender"]
    primary_correct = (
        valid[f"{pcol}_primary"] == y
    )
    secondary_correct = (
        valid[f"{pcol}_secondary"] == y
    )

    a = int((primary_correct & ~secondary_correct).sum())
    b = int((~primary_correct & secondary_correct).sum())

    table = [[0, a], [b, 0]]
    test = mcnemar(table, exact=True)

    paired_rows.append({
        "Model": model,
        "Matched_detected_images": len(valid),
        "Primary_correct_secondary_wrong": a,
        "Primary_wrong_secondary_correct": b,
        "McNemar_statistic": float(test.statistic),
        "P_value": float(test.pvalue),
        "Seed": SEED
    })

pd.DataFrame(paired_rows).to_csv(
    OUT / "primary_secondary_mcnemar.csv",
    index=False
)

print("SECONDARY STATISTICS COMPLETED")
print("Bootstrap seed:", SEED)
print("Bootstrap iterations:", BOOTSTRAPS)
print("\nConfidence intervals:")
print(pd.DataFrame(ci_rows).to_string(index=False))
print("\nPaired comparisons:")
print(pd.DataFrame(paired_rows).to_string(index=False))
