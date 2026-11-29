import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "secondary_predictions.csv")

required = [
    "image_id", "race", "reference_gender", "detected",
    "fairface_prediction", "deepface_prediction"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

def metrics(group, model):
    valid = group.dropna(subset=[f"{model}_prediction"])
    y = valid["reference_gender"]
    p = valid[f"{model}_prediction"]

    tp = int(((y == "Female") & (p == "Female")).sum())
    tn = int(((y == "Male") & (p == "Male")).sum())
    fp = int(((y == "Male") & (p == "Female")).sum())
    fn = int(((y == "Female") & (p == "Male")).sum())

    detected = len(valid)
    total = len(group)
    correct = tp + tn

    return {
        "Model": model,
        "Samples": total,
        "Detected": detected,
        "Detection_failures": total - detected,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Conditional_accuracy": correct / detected if detected else np.nan,
        "End_to_end_accuracy": correct / total if total else np.nan,
        "FPR": fp / (fp + tn) if (fp + tn) else np.nan,
        "FNR": fn / (fn + tp) if (fn + tp) else np.nan
    }

overall = []
race_rows = []

for model in ["fairface", "deepface"]:
    overall.append(metrics(df, model))

    for race, group in df.groupby("race"):
        race_rows.append({
            "Race": race,
            **metrics(group, model)
        })

pd.DataFrame(overall).to_csv(
    OUT / "secondary_overall_metrics.csv", index=False
)

pd.DataFrame(race_rows).to_csv(
    OUT / "secondary_race_metrics.csv", index=False
)

coverage = []

for (race, gender), group in df.groupby(
    ["race", "reference_gender"]
):
    detected = int(group["detected"].astype(bool).sum())

    coverage.append({
        "Race": race,
        "Gender": gender,
        "Samples": len(group),
        "Detected": detected,
        "Failures": len(group) - detected,
        "Coverage": detected / len(group)
    })

coverage_df = pd.DataFrame(coverage)
coverage_df.to_csv(
    OUT / "secondary_detection_coverage.csv", index=False
)

race_coverage = (
    df.assign(detected=df["detected"].astype(bool))
      .groupby("race")
      .agg(Samples=("image_id", "size"),
           Detected=("detected", "sum"))
      .reset_index()
)

race_coverage["Coverage"] = (
    race_coverage["Detected"] / race_coverage["Samples"]
)

race_coverage.to_csv(
    OUT / "secondary_race_coverage.csv", index=False
)

gaps = []

for model in ["fairface", "deepface"]:
    part = pd.DataFrame(race_rows)
    part = part[part["Model"] == model]

    for metric in ["FPR", "FNR"]:
        values = part[metric].dropna()
        gaps.append({
            "Model": model,
            "Metric": metric,
            "Highest_rate": values.max(),
            "Lowest_rate": values.min(),
            "Absolute_gap": values.max() - values.min()
        })

pd.DataFrame(gaps).to_csv(
    OUT / "secondary_fairness_gaps.csv", index=False
)

print("SECONDARY EVALUATION COMPLETED")
print("\nOverall metrics:")
print(pd.DataFrame(overall).to_string(index=False))
print("\nRace-wise metrics:")
print(pd.DataFrame(race_rows).to_string(index=False))
print("\nDetection coverage:")
print(coverage_df.to_string(index=False))
print("\nSaved aggregate tables to:", OUT)
