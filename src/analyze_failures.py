import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)

primary = pd.read_csv(DATA / "predictions.csv")
secondary = pd.read_csv(DATA / "secondary_predictions.csv")

merged = primary.merge(
    secondary,
    on="image_id",
    suffixes=("_primary", "_secondary"),
    validate="one_to_one"
)

if len(merged) != len(primary):
    raise ValueError("Primary and secondary image matching failed.")

rows = []
failure_rows = []

for model in ["fairface", "deepface"]:

    pcol = f"{model}_prediction_primary"
    scol = f"{model}_prediction_secondary"

    reference = merged["reference_gender_primary"]
    detected = merged["detected"].astype(bool)

    primary_valid = merged[pcol].notna()
    secondary_valid = detected & merged[scol].notna()

    primary_correct = (
        merged[pcol] == reference
    ) & primary_valid

    secondary_correct = (
        merged[scol] == reference
    ) & secondary_valid

    primary_accuracy = primary_correct.sum() / len(merged)

    conditional_accuracy = (
        secondary_correct.sum() / secondary_valid.sum()
        if secondary_valid.sum() else np.nan
    )

    end_to_end_accuracy = (
        secondary_correct.sum() / len(merged)
    )

    rows.append({
        "Model": model,
        "Matched_images": len(merged),
        "Primary_accuracy": primary_accuracy,
        "Secondary_conditional_accuracy": conditional_accuracy,
        "Secondary_end_to_end_accuracy": end_to_end_accuracy,
        "Accuracy_change_percentage_points":
            (end_to_end_accuracy - primary_accuracy) * 100,
        "Detection_failures": int((~detected).sum())
    })

    both_valid = primary_valid & secondary_valid

    failure_rows.append({
        "Model": model,
        "Images": len(merged),
        "Primary_errors": int((~primary_correct).sum()),
        "Secondary_errors": int((~secondary_correct).sum()),
        "Correct_primary_wrong_secondary": int(
            (primary_correct & ~secondary_correct).sum()
        ),
        "Wrong_primary_correct_secondary": int(
            (~primary_correct & secondary_correct & both_valid).sum()
        ),
        "Both_wrong": int(
            (~primary_correct & ~secondary_correct & both_valid).sum()
        ),
        "Detection_failures": int((~detected).sum())
    })

ablation = pd.DataFrame(rows)
failures = pd.DataFrame(failure_rows)

ablation.to_csv(
    OUT / "ablation_comparison.csv", index=False
)

failures.to_csv(
    OUT / "failure_analysis_summary.csv", index=False
)

race_rows = []

for race, group in merged.groupby("race_primary"):

    detected = group["detected"].astype(bool)

    for model in ["fairface", "deepface"]:

        pcol = f"{model}_prediction_primary"
        scol = f"{model}_prediction_secondary"

        ref = group["reference_gender_primary"]

        p_correct = group[pcol] == ref
        s_correct = group[scol] == ref

        race_rows.append({
            "Race": race,
            "Model": model,
            "Samples": len(group),
            "Detection_failures": int((~detected).sum()),
            "Primary_errors": int((~p_correct).sum()),
            "Secondary_errors": int(
                (~s_correct | ~detected).sum()
            ),
            "Correct_primary_wrong_secondary": int(
                (p_correct & ~s_correct & detected).sum()
            ),
            "Wrong_primary_correct_secondary": int(
                (~p_correct & s_correct & detected).sum()
            )
        })

pd.DataFrame(race_rows).to_csv(
    OUT / "failure_analysis_by_race.csv", index=False
)

print("ABLATION AND FAILURE ANALYSIS COMPLETED")
print("\nAblation:")
print(ablation.to_string(index=False))
print("\nFailure summary:")
print(failures.to_string(index=False))
print("\nFailure analysis by race:")
print(pd.DataFrame(race_rows).to_string(index=False))
