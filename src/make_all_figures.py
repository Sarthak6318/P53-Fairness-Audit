import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
FIGURES.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", name)

# 1. Overall primary and secondary accuracy
primary = pd.read_csv(TABLES / "main_metrics.csv")
secondary = pd.read_csv(TABLES / "secondary_overall_metrics.csv")

models = ["fairface", "deepface"]
x = np.arange(2)
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

for offset, data, label, column in [
    (-width/2, primary, "Primary", "accuracy"),
    (width/2, secondary, "Secondary", "End_to_end_accuracy")
]:
    vals = []
    for model in models:
        if column == "accuracy":
            row = data[
                (data["model"] == model) &
                (data["race_group"] == "OVERALL")
            ]
            vals.append(float(row.iloc[0][column]))
        else:
            row = data[data["Model"] == model]
            vals.append(float(row.iloc[0][column]))

    ax.bar(x + offset, vals, width, label=label)

ax.set_xticks(x)
ax.set_xticklabels(["FairFace", "DeepFace"])
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.set_title("Primary vs Secondary End-to-End Accuracy")
ax.legend()
save(fig, "primary_secondary_accuracy.png")

# 2. Secondary race-wise FPR and FNR
race = pd.read_csv(TABLES / "secondary_race_metrics.csv")

for metric in ["FPR", "FNR"]:
    fig, ax = plt.subplots(figsize=(9, 5))

    races = sorted(race["Race"].unique())
    x = np.arange(len(races))

    for i, model in enumerate(models):
        subset = race[race["Model"] == model].set_index("Race")
        values = [subset.loc[r, metric] for r in races]
        ax.bar(
            x + (i - 0.5) * 0.35,
            values,
            0.35,
            label=model
        )

    ax.set_xticks(x)
    ax.set_xticklabels(races)
    ax.set_ylabel(metric)
    ax.set_title(f"Secondary Experiment: Race-wise {metric}")
    ax.legend()
    save(fig, f"secondary_race_{metric.lower()}.png")

# 3. Detection coverage
coverage = pd.read_csv(
    TABLES / "secondary_race_coverage.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(coverage["race"], coverage["Coverage"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Detection coverage")
ax.set_title("Secondary Detector Coverage by Race")
save(fig, "secondary_race_detection_coverage.png")

# 4. Secondary fairness gaps
gaps = pd.read_csv(
    TABLES / "secondary_fairness_gaps.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))
for model in models:
    subset = gaps[gaps["Model"] == model]
    ax.plot(
        subset["Metric"],
        subset["Absolute_gap"],
        marker="o",
        label=model
    )

ax.set_ylabel("Highest rate - lowest rate")
ax.set_title("Secondary Fairness Gaps")
ax.legend()
save(fig, "secondary_fairness_gaps.png")

# 5. Ablation comparison
ablation = pd.read_csv(TABLES / "ablation_comparison.csv")

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(models))
width = 0.35

ax.bar(
    x - width/2,
    [ablation[ablation.Model == m]["Primary_accuracy"].iloc[0]
     for m in models],
    width,
    label="Primary"
)

ax.bar(
    x + width/2,
    [ablation[ablation.Model == m]["Secondary_end_to_end_accuracy"].iloc[0]
     for m in models],
    width,
    label="Secondary end-to-end"
)

ax.set_xticks(x)
ax.set_xticklabels(["FairFace", "DeepFace"])
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.set_title("Ablation: Original vs Detection and Cropping")
ax.legend()
save(fig, "ablation_accuracy.png")

print("\nALL AVAILABLE FIGURES GENERATED")
