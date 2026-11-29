
import argparse
import re
import pandas as pd

from .common import CFG, path, seed_all, log_env

PATTERN = re.compile(r"^(\d+)_(0|1)_([0-4])_")

GENDER_MAP = {
    0: "Male",
    1: "Female"
}

RACE_MAP = {
    0: "White",
    1: "Black",
    2: "Asian",
    3: "Indian",
    4: "Others"
}

def parse_image(image_path):
    match = PATTERN.match(image_path.name)

    if not match:
        return None

    age, gender, race = map(int, match.groups())

    return {
        "image_id": image_path.name,
        "image_path": str(image_path.resolve()),
        "age": age,
        "gender": GENDER_MAP[gender],
        "race": RACE_MAP[race]
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="data/raw/UTKFace"
    )
    args = parser.parse_args()

    seed_all()

    data_dir = path(args.data_dir)

    if not data_dir.exists():
        raise SystemExit(f"Dataset not found: {data_dir}")

    records = []

    for image_path in data_dir.rglob("*"):
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            result = parse_image(image_path)

            if result:
                records.append(result)

    if not records:
        raise SystemExit("No valid UTKFace images found.")

    df = pd.DataFrame(records).drop_duplicates("image_id")

    output = path("data/processed/utkface_index.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    adult_df = df[df["age"] >= CFG["adult_age_min"]]

    print("Parsed images:", len(df))
    print("Adult images:", len(adult_df))
    print("Under-18 images:", len(df) - len(adult_df))

    print("\nRace x Gender distribution:")
    print(pd.crosstab(df["race"], df["gender"]))

    print("\nAdult Race x Gender distribution:")
    print(pd.crosstab(adult_df["race"], adult_df["gender"]))

    print("\nSaved index:", output)

    log_env()

if __name__ == "__main__":
    main()
