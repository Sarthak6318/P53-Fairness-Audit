import argparse
import os
import time
import tempfile

import dlib
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import path, seed_all, CFG, log_env
from .models import FairFaceClassifier, DeepFaceClassifier


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        default="data/processed/balanced_manifest.csv"
    )

    parser.add_argument(
        "--detector-model",
        default="models/mmod_human_face_detector.dat"
    )

    parser.add_argument(
        "--output",
        default="data/processed/secondary_predictions.csv"
    )

    args = parser.parse_args()

    seed_all()

    manifest_path = path(args.manifest)
    detector_path = path(args.detector_model)
    output_path = path(args.output)

    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    if not detector_path.exists():
        raise SystemExit(f"Dlib detector checkpoint not found: {detector_path}")

    manifest = pd.read_csv(manifest_path)

    print("Loading common dlib CNN detector...")
    detector = dlib.cnn_face_detection_model_v1(
        str(detector_path)
    )

    print("Loading FairFace...")
    fairface = FairFaceClassifier()

    print("Loading DeepFace...")
    deepface_model = DeepFaceClassifier()

    print("Device:", fairface.device)
    print("Random seed:", CFG["seed"])
    print("Images:", len(manifest))

    results = []
    start_time = time.time()

    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest)
    ):

        result = {
            "image_id": row.image_id,
            "race": row.race,
            "reference_gender": row.gender,
            "detected": False,
            "fairface_prediction": None,
            "deepface_prediction": None,
            "error": None
        }

        try:

            image = dlib.load_rgb_image(row.image_path)
            detections = detector(image, 1)

            if len(detections) == 0:

                result["error"] = "FaceNotDetected"

            else:

                rect = max(
                    detections,
                    key=lambda x: x.confidence
                ).rect

                h, w = image.shape[:2]

                x1 = max(0, rect.left())
                y1 = max(0, rect.top())
                x2 = min(w, rect.right() + 1)
                y2 = min(h, rect.bottom() + 1)

                if x2 <= x1 or y2 <= y1:

                    result["error"] = "InvalidCrop"

                else:

                    crop = Image.fromarray(
                        image[y1:y2, x1:x2]
                    )

                    result["detected"] = True

                    temp_path = None

                    try:

                        with tempfile.NamedTemporaryFile(
                            suffix=".jpg",
                            delete=False
                        ) as temp_file:
                            temp_path = temp_file.name

                        crop.save(temp_path)

                        fair = fairface.predict(temp_path)
                        deep = deepface_model.predict(temp_path)

                        result["fairface_prediction"] = fair["prediction"]
                        result["deepface_prediction"] = deep["prediction"]

                    finally:

                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)

        except Exception as e:

            result["error"] = (
                f"{type(e).__name__}: {str(e)[:200]}"
            )

        results.append(result)

    secondary_results = pd.DataFrame(results)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    secondary_results.to_csv(
        output_path,
        index=False
    )

    runtime = time.time() - start_time

    log_env()

    log_path = path("results/logs/secondary_inference.txt")

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_path.write_text(
        f"seed={CFG['seed']}\n"
        f"images={len(secondary_results)}\n"
        f"detected={int(secondary_results['detected'].sum())}\n"
        f"detection_failures={int((~secondary_results['detected']).sum())}\n"
        f"fairface_predictions={secondary_results['fairface_prediction'].notna().sum()}\n"
        f"deepface_predictions={secondary_results['deepface_prediction'].notna().sum()}\n"
        f"runtime_seconds={runtime:.2f}\n"
    )

    print("\nSECONDARY EXPERIMENT COMPLETED")
    print("Images:", len(secondary_results))
    print("Detected:", secondary_results["detected"].sum())
    print("Detection failures:", (~secondary_results["detected"]).sum())

    print(
        "FairFace predictions:",
        secondary_results["fairface_prediction"].notna().sum()
    )

    print(
        "DeepFace predictions:",
        secondary_results["deepface_prediction"].notna().sum()
    )

    print("Runtime:", round(runtime, 2), "seconds")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
