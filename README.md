# P53 — Fairness Audit of Open Face-Analysis Pipelines

**A Computer Vision Project | CS-UCS532 — Open Challenge**

## 1. Project Overview

This project investigates demographic fairness in automated face-analysis systems, specifically gender classification across different racial groups.

The project evaluates two existing face-analysis models, FairFace and DeepFace, using a balanced subset of the UTKFace dataset. It investigates whether model performance differs across demographic groups and whether face detection and cropping influence these differences.

The project includes two experimental pipelines:

1. **Primary experiment:** Evaluate FairFace and DeepFace using the original UTKFace face images.
2. **Secondary experiment:** Apply a common dlib CNN face detector, crop the detected faces, and evaluate both classifiers on the resulting images.

The objective is to compare classification performance, identify demographic disparities, and investigate the effects of face detection and cropping.

## 2. Dataset

**Dataset:** [UTKFace Dataset](https://susanqq.github.io/UTKFace/)

UTKFace contains face images with associated age, gender and ethnicity annotations.

**Dataset subset used:**
- Total images evaluated: 5,770
- Adult images only (age 18 and above).
- Five race categories: Asian, Black, Indian, Others and White.
- Two gender categories: Female and Male.
- Ten race–gender subgroups.
- 577 images per race–gender subgroup.

The balanced subset was prepared from the original UTKFace dataset.

**Important:** The dataset and image files are not included in this repository. Users must obtain the dataset separately and follow the preparation instructions.

## 3. Models and Baselines

### FairFace

Repository: https://github.com/joojs/fairface

FairFace is an existing face-attribute classification model designed with demographic representation and fairness considerations.

We use its pretrained gender-classification functionality as one of our primary baselines.

### DeepFace

Repository: https://github.com/serengil/deepface

DeepFace is an open-source face-analysis framework. Its gender-analysis functionality is used as the second baseline.

### Common face detector

Detector: dlib CNN face detector.

Checkpoint: `mmod_human_face_detector.dat`

The detector is used in the secondary experiment to identify faces, select the highest-confidence detection and extract a face crop before classification.

## 4. Experimental Methodology

### Experiment 1 — Primary classification experiment

Both models are evaluated on the same 5,770 balanced face images.

The following metrics are investigated:

- Accuracy
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Race-wise performance
- Race–gender subgroup error rates
- Confidence intervals
- Statistical comparison using McNemar's test

### Experiment 2 — Common detector experiment

The same balanced dataset is processed through the dlib CNN face detector.

The procedure is:

1. Load an image.
2. Detect available faces.
3. Select the detection with the highest confidence.
4. Extract its bounding-box crop.
5. Run FairFace and DeepFace on the same crop.
6. Record predictions and detection failures.

The secondary experiment investigates the effects of the common detection and cropping stage on classification performance.

### Ablation study

The primary and secondary pipelines are compared to investigate the effect of adding common face detection and cropping.

### Failure analysis

The project examines:

- Face-detection failures.
- Incorrect gender predictions.
- Differences between primary and secondary predictions.
- Error distributions across racial groups.

## 5. Experimental Results

The following are the results obtained from the completed Colab experiments.

### Overall accuracy

| Model | Primary experiment | Secondary experiment |
|---|---:|---:|
| FairFace | 97.37% | 97.05% |
| DeepFace | 81.23% | 70.75% |

Secondary accuracy is end-to-end accuracy, with detection failures counted as unsuccessful outcomes.

### Detection performance

| Metric | Result |
|---|---:|
| Total images | 5,770 |
| Successfully detected | 5,760 |
| Detection failures | 10 |
| Detection coverage | 99.83% |

The results indicate that FairFace achieved higher overall classification accuracy than DeepFace in both experimental settings.

The secondary experiment also showed a larger reduction in DeepFace accuracy following the addition of the common detection and cropping stage.

Detailed result tables and figures are available in the `results/` directory.

**Note:** FPR/FNR values and their class-positive convention should be taken from the committed evaluation tables rather than inferred from the accuracy results.

## 6. Repository Structure

```text
P53-Fairness-Audit/
│
├── README.md
├── requirements.txt
├── run_all.sh
├── .gitignore
├── CITATION_AND_CREDITS.md
├── AI_DECLARATION_TEMPLATE.md
│
├── configs/
│   └── project.json
│
├── src/
│   ├── common.py
│   ├── models.py
│   ├── audit_dataset.py
│   ├── prepare_subset.py
│   ├── run_inference.py
│   ├── run_secondary.py
│   ├── evaluate.py
│   ├── evaluate_secondary.py
│   ├── secondary_statistics.py
│   ├── analyze_failures.py
│   ├── ablation.py
│   ├── detector_pilot.py
│   ├── make_figures.py
│   └── make_all_figures.py
│
└── results/
    ├── figures/
    ├── tables/
    └── logs/
```

## 7. Installation and Requirements

Python 3.10 or a compatible version is recommended.

Clone the repository:

```bash
git clone https://github.com/Sarthak6318/P53-Fairness-Audit.git

cd P53-Fairness-Audit
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project uses Python libraries for:

- Image processing
- Deep learning inference
- Face detection
- Data analysis
- Statistical evaluation
- Graph generation

## 8. Dataset and Checkpoint Setup

The dataset and model checkpoints are intentionally excluded from GitHub.

Obtain the UTKFace dataset from:

https://susanqq.github.io/UTKFace/

Obtain the FairFace pretrained model from:

https://github.com/joojs/fairface

Obtain the dlib CNN face detector checkpoint from:

http://dlib.net/files/mmod_human_face_detector.dat.bz2

Place the extracted resources in the locations expected by `configs/project.json` and the project scripts.

The DeepFace framework may require additional pretrained weights, which should be downloaded according to its official documentation.

Do not upload datasets or model checkpoints to the repository.

## 9. Reproducing the Experiments

The intended single-command execution is:

```bash
bash run_all.sh
```

The script is designed to execute:

1. Dataset audit.
2. Balanced subset preparation.
3. Primary model inference.
4. Primary evaluation.
5. Secondary detector experiment.
6. Secondary evaluation.
7. Confidence interval and statistical analysis.
8. Ablation and failure analysis.
9. Figure generation.

The random seed used for the project is **42**.

**Reproducibility status:** The scripts have been assembled and shell syntax has been checked. Full fresh-clone execution, including successful reproduction of all result tables, remains to be verified.

## 10. Hardware and Runtime

| Component | Environment |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Framework | Python-based inference |
| Dataset size | 5,770 images |
| Random seed | 42 |

Total execution time for the complete pipeline will be recorded in the execution logs once the fresh-clone reproduction test is performed.

## 11. Credits and References

This project builds upon publicly available research, datasets and implementations.

1. **FairFace:** https://github.com/joojs/fairface
2. **DeepFace:** https://github.com/serengil/deepface
3. **UTKFace:** https://susanqq.github.io/UTKFace/
4. **dlib:** http://dlib.net/

All reused datasets, model checkpoints and third-party implementations are acknowledged. Their original authors retain ownership of their respective work.

See `CITATION_AND_CREDITS.md` for additional attribution.


## 12. Limitations

- The study uses a subset of UTKFace rather than a comprehensive representation of all demographic groups.
- The classification task is limited to binary gender labels provided by the dataset.
- Results depend on the selected pretrained models and their training distributions.
- Face detection and cropping can alter the input received by the classifiers.
- The findings should not be generalised to all face-analysis systems.
- The study measures differences in model predictions against dataset annotations; it does not establish broader social or biological conclusions.

