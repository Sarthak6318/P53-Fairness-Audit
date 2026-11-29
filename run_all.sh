#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")"

mkdir -p results/logs results/tables results/figures

exec > >(tee -a results/logs/run_all.txt) 2>&1

echo "=========================================="
echo "P53 FAIRNESS AUDIT"
echo "Complete Reproduction Pipeline"
echo "Random seed: 42"
echo "=========================================="

echo ""
echo "STEP 1: Dataset audit"
python -m src.audit_dataset

echo ""
echo "STEP 2: Prepare balanced subset"
python -m src.prepare_subset

echo ""
echo "STEP 3: Primary inference"
python -m src.run_inference

echo ""
echo "STEP 4: Primary evaluation"
python -m src.evaluate

echo ""
echo "STEP 5: Secondary detector and cropping experiment"
python -m src.run_secondary

echo ""
echo "STEP 6: Secondary evaluation"
python -m src.evaluate_secondary

echo ""
echo "STEP 7: Secondary confidence intervals and paired tests"
python -m src.secondary_statistics

echo ""
echo "STEP 8: Ablation and failure analysis"
python -m src.analyze_failures

echo ""
echo "STEP 9: Generate all figures"
python -m src.make_all_figures

echo ""
echo "=========================================="
echo "PIPELINE COMPLETED"
echo "=========================================="

echo "Tables: results/tables/"
echo "Figures: results/figures/"
echo "Logs: results/logs/"
