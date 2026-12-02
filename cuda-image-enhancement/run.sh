#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

mkdir -p results output dataset/images

rm -f results/validation.txt
rm -f results/performance_results.csv
rm -f results/performance_chart.png
rm -f results/image_comparison.png
rm -f results/execution_log.txt

echo "Checking NVIDIA GPU"
nvidia-smi | tee results/nvidia_smi.txt

echo "Checking CUDA compiler"
nvcc --version | tee results/cuda_version.txt

pkg-config --modversion opencv4

echo "Preparing dataset"
python3 scripts/download_dataset.py --limit 1000

echo "Compiling CUDA project"
make clean
make build 2>&1 | tee results/build_log.txt

echo "Executing CUDA kernels"

./image_processor \
    --input dataset/images \
    --output output \
    --results results \
    --operation all \
    --limit 1000 \
    --batch-size 100 \
    --threads 256 \
    --threshold 128 \
    --benchmark \
    2>&1 | tee results/execution_log.txt

echo "Validating output"
python3 tests/validate_output.py

echo "Generating visualizations"
python3 scripts/visualize_results.py

echo "PROJECT EXECUTION COMPLETED SUCCESSFULLY"
