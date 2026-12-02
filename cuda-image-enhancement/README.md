# CUDA Image Enhancement and Edge Analysis

A CUDA C++ project for processing batches of small images with parallel GPU kernels. The application compares GPU output with a sequential CPU reference and saves each processing result as a grayscale PNG.

> **Source acknowledgement:** This project is an adapted and extended version of [Jeyaarikaran's CUDA-at-Scale-Independent-Project](https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project). The original project and its MIT licence notice are retained as required. The median-filter extension and accompanying changes should be reviewed, tested, and understood by the person submitting this work.

## What the program does

The program reads RGB PNG images and produces five outputs for each input:

| Output folder | Operation | Purpose |
|---|---|---|
| `grayscale/` | RGB-to-grayscale | Converts colour pixels to intensity values |
| `gaussian_blur/` | 3 × 3 Gaussian blur | Smooths small intensity variations |
| `sobel_edges/` | Sobel edge detection | Highlights horizontal and vertical gradients |
| `threshold/` | Binary threshold | Separates pixels using a configurable intensity threshold |
| `median_filter/` | 3 × 3 median filter | Removes isolated intensity noise |

The additional median-filter stage is implemented in both the CPU reference and CUDA paths. Each output is compared pixel by pixel between CPU and GPU before the program completes.

## Repository layout

```text
cuda-image-enhancement/
├── dataset/
│   └── README.md
├── scripts/
│   ├── benchmark.py
│   ├── download_dataset.py
│   └── visualize_results.py
├── src/
│   ├── cpu_processing.cpp
│   ├── cpu_processing.h
│   ├── image_processing.cu
│   ├── image_processing.h
│   └── main.cu
├── tests/
│   └── validate_output.py
├── .gitignore
├── LICENSE
├── Makefile
├── README.md
├── requirements.txt
└── run.sh
```

Generated input images, processed images, compiled binaries, and benchmark output are created when the program runs. They are not included in the source repository by default.

## Requirements

- Linux environment with an NVIDIA CUDA-capable GPU
- NVIDIA driver and CUDA Toolkit (`nvcc`)
- C++17-compatible compiler
- GNU Make
- OpenCV development package (`libopencv-dev` and `pkg-config`)
- Python 3.9 or later
- Python packages listed in `requirements.txt`

The supplied build and run scripts target Linux. A hosted notebook can be used only if it provides a compatible NVIDIA GPU and CUDA compiler.

## Setup

Clone your repository and enter its directory:

```bash
git clone https://github.com/sibhiraaj2108/pixelforge-cuda-image-engine.git
cd pixelforge-cuda-image-engine/cuda-image-enhancement
```

Install the system dependencies on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y build-essential make pkg-config libopencv-dev
```

Install the Python packages:

```bash
python3 -m pip install -r requirements.txt
```

Check the GPU and CUDA compiler:

```bash
nvidia-smi
nvcc --version
```

## Build

```bash
make clean
make build
```

The build creates the `image_processor` executable. The Makefile attempts to detect the GPU compute capability using `nvidia-smi`. If automatic detection is unavailable, specify the architecture explicitly, for example:

```bash
make clean
make build CUDA_ARCH=75
```

Replace `75` with the compute capability supported by the GPU being used.

## Run the complete workflow

The workflow prepares the sample dataset, builds the program, executes it, validates the outputs, and creates visualisations:

```bash
bash run.sh
```

The default workflow uses 1,000 images from Scikit-learn's Handwritten Digits dataset, resized to 32 × 32 pixels. The dataset is used as an image-processing input; this project does not train a classifier.

## Run with explicit options

After building and preparing the dataset:

```bash
python3 scripts/download_dataset.py --limit 1000
./image_processor \
  --input dataset/images \
  --output output \
  --results results \
  --operation all \
  --batch-size 100 \
  --threads 256 \
  --threshold 128 \
  --limit 1000
```

Useful command-line options:

| Option | Meaning | Default |
|---|---|---:|
| `--input` | Directory containing input PNG files | `dataset/images` |
| `--output` | Directory for processed images | `output` |
| `--results` | Directory for CSV and device reports | `results` |
| `--operation` | Processing pipeline; currently `all` | `all` |
| `--batch-size` | Number of images handled in one batch | `100` |
| `--threads` | CUDA threads per block | `256` |
| `--threshold` | Binary threshold in the range 0–255 | `128` |
| `--limit` | Maximum number of input images | `1000` |
| `--help` | Displays available options | — |

## Output and validation

For 1,000 input images, a successful full run should write 5,000 processed PNG files: 1,000 for each of the five operations.

The main output directories are:

```text
output/
├── grayscale/
├── gaussian_blur/
├── sobel_edges/
├── threshold/
└── median_filter/
```

Run the independent validation script after a successful default run:

```bash
python3 tests/validate_output.py
```

The validator checks the expected input and output counts, image dimensions and modes, recorded timings, and saved pixel values against a NumPy reference. A passing result is evidence for that specific execution only. Do not report a successful validation until the command has actually completed successfully on your machine.

## Performance experiments

The application records CPU processing time, GPU kernel time, and total GPU processing time per batch in:

```text
results/performance_results.csv
```

Run the workload-size experiment with:

```bash
python3 scripts/benchmark.py
```

The benchmark script evaluates 100, 250, 500, and 1,000 images and writes a summary under `results/benchmarks/`. Actual timings depend on the GPU, driver, CUDA version, CPU, and workload. No performance numbers are claimed in this README.

## Architecture & Processing Pipeline

The application processes images in configurable batches (`--batch-size`) to balance memory usage and GPU utilization:

1. **Image Loading (Host):** Input RGB PNGs are loaded from `--input` using OpenCV.
2. **Host-to-Device Transfer:** Batch pixel buffers are copied from host memory to GPU device memory (`cudaMemcpy`).
3. **Parallel Kernel Execution:** Five CUDA kernels run sequentially on the batch, with each thread mapping to pixel coordinates using configurable block sizes (`--threads`).
4. **Device-to-Host Transfer:** Processed grayscale buffers are copied back to host memory.
5. **CPU Reference & Verification:** The same five operations run sequentially on the CPU, and outputs are compared pixel by pixel against the GPU results.
6. **Output & Logging:** Processed PNGs are saved to `output/<operation>/`, and batch timings (CPU time, GPU kernel time, total GPU time) are written to `results/performance_results.csv`.

## CUDA Kernel & Implementation Details

Each stage uses a dedicated CUDA kernel and a matching CPU reference implementation:

- **Grayscale (`grayscale/`):** Converts 3-channel RGB pixels to single-channel 8-bit intensity values.
- **Gaussian Blur (`gaussian_blur/`):** Applies a 3 × 3 Gaussian smoothing kernel to reduce high-frequency noise.
- **Sobel Edge Detection (`sobel_edges/`):** Computes horizontal ($G_x$) and vertical ($G_y$) gradients using 3 × 3 Sobel operators and combines them into edge magnitudes.
- **Binary Threshold (`threshold/`):** Maps pixel intensities to `0` or `255` based on `--threshold` (default `128`).
- **Median Filter (`median_filter/`):** Reads a 3 × 3 neighbourhood (clamping out-of-bounds coordinates to the nearest valid pixel), sorts the 9 values, and writes the median (5th value) to remove isolated impulse noise.

## Visualization

Generate summary plots and sample image comparisons after running the pipeline:

```bash
python3 scripts/visualize_results.py
```

This script reads `results/performance_results.csv` and sample outputs from `output/` to produce visual comparisons and timing charts under `results/`.

## Troubleshooting

- **`nvcc: command not found`:** Ensure the CUDA Toolkit `bin/` directory is in your `PATH` (e.g. `/usr/local/cuda/bin`).
- **Unsupported GPU architecture error:** Pass your GPU's compute capability explicitly when building, e.g. `make build CUDA_ARCH=75` or `CUDA_ARCH=86`.
- **OpenCV not found during `make build`:** Verify `pkg-config --modversion opencv4` (or `opencv`) works and `libopencv-dev` is installed.
- **Validation fails after changing parameters:** `tests/validate_output.py` expects the default 1,000-image run with `--threshold 128`.

## How the median filter works

For each output pixel, the median-filter kernel reads a 3 × 3 neighbourhood. Coordinates beyond the image boundary are clamped to the nearest valid pixel. The nine intensity values are sorted, and the fifth value is written as the output. The CPU implementation uses the same neighbourhood and border rule so that the two implementations can be compared.

## Limitations

- The current input pipeline expects 32 × 32 PNG images.
- The current command-line interface supports the complete pipeline (`--operation all`), not individual operation selection.
- The implementation uses one CUDA device and does not implement multi-GPU scheduling.
- Timing results for small images can be affected by memory-transfer and kernel-launch overhead.
- The default validation script is configured for the default 1,000-image run and threshold value of 128.

## References

- [Original project](https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project)
- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [OpenCV documentation](https://docs.opencv.org/)
- [Scikit-learn `load_digits` dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [NumPy documentation](https://numpy.org/doc/)

## Licence and attribution

The original MIT licence and copyright notice are retained in `LICENSE`. Review the licence and acknowledge the original project when redistributing or submitting adapted work.
