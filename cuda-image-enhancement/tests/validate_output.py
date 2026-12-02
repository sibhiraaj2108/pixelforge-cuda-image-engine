from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def conv(image, kernel):

    h, w = image.shape
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros((h, w), dtype=np.int32)

    for y in range(3):
        for x in range(3):
            out += padded[y:y+h, x:x+w] * kernel[y][x]

    return out


def reference(rgb):

    gray = (
        77*rgb[:, :, 0] +
        150*rgb[:, :, 1] +
        29*rgb[:, :, 2] + 128
    ) // 256

    blur = (
        conv(gray, [[1,2,1],[2,4,2],[1,2,1]]) + 8
    ) // 16

    gx = conv(blur, [[-1,0,1],[-2,0,2],[-1,0,1]])
    gy = conv(blur, [[-1,-2,-1],[0,0,0],[1,2,1]])

    edge = np.clip(np.abs(gx)+np.abs(gy), 0, 255)

    # Median filter: replicate border pixels, then take the middle of 9 values.
    padded = np.pad(gray, 1, mode="edge")
    windows = [
        padded[y:y + gray.shape[0], x:x + gray.shape[1]]
        for y in range(3) for x in range(3)
    ]
    median = np.median(np.stack(windows, axis=0), axis=0).astype(np.uint8)
    binary = np.where(gray >= 128, 255, 0)

    return {
        "grayscale": gray,
        "gaussian_blur": blur,
        "sobel_edges": edge,
        "threshold": binary,
        "median_filter": median
    }


df = pd.read_csv("results/performance_results.csv")

require(not df.empty, "Empty report")
require(df["images"].sum() == 1000, "Wrong input count")
require(df["mismatched_pixels"].eq(0).all(), "CPU/GPU mismatch")

timings = df[
    ["cpu_ms", "gpu_kernel_ms", "gpu_total_ms"]
].to_numpy()

require(np.isfinite(timings).all(), "Invalid timings")
require(df["gpu_total_ms"].gt(0).all(), "Invalid GPU time")
require(df["cpu_ms"].gt(0).all(), "Invalid CPU time")
require(df["gpu_kernel_ms"].ge(0).all(), "Invalid kernel time")

inputs = sorted(Path("dataset/images").glob("*.png"))

require(len(inputs) == 1000, "Wrong dataset size")

ops = ["grayscale", "gaussian_blur", "sobel_edges", "threshold", "median_filter"]

names = {p.name for p in inputs}

for op in ops:

    actual = {
        p.name for p in (Path("output") / op).glob("*.png")
    }

    require(actual == names, f"Wrong output files: {op}")

mismatches = 0

for i, path in enumerate(inputs):

    with Image.open(path) as im:

        require(im.size == (32, 32), "Invalid input size")

        rgb = np.asarray(
            im.convert("RGB"), dtype=np.int32
        )

    expected = reference(rgb)

    for op in ops:

        with Image.open(Path("output") / op / path.name) as im:

            im.load()

            require(im.size == (32,32), "Wrong output size")
            require(im.mode == "L", "Wrong output mode")

            actual = np.asarray(im)

        mismatches += int(
            np.count_nonzero(actual != expected[op])
        )

    if (i+1) % 100 == 0:
        print(f"Validated {i+1}/1000 images")

status = "PASS" if mismatches == 0 else "FAIL"

summary = (
    "Input images: 1000\n"
    "Output images: 5000\n"
    "C++ CPU/GPU mismatches: 0\n"
    f"Independent NumPy mismatches: {mismatches}\n"
    f"FINAL VALIDATION: {status}\n"
)

Path("results/validation.txt").write_text(summary)

print(summary)

require(mismatches == 0, "Independent validation failed")
