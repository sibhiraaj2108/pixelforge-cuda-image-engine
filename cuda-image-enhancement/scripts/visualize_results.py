from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

results = Path("results")

df = pd.read_csv(results / "performance_results.csv")

if df.empty:
    raise RuntimeError("Empty performance report")

cpu = df["cpu_ms"].sum()
kernel = df["gpu_kernel_ms"].sum()
gpu = df["gpu_total_ms"].sum()

if gpu <= 0:
    raise RuntimeError("Invalid GPU time")

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    ["CPU", "GPU kernels", "GPU total"],
    [cpu, kernel, gpu]
)

ax.bar_label(bars, fmt="%.4f ms", padding=4)
ax.set_ylabel("Execution time (ms)")
ax.set_title(f"CPU vs GPU | Speedup: {cpu/gpu:.3f}x")
ax.margins(y=0.18)

fig.tight_layout()
fig.savefig(results / "performance_chart.png", dpi=250)
plt.close(fig)

ops = [
    "grayscale",
    "gaussian_blur",
    "sobel_edges",
    "threshold"
]

images = sorted(Path("dataset/images").glob("*.png"))[:5]

if not images:
    raise RuntimeError("No input images")

fig, axes = plt.subplots(
    len(images), 5,
    figsize=(14, 3*len(images)),
    squeeze=False
)

for i, path in enumerate(images):

    sources = [path] + [
        Path("output") / op / path.name
        for op in ops
    ]

    for j, source in enumerate(sources):

        with Image.open(source) as im:
            axes[i, j].imshow(
                im, cmap="gray", vmin=0, vmax=255
            )

        axes[i, j].axis("off")

        if i == 0:
            axes[i, j].set_title(
                (["Original"] + ops)[j]
            )

fig.tight_layout()
fig.savefig(results / "image_comparison.png", dpi=250)
plt.close(fig)

print("Visualization completed")
