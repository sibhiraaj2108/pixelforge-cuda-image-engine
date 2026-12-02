import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

root = Path("results/benchmarks")
root.mkdir(parents=True, exist_ok=True)

summary = []

for count in (100, 250, 500, 1000):

    folder = root / str(count)
    folder.mkdir(exist_ok=True)

    command = [
        "./image_processor",
        "--input", "dataset/images",
        "--output", str(folder / "output"),
        "--results", str(folder),
        "--limit", str(count),
        "--batch-size", "100",
        "--threads", "256"
    ]

    with (folder / "execution_log.txt").open("w") as log:

        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )

    df = pd.read_csv(folder / "performance_results.csv")

    if df["images"].sum() != count:
        raise RuntimeError("Incorrect benchmark count")

    if not df["mismatched_pixels"].eq(0).all():
        raise RuntimeError("Benchmark validation failed")

    cpu = df["cpu_ms"].sum()
    kernel = df["gpu_kernel_ms"].sum()
    gpu = df["gpu_total_ms"].sum()

    if gpu <= 0:
        raise RuntimeError("Invalid timing")

    summary.append({
        "images": count,
        "cpu_ms": cpu,
        "gpu_kernel_ms": kernel,
        "gpu_total_ms": gpu,
        "speedup": cpu / gpu,
        "gpu_images_per_second": count * 1000 / gpu
    })

report = pd.DataFrame(summary)

report.to_csv(root / "summary.csv", index=False)

print(report.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))

for key, label in [
    ("cpu_ms", "CPU"),
    ("gpu_kernel_ms", "GPU kernels"),
    ("gpu_total_ms", "GPU total")
]:
    ax.plot(
        report["images"],
        report[key],
        marker="o",
        label=label
    )

ax.set_xlabel("Number of images")
ax.set_ylabel("Execution time (ms)")
ax.set_title("CUDA Scalability Benchmark")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("results/scalability_chart.png", dpi=250)
plt.close(fig)
