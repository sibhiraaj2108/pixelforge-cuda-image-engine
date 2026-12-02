import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", default="dataset/images")

    args = parser.parse_args()

    digits = load_digits()

    if not 1 <= args.limit <= len(digits.images):
        parser.error("Invalid dataset size")

    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)

    expected = {
        f"{i:05d}.png" for i in range(args.limit)
    }

    if {p.name for p in target.glob("*.png")} - expected:
        raise RuntimeError("Use a clean dataset directory")

    for i, image in enumerate(digits.images[:args.limit]):

        array = np.rint(
            image * 255.0 / 16.0
        ).astype(np.uint8)

        img = Image.fromarray(array)
        img = img.resize(
            (32, 32), Image.Resampling.BILINEAR
        )
        img.convert("RGB").save(target / f"{i:05d}.png")

    Path("results").mkdir(exist_ok=True)

    summary = (
        "Dataset: Scikit-learn Handwritten Digits\n"
        f"Selected images: {args.limit}\n"
        "Original resolution: 8 x 8\n"
        "Processing resolution: 32 x 32\n"
        "Format: RGB PNG\n"
    )

    Path("results/dataset_information.txt").write_text(summary)

    print(summary)


if __name__ == "__main__":
    main()
