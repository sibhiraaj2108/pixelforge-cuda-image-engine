# Dataset

The dataset is not bundled with this repository. Images are generated locally using `scripts/download_dataset.py`, which loads the **Scikit-learn Handwritten Digits** dataset (`load_digits`) and exports them as 32×32 RGB PNG files.

## Setup & Generation

Run the script from the repository root:

```bash
python scripts/download_dataset.py
```

### Options

- `--limit <N>`: Number of images to generate (default: `1000`, must be between `1` and the total number of available digit images).
- `--output <DIR>`: Output directory for generated PNG files (default: `dataset/images`).

### Output

- Images are saved as zero-padded 5-digit filenames (`00000.png`, `00001.png`, …) in the target directory.
- A summary file is written to `results/dataset_information.txt`.
- Note: The target directory must not contain unexpected `.png` files, or the script will raise an error.
