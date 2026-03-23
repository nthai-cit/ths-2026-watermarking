# Robust Image Watermarking Pipeline

A research-oriented watermarking project for embedding and extracting binary/text watermarks under many image attacks.

The pipeline combines:

- SIFT keypoints for robust ROI localization
- Entropy-based ROI ranking
- SWT + DCT + QIM embedding
- Optional affine correction at extraction
- Bayesian optimization for alpha tuning

## 1. Repository Structure

```text
.
|-- data/
|   |-- host_images/         # input host images
|   `-- watermark/           # input watermark image(s)
|-- models/
|   `-- watermark_pipeline.py
|-- scripts/
|   `-- main.py              # entry script
|-- results/                 # generated outputs
|-- requirements.txt
`-- README.md
```

## 2. Environment Setup

### 2.1 Python version

Recommended: Python 3.10 to 3.12.

### 2.2 Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Input Data Preparation

Place data as follows:

- Host images: `data/host_images/`
- Watermark image: `data/watermark/cict.png`

Notes:

- Host images should be readable by OpenCV (jpg/png/bmp).
- Watermark image should be grayscale-friendly (binary-like image works best).

## 4. How to Run

From project root:

```bash
python scripts/main.py
```

The script will:

1. Load all host images from `data/host_images`.
2. Optionally optimize alpha globally/per-image using Bayesian optimization.
3. Run embedding and extraction under a large set of attacks.
4. Save attacked and recovered outputs.
5. Append/replace per-image sheets in an Excel summary.

## 5. Main Configuration

Edit parameters in `scripts/main.py`:

- `MODE`: `"image"` or `"text"`
- `wm_raw`: watermark image path (image mode)
- `text_input`: watermark text (text mode)
- `alpha`: embedding strength baseline
- `N`: number of selected ROIs
- `seed`: random seed for reproducibility
- `auto_optimize_alpha_global`: enable global BO calibration
- `auto_optimize_alpha_per_image`: enable per-image BO calibration

Important:

- Current default runs with `use_affine_correction=True` in calls to `main(...)` and BO.

## 6. Outputs

### 6.1 Per-host output folders

For each host image named `<host_name>`, outputs are stored in:

- `results/<host_name>/attack/` attacked images
- `results/<host_name>/recover/` recovered watermark images

### 6.2 Global summary files

- `results/watermark_binary.jpg` (binarized/padded watermark preview)
- `results/watermark_evaluation_summary.xlsx`

Excel file behavior:

- One sheet per host image.
- Re-running the same host replaces its sheet.

## 7. Evaluation Metrics

The project reports:

- PSNR: host vs attacked watermarked image quality
- SSIM: structural similarity
- NC: normalized correlation (original vs extracted watermark)
- BER: bit error rate

## 8. Attack Suite

Implemented attacks include:

- JPEG compression (multiple quality levels)
- Salt-and-pepper noise
- Gaussian/median filtering
- Rotation
- Corner/center cropping
- Scaling
- Brightness/contrast changes
- Speckle noise
- Gamma correction
- JPEG2000
- Histogram equalization

## 9. Method Overview

The high-level pipeline in `models/watermark_pipeline.py`:

1. Detect SIFT keypoints on Y channel.
2. Keep keypoints inside a safe annulus region.
3. Build ROI candidates and rank by Shannon entropy.
4. Select non-overlapping ROIs.
5. Embed scrambled watermark bits using SWT + DCT + QIM.
6. Apply attacks.
7. Optionally estimate affine transform and correct geometry.
8. Extract bits with soft voting and reconstruct watermark.

## 10. Reproducibility Tips

- Keep `seed` fixed.
- Keep BO options fixed (`n_trials`, alpha range, thresholds).
- Use bounded versions in `requirements.txt`.
- For paper-grade strict reproducibility, keep a separate lock file (for example, `requirements-lock.txt`) created from your exact environment.

## 11. Troubleshooting

### No images found

If you see no input images found, verify files exist in `data/host_images`.

### SIFT unavailable

Make sure `opencv-contrib-python` is installed (SIFT is provided there).

### Excel write issues

Ensure `openpyxl` is installed and the Excel file is not open in another application during write.

## 12. Suggested Next Steps

- Add `notebooks/` for quick demos and figure generation.
- Add `LICENSE` (MIT or Apache-2.0).
- Add sample data links in `data/` (avoid uploading large datasets).
- Add command-line arguments (argparse) to avoid editing `scripts/main.py` manually.

## 13. Citation

If you use this repository in research, please cite:

- The original paper referenced in the implementation comments.
- This repository (URL + commit hash/version).
