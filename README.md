# Robust Semi-Blind Image Watermarking with Adaptive Affine Registration and Region-Specific Bit Permutation

Phuong Ngan Truong Nguyen, Son Lam Dang, Tan Pham, Khoa Anh Le, Phuong Bich Dang, Tran Phuong Quang Nguyen, Hai Thanh Nguyen<br>
College of Information and Communication Technology, Can Tho University, Vietnam

[Quick start](#quick-start) · [Method](#method) · [Experiments](docs/studies.md) · [Data](reference/article/README.md) · [Verification](verification/README.md)

This repository provides the code and measurements for our study of semi-blind image watermarking. The encoder embeds a binary logo in one or more regions of a host image. The decoder uses a reference record to realign the received image and recover the logo without the original host pixels.

![Pepper under six transformations, with the recovered CTU and CICT logos below each image](docs/pepper-recovery.png)

*The top row shows Pepper after six transformations. The CTU and CICT logos below were recovered from separate embeddings.*

## Quick start

Use **64-bit Python 3.12.10 on Windows**. Open PowerShell in the repository root and run the CPU example.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m reproduce doctor
& $py -m reproduce smoke
```

The example embeds each logo separately in host `1.1.08` and checks recovery before and after three transformations. Before any attack, the decoder should recover both logos with zero bit errors. Open the latest folder in `runs/` to inspect the marked images, recovered logos and metrics.

See the [usage guide](docs/usage.md) for expected scores, environment checks and instructions for your own images.

## Method

**Embedding.** The encoder ranks regions by local entropy. A coarse-to-fine search (CTF-5) selects the quantization step in five trials. Each region carries a complete copy of the logo with its own bit order.

**Extraction.** The decoder matches SIFT features to estimate geometric alignment. If two alignments are eligible, distances to the quantization boundaries guide the choice. The decoder then restores the bit order in each region and combines votes for each bit.

## Reproduce the experiments

The main evaluation covers 30 host images, two logos and 239 attack settings. In the same PowerShell session, list the 17 study groups and rebuild the JPEG grid alignment report from saved measurements.

```powershell
& $py -m reproduce.studies list
& $py -m reproduce.studies report jpeg
```

The [experiment guide](docs/studies.md) explains how to rebuild all reports or repeat a study from images. The [data index](reference/article/README.md) maps results to manuscript tables and figures.

## Repository guide

| Directory | Contents |
|---|---|
| [models](models/) and [configs](configs/) | Encoder, decoder and parameters |
| [data](data/) and [reference](reference/) | Input images, logos and archived measurements |
| [reproduce](reproduce/) and [studies](studies/) | Experiment commands and analyses |
| [scripts](scripts/) and [tests](tests/) | Demonstration, file checks and regression tests |
| [requirements](requirements/) | Core dependencies and optional packages |
| [docs](docs/usage.md) and [verification](verification/) | Guides and verification records |

## Citation and contact

When citing this work, include the authors and title above, the [repository URL](https://github.com/nthai-cit/ths-2026-watermarking) and the commit used for your results.

Corresponding author · [Hai Thanh Nguyen](mailto:nthai.cit@ctu.edu.vn)

## License

The [MIT license](LICENSE) covers the code. The [images and institutional logos](data/README.md) retain their respective terms of use.
