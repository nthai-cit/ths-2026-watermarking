# Robust Semi-Blind Image Watermarking with Adaptive Affine Registration and Region-Specific Bit Permutation

This package contains **configuration D**, 30 host images, the CICT and CTU logos, and the scripts and archived observations for 17 groups of experiments. The [study guide](docs/studies.md) maps the current manuscript tables to commands, input files and output folders.

Start with the CPU example on host `1.1.08`. It searches for the embedding strength separately for each logo, embeds the bits, and recovers them before and after three image transformations.

## Find a result in the manuscript

The [data index](reference/article/README.md) links each analysis to its measurements as described in Section 4.7. Codes S1 to S31 identify files in this repository. The table numbers apply to both manuscripts. Start with the result you want to check.

| Manuscript | Data | How to read it |
|---|---|---|
| Table 5a | [Capacity](reference/article/Table_5a/summary.csv) | Six payload sizes on the resized hosts |
| Table 9 | [Host and logo results](reference/article/Table_9.csv) | Selected step, region count, image quality and recovery before attack |
| Tables 11 to 15 | [Settings](reference/article/Table_S7.csv), [results](reference/article/Table_S9.csv), [groups](reference/article/Table_S8.csv) | Match the attack name across 239 settings. Tables 11 to 14 display 58 of them. |
| Table 16 | [Lena](reference/article/README_S31.md) | Use the CICT and CTU measurements only |
| Tables 23 to 25 | [Paired differences](reference/article/Table_S30.csv), [common reference](reference/article/Table_S29.csv) | Compare complete systems and decoders with the same geometric reference separately |
| Table 36 | [Regional copies](reference/article/Table_36.csv) | Read the region limit together with the observed number of copies |

The reports use the saved inputs in [reference/records](reference/records/). The [study guide](docs/studies.md) explains which report produces each result.

The [verification record](verification/README.md) documents the local checks and explains how to repeat them. Run these commands at the repository root using Python's standard library.

~~~console
python scripts/verify_article_data.py
python verification/verify_files.py
~~~


For the distinction between checking saved outputs and repeating experiments from images, see the [study guide](docs/studies.md).

## Quick start on Windows

Use **64-bit CPython 3.12.10**. Extract the archive, open PowerShell in the directory containing this README and run the following commands. The installation needs access to PyPI or a matching wheel cache. No activation or administrator access is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m reproduce doctor
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m reproduce smoke
```

If the Windows launcher is unavailable, use `python -m venv .venv` after checking `python --version`. The wheel hashes in [the dependency lock](requirements/core-win-py312.txt) target Windows x64 and Python 3.12. Other platforms need their own validated wheel set.

## Reproduce a table

Run these commands from the extracted directory. The first two list the studies and validate the input pairs and attack catalogue. The last one recalculates the JPEG alignment and coefficient drift statistics for Table 35 from archived observations.

```powershell
.\.venv\Scripts\python.exe -m reproduce.studies list
.\.venv\Scripts\python.exe -m reproduce.studies check
.\.venv\Scripts\python.exe -m reproduce.studies report jpeg
```

Use `report all` to rebuild all 17 reports offline. Each invocation creates a separate workspace in `runs/` with logs, status and results. To process images again, see [fresh runs and optional dependencies](docs/studies.md#fresh-runs). The full protocol includes 239 attack conditions. The directory demo below uses a smaller selection.

## Table 5a

Run `python -m reproduce.studies report capacity` to rebuild the table from the saved records in `reference/Table_5a/`. The [capacity guide](docs/capacity.md) describes a four-case image check and a separate command for a full image run. Both use the same configuration D implementation as the main study and select the quantization step separately for each eligible host, logo and size.

## What to expect from the smoke test

The environment check verifies package versions, OpenCV support for SIFT, JPEG and JPEG 2000, protocol constants and all 32 input file hashes. The unit suite contains 23 tests. The smoke test runs one host with each logo and compares the new results with [the saved reference](reference/smoke.json).

| Logo | Selected α | Regions | PSNR (dB) | SSIM | Clean bit errors |
|---|---:|---:|---:|---:|---:|
| CICT | 85 | 3 | 40.7700 | 0.9779 | 0 |
| CTU | 85 | 3 | 40.7505 | 0.9778 | 0 |

PSNR and SSIM compare the marked image with the original host before any attack. Each embedding carries 4,096 distinct bits. The counts below refer to errors in a single recovered logo.

| Condition | CICT | CTU |
|---|---:|---:|
| JPEG, quality 70 | 387 | 393 |
| Salt and pepper, nominal amount 0.05, seed 1001 | 833 | 818 |
| Rotation, 5 degrees | 0 | 0 |

A successful run ends with `PASS  Both logos match the saved example.` Each run creates a new directory under `runs/` with `metrics.json` and separate `cict/` and `ctu/` folders. Each folder contains the five trial records, the marked image and four recovered logos. The example reads the expected values only after both runs finish. See [the verification notes](docs/verification.md) for tolerances and troubleshooting.

## How the method works

1. SIFT points identify candidate regions. The encoder ranks regions by local entropy and aligns their top left corners to the JPEG grid.
2. CTF-5 evaluates five integer strengths for each host and logo. The encoder distributes permuted bits across the HL and LH wavelet bands and quantizes coefficient (1, 1) in each selected 4 × 4 DCT block.
3. The decoder uses reference features to register the received image. When two transforms are eligible, QIM confidence guides the choice. The decoder restores the bit order in each region before combining the votes.

The decoder needs reference SIFT descriptors and keypoints, ordered region positions, the selected strength, payload shape and permutation seed. The original host pixels are not required for extraction. The logo pixels provide the scoring target. See [the worked example](reproduce/example.py) for the exact call sequence.

## Source guide

| File | Purpose |
|---|---|
| [configs/paper_d.json](configs/paper_d.json) | Parameters for the reference example |
| [models/watermark_pipeline.py](models/watermark_pipeline.py) | Region selection, transforms, QIM, extraction, image attacks and metrics |
| [models/ctf5.py](models/ctf5.py) | Candidate order, objective, noise control and tie handling |
| [models/adaptive_affine.py](models/adaptive_affine.py) | Transform validity, model selection and robust refinement |
| [scripts/main.py](scripts/main.py) | Original directory-based demonstration and Excel export |
| [reproduce/](reproduce/) | Environment check and two-logo smoke test |
| [tests/](tests/) | Regression tests for registration, strength selection and CPU batching |
| [data/manifest.csv](data/manifest.csv) | Input identifiers, filenames and SHA256 digests |
| [docs/source_map.csv](docs/source_map.csv) | Source fingerprints for this package and data table S11 |

## Optional directory demo

For the small check above, use `reproduce smoke`. To run the original demonstration on a folder of your own host images, use the following command with an image-only directory. Omitting `--img-dir` processes all 30 included hosts.

```powershell
.\.venv\Scripts\python.exe scripts/main.py --help
.\.venv\Scripts\python.exe scripts/main.py --img-dir "C:\path\to\hosts" --wm-raw data/watermark/cict.png
```

The demo writes attack images, recovered logos and CTF-5 records under `results/<host>/` and a workbook at `results/watermark_evaluation_summary.xlsx`. Reusing a host name replaces its output, including the workbook sheet. Move the results to a separate directory before switching logos. The demo has 62 rows per host, including six aliases, one clean case and 55 distinct attacks. It uses one realization per random condition.

The CLI passes a maximum of 12 regions. When calling the lower level embedding functions directly, pass `N=12` explicitly. Their historical default is 16. Optional Bayesian search and text mode are separate from the configuration D image example.

## Data and license

The [MIT license](LICENSE) covers the project code. See [input provenance](data/README.md) for the included evaluation assets. The software license does not grant rights to third-party images or logos.
