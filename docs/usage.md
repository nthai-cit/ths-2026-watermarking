# Running the watermarking software

[Project overview](../README.md) · [Expected results](#expected-results) · [Your own images](#your-own-images) · [Reports](#reports-and-data) · [Source files](#source-files)

Run the commands below in PowerShell from the repository root. If you open another terminal after installation, set `$py = ".\.venv\Scripts\python.exe"` again.

## Installation and tests

Use **64-bit CPython 3.12.10**. In PowerShell, run these commands from the directory containing requirements.txt. The installation needs access to PyPI or a matching wheel cache. No activation or administrator access is required.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m reproduce doctor
& $py -m unittest discover -s tests -v
& $py -m reproduce smoke
```

If the Windows launcher is unavailable, use `python -m venv .venv` after checking `python --version`. The wheel hashes in [the dependency lock](../requirements/core-win-py312.txt) target Windows x64 and Python 3.12. Other platforms need their own validated wheel set.

## Expected results

The environment check verifies package versions, OpenCV support for SIFT, JPEG and JPEG 2000, protocol constants and all 32 input file hashes. The unit suite contains 23 tests. The smoke test runs one host with each logo and compares the new results with [the saved reference](../reference/smoke.json).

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

A successful run ends with `PASS  Both logos match the saved example.` Each run creates a new directory under `runs/` with `metrics.json` and separate `cict/` and `ctu/` folders. Each folder contains the five trial records, the marked image and four recovered logos. The example reads the expected values only after both runs finish. See [the verification notes](verification.md) for tolerances and troubleshooting.

## Your own images

To run the original demonstration on a folder of your own host images, use the following command with an image-only directory. Omitting `--img-dir` processes all 30 included hosts.

```powershell
& $py scripts/main.py --help
& $py scripts/main.py --img-dir "C:\path\to\hosts" --wm-raw data/watermark/cict.png
```

The demo writes attack images, recovered logos and CTF-5 records under `results/<host>/` and a workbook at `results/watermark_evaluation_summary.xlsx`. Reusing a host name replaces its output, including the workbook sheet. Move the results to a separate directory before switching logos. The demo has 62 rows per host, including six aliases, one clean case and 55 distinct attacks. It uses one realization per random condition.

The demonstration uses at most 12 regions. When calling the lower level embedding functions directly, pass `N=12` explicitly. Their historical default is 16. Optional Bayesian search and text mode are separate from the image example.

## Reports and data

The first two commands list the studies and validate the input pairs and attack catalogue. The last one recalculates the JPEG alignment and coefficient drift statistics for Table 35 from archived observations.

```powershell
& $py -m reproduce.studies list
& $py -m reproduce.studies check
& $py -m reproduce.studies report jpeg
```

Use `& $py -m reproduce.studies report all` to rebuild all 17 reports offline. Each invocation creates a separate workspace in `runs/` with logs, status and results. To process images again, see [fresh runs and optional dependencies](studies.md#fresh-runs). The full protocol includes 239 attack conditions. The directory demo above uses a smaller selection.

### Find a measurement

| Manuscript | Data | How to read it |
|---|---|---|
| Table 5a | [Capacity](../reference/article/Table_5a/summary.csv) | Six payload sizes on the resized hosts |
| Table 9 | [Host and logo results](../reference/article/Table_9.csv) | Selected step, region count, image quality and recovery before attack |
| Tables 11 to 15 | [Settings](../reference/article/Table_S7.csv), [results](../reference/article/Table_S9.csv), [groups](../reference/article/Table_S8.csv) | Match the attack name across 239 settings. Tables 11 to 14 display 58 of them. |
| Table 16 | [Lena](../reference/article/README_S31.md) | Use the CICT and CTU measurements only |
| Tables 23 to 25 | [Paired differences](../reference/article/Table_S30.csv), [common reference](../reference/article/Table_S29.csv) | Compare complete systems and decoders with the same geometric reference separately |
| Table 36 | [Regional copies](../reference/article/Table_36.csv) | Read the region limit together with the observed number of copies |

The reports use the saved inputs in [reference/records](../reference/records/). The [study guide](studies.md) explains which report produces each result.

The [verification record](../verification/README.md) documents the local checks and explains how to repeat them. Run these two checks from the repository root with Python 3.12. Both use only the standard library.

~~~powershell
& $py scripts/verify_article_data.py
& $py verification/verify_files.py
~~~

### Capacity study (Table 5a)

Run `& $py -m reproduce.studies report capacity` to rebuild the table from the saved records in `reference/Table_5a/`. The [capacity guide](capacity.md) describes a four-case image check and a separate command for a full image run. Both use the same implementation as the main study and select the quantization step separately for each eligible host, logo and size.

## Encoder and decoder inputs

1. SIFT points identify candidate regions. The encoder ranks regions by local entropy and aligns their top left corners to the JPEG grid.
2. CTF-5 evaluates five integer strengths for each host and logo. The encoder distributes permuted bits across the HL and LH wavelet bands and quantizes coefficient (1, 1) in each selected 4 × 4 DCT block.
3. The decoder uses reference features to register the received image. When two transforms are eligible, QIM confidence guides the choice. The decoder restores the bit order in each region before combining the votes.

The decoder needs reference SIFT descriptors and keypoints, ordered region positions, the selected strength, payload shape and permutation seed. The original host pixels are not required for extraction. The logo pixels provide the scoring target. See [the worked example](../reproduce/example.py) for the exact call sequence.

## Source files

| File | Purpose |
|---|---|
| [configs/paper_d.json](../configs/paper_d.json) | Parameters for the reference example |
| [models/watermark_pipeline.py](../models/watermark_pipeline.py) | Region selection, transforms, QIM, extraction, image attacks and metrics |
| [models/ctf5.py](../models/ctf5.py) | Candidate order, objective, noise control and tie handling |
| [models/adaptive_affine.py](../models/adaptive_affine.py) | Transform validity, model selection and robust refinement |
| [scripts/main.py](../scripts/main.py) | Original directory-based demonstration and Excel export |
| [reproduce/](../reproduce/) | Environment check and two-logo smoke test |
| [tests/](../tests/) | Regression tests for registration, strength selection and CPU batching |
| [data/manifest.csv](../data/manifest.csv) | Input identifiers, filenames and SHA256 digests |
| [docs/source_map.csv](source_map.csv) | Source fingerprints for this package and data table S11 |
