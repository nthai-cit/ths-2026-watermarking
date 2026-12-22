# Reproducing the experimental tables

For manuscript table identifiers, see the [article data guide](../reference/article/README.md). The article data and the inputs required by the report commands serve different purposes.

Start in the directory containing [README.md](../README.md) after installing the core requirements. Choose a short extraction path such as `D:\wm` on Windows. The commands below use PowerShell.

## Rebuild a report from saved observations

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m reproduce.studies list
& $py -m reproduce.studies check
& $py -m reproduce.studies report main
& $py -m reproduce.studies report all
```

The last two commands are alternatives. Choose `main` to review image quality and robustness, or `all` for the full set of statistical reports. Both work offline with the core installation. No image search, embedding benchmark or model download is needed for a report.

The runner prints a unique working directory under `runs/`. Read `status.json` for the groups that completed, `logs/` for the checks and `outputs/` for the result files. A failed assertion stops the run and preserves its logs. A new invocation starts a separate directory. The runner never updates the archives in `reference/`.

## Table index

Replace `main` in the command with any group below. Paths are relative to that run's `outputs/`. In the table, `batch` stands for `review_d_batch/summary/` and `revision` for `review_after_ctf5/revision90/`.

The table numbers match both language versions. The [data index](../reference/article/README.md) links S1 to S31 to the corresponding analyses. These identifiers refer to repository files. Use the group name in the middle column to select a report. Some internal script and working directory names reflect the order in which the studies were developed. They remain fixed so that the archived inputs can be read without changing their paths.

| Current tables | Group | Question and output location |
|---|---|---|
| 5a | `capacity` | Which payload sizes fit a host resized to 256 × 256? See `capacity/table5a.csv` and `selection.csv` in the same folder. |
| 6, 8 to 16, S7 to S10, S22 | `main` | Which strength is selected for each logo, and how does it perform? See `config_d_attacks/`. S7 specifies the attack order and replication counts. |
| 21, 29, 30, S12, S13 | `timing` | How much time does each stage take? See `ctf5_phase2/timing/`. |
| 23, 24, S5, S6, S30 | `baselines` | Compare the proposed method, Hamidi and ReDMark at the specified payloads and PSNR. See `table15_full/paired.csv` and the matched contrasts. |
| 27, S3, S4 | `wavelet` | Compare RDWT and DWT within each matched region size, 368 × 368 and 184 × 184. See `table17/`. |
| 28, S1, S2 | `features` | Compare SIFT, ORB and extraction without geometric correction. See `table18/`. |
| 29 to 31, S11 to S17 | `search` | Compare CTF-5 with the integer grid, alternative searches and held out attacks. See `ctf5_phase2/table29_search.csv`, `replay/` and `heldout/`. |
| 32 | `bands` | Compare carrier bands at equal strength and matched PSNR. Inspect drift by band in `table19/`. |
| 33 | `registration` | Assess the affine models and QIM guided transform selection. See `registration_ablation/`. |
| 35 | `jpeg` | Measure the effect of grid alignment and coefficient drift in `jpeg_grid_D/`. |
| 36, 37, S19 to S21 | `regions` | Vary the number and order of regions and inspect decisions across copies. See `batch` and the results for Tables 36 and 37. |
| 34, S18 | `geometry` | Vary the RANSAC reprojection threshold. See `batch/Table_S18.csv`. |
| 17, 18, S23, S24 | `texture` | Evaluate rotation on the main hosts and additional texture controls. See `batch/texture_*.csv`. |
| 19, 20, S25, S26 | `controls` | Check acceptance counts under positive and negative controls. See `batch/presence_*.csv`. |
| 7, S27 | `perceptual` | Aggregate LPIPS and DISTS by host for full images and crops. See `review_after_ctf5/R3_7_perceptual/summary.csv`. |
| 38, S28 | `text` | Measure bit errors, exact recovery and length errors for the 160 character message. See `revision/summary/`. |
| 25, S29 | `shared` | Use a common geometric reference at 1,024 bits and the quality targets of Figure 16. See `revision/shared/results.csv` and `revision/targets/`. |

### Reading the report outputs

Tables 1 to 3 illustrate the method. Table 4 describes the [input images](../data/manifest.csv). Table 5 gives geometric bounds. The [article index](../reference/article/README.md) identifies the measurements behind each result.

* **Main evaluation.** The main report writes table6.csv for image quality, table8.csv for recovery before attack, table9.csv for individual pairs and table11.csv through table14.csv for selected attacks. The report retains full precision and internal column names. Table 10 uses the host summaries in S22. Table 15 uses S8. For Table 16 select Lena in S9 and follow the [S31 guide](../reference/article/README_S31.md).
* **Published comparisons.** Table 22 uses SSIM on Lena. Table 26 presents NC on Pepper and Jetplane. Consult Table 9 and S9 for the measurements of our system. The reported values from other studies have their own sources. Tables 23 to 25 use the experiments on common hosts. Figure 16 uses the 20 hosts eligible at all three quality targets.
* **Component studies.** The search report writes table29_search.csv. Figures 18 and 19 show the scan and sensitivity results. The regions report writes Table_36.csv and S19 to S21. Table 37 uses the voting results in S21. Figure 11 illustrates the paired patches in Section 4.4.1.
* **Archive convention.** In the frozen base archive, labels 8, 9, 10 and 11 mark the four attack groups now in Tables 11, 12, 13 and 14. Only these archive labels require translation. The public data, study list and main report already use the current numbers. Blank labels remain blank. Repeated measurements, method identifiers and source table numbers from external publications retain their original meaning.

## Interpreting the evidence

* The main protocol uses 30 hosts and two logos. The runner checks the input hashes, 239 attacks, one clean control and the number of realizations in Table S7. Each pair contributes 288 observations. Averaging repeated seeds within each attack and excluding the control leaves 14,340 rows in `config_d_attacks/Table_S9.csv`. Repeated seeds do not add independent hosts.
* `report` reads archived observations. For example, the search report checks the 36 integer strengths from 85 through 120 on each of 60 pairs. The timing report summarizes saved measurements. Rebuilding it does not benchmark the local computer.
* The reports use the available evidence for each study. Baseline reports use saved quality measurements and packed bit streams. The region report uses stored decisions for the variants and retains detailed vote records for D. A fresh region run also checks the newly produced bit streams for the variants. The perceptual report starts from 2,008 scores.
* The [capacity study](capacity.md) uses the proposed codec on resized hosts. Its six reference files are identical to the files in [the article data](../reference/article/Table_5a/). The region count includes hosts without an eligible region. Quality and recovery statistics include only eligible pairs.
* Every study stages its inputs in a private directory. The [record manifest](../reference/records/SHA256.json) identifies each archive by SHA-256. The base archive supplies reference records, pair identities and the attack protocol. Additional input archives supply fixed study designs, host lists and matching targets. Some studies share reference results and use them for comparisons. The launcher defines the exact script order in [reproduce/studies.py](../reproduce/studies.py).

## Fresh runs

A fresh run processes the images for **one named study** before producing its report. Start with a smoke test to check the environment. The following second command launches the full main study and can take substantial time and disk space.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m reproduce smoke
& $py -m reproduce.studies run main --workers 2
```

The main run selects strengths again and compares the resulting trials, quality records and attack results with the archived reference. Inspect `outputs/fresh_main/` for its raw output. In controlled ablations the protocol may fix the D strength, reuse a reference arm or match PSNR separately. The runner preserves these choices. `run all` is disabled to keep the studies independent. The worker setting limits the parallel study pools. Timing measurements depend on the CPU and system load.

### Optional dependencies for fresh runs

The core installation suffices for every `report` command. For a fresh run of `timing`, `baselines`, `shared`, `texture`, `controls` or `perceptual`, first install the [additional packages](../requirements/optional.txt). The timing script reads Windows CPU information. The texture experiments use bundled sample images from scikit-image, scikit-learn and Matplotlib.

```powershell
& $py -m pip install -r requirements/optional.txt
& $py -m pip check
```

**Baselines and common reference.** The following command retrieves the pinned [ReDMark](https://github.com/MahdiShAhmadi/ReDMark/tree/2a14c8a616c1ecd2e569bd0ea321dcf57ad8f990) and [hybrid watermarking](https://github.com/AbhishekChauhan142/Hybrid-Image-Watermarking-DWT-DCT-SIFT/tree/215f42c8404c8bdc3826b238d5a9d936c8bd20f7) files used by the comparison adapters. The adapters read the saved weights through h5py. Check the upstream licenses before redistributing any files.

```powershell
& $py -m reproduce.assets baselines
& $py -m reproduce.assets baselines --check
```

**Perceptual quality.** Use a separate copy of the environment for this study. Install the core and optional requirements there first. The two metric packages use the existing OpenCV and numerical libraries. The commands below avoid installing a second OpenCV distribution. The asset step downloads the VGG16 checkpoint and copies the two metric weight files from their installed packages.

```powershell
& $py -m pip install torch==2.11.0 torchvision==0.26.0
& $py -m pip install --no-deps lpips==0.1.4 DISTS-pytorch==0.1
& $py -m reproduce.assets perceptual
& $py -m reproduce.assets perceptual --check
```

The [asset manifest](../configs/assets.json) lists the expected files, sources and digests. Downloads occur only when explicitly requested. Offline users can place identical files under `assets/` using those relative paths and run the corresponding `--check` command. A checksum mismatch stops preparation. Keep these assets outside the distributed archive. Hardware, numerical libraries and device selection can affect runtime and the last digits of floating point results.
