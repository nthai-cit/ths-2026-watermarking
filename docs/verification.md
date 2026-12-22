# Verification notes

## Checking the manuscript references

The [data index](../reference/article/README.md) links the reported results to the measurements described in Section 4.7. Use Table 9 to identify a host and logo, S7 to identify the operation and S9 to find the corresponding measurements. In the public data the fields main_table and table identify Tables 11 to 14. S31 preserves source identifiers from external publications separately.

The [verification record](../verification/README.md) distinguishes file checks for the current package from earlier execution checks. Inventory checks use saved files and do not execute the watermarking pipeline.

## Scope

The small example checks the main image codec for host `1.1.08` and two independent 64 × 64 payloads. It uses the same image dimensions, codec parameters and input bytes as the stored configuration D runs. It does not estimate average performance or reproduce the full attack study.

## Parameters and reference records

[The protocol file](../configs/paper_d.json) records the example settings. The maximum region count is 12 and the inner radius ratio is zero. Region permutations use seed 42 plus the zero-based region rank. The 4,096 bits occupy 2,048 positions in each of HL and LH within a 184 × 184 region.

The search evaluates the unmodified marked image, JPEG at qualities 70 and 50, salt and pepper noise at 0.05, rotation by 5 degrees and a central square mask at nominal 25 percent. Every candidate reuses noise seed 20261218. The example evaluation uses seed 1001 for salt and pepper noise. The implementation preserves the sampling convention documented in data table S7.

For each logo the saved search evaluated 85, 102, 120, 94 and 89 in that order. A tie retains the first maximum. The example computes its own sequence. [The reference file](../reference/smoke.json) contains an extract of the saved quality, candidate and decoding records, independent of any new package run.

| Quantity | Comparison rule |
|---|---|
| Input files | SHA256 of encoded file bytes |
| Selected strength, region count, candidate order and error counts | Exact equality |
| Marked image | SHA256 of decoded BGR array bytes in row-major order, before saving as PNG |
| Recovered logo | SHA256 of the uint8 array of zeros and ones, before display scaling |
| PSNR, SSIM and objective values | Absolute difference at most 1e-10 for this example |

The original file-based demo rounds metrics for the workbook. The regression check uses unrounded values. Platform or codec changes can affect byte comparisons. Investigate differences before drawing conclusions from rounded scores.

## Source provenance

[source_map.csv](source_map.csv) lists the hashes of the four implementation files and four unit test modules. The first hash column records the implementation versions reported in data table S11. Test files have no S11 entry. The next two columns describe the working files before formatting and the files in this package. The pipeline had already received explanatory comments after the S11 snapshot.

Executable syntax trees were compared under CPython 3.12 after excluding module, class and function docstrings and source locations. All eight packaged files matched their working counterparts. The four implementation files also matched the available S11 sources under this comparison. The new verification utilities are separate from the codec.

## Table 5a checks

See the [capacity guide](capacity.md). The main smoke test uses the original host resolution. The capacity check resizes hosts to 256 × 256 and separately verifies the case with no eligible region. The two checks have different denominators and reference data.

## If a check fails

* **Wheel or version error.** Verify 64-bit Windows, CPython 3.12 and the environment used by pip. Start with an empty virtual environment. Keep only the locked OpenCV distribution.
* **Input hash mismatch.** Extract the original image file again. The manifest uses encoded bytes, including the original compression.
* **Regression difference.** Inspect `metrics.json` and each logo's `trials.json` in the new run directory. Compare the search order and input hashes first. Keep the saved reference unchanged.
* **No Excel output.** The small check writes JSON and PNG files. The optional directory demo writes the workbook.
