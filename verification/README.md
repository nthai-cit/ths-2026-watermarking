# Verification of the research package

These checks cover the local revision of the study on robust semi-blind image watermarking. The [study guide](../docs/studies.md) explains how to rebuild statistical reports or run individual experiments. The [data guide](../reference/article/README.md) connects the manuscript tables and figures to the measurements described in Section 4.7.

## Repeat the checks

Start at the repository root with Python 3.12. The first two commands use only the standard library. For the others, install the pinned core environment as described in the [project README](../README.md). Run the commands in a fresh copy before editing the study.

~~~console
python verification/verify_files.py
python scripts/verify_article_data.py
python -m reproduce doctor
python -m unittest discover -s tests -v
python -m reproduce.studies check
python -m reproduce smoke
python verification/checks/boundary.py
~~~

[checksums.json](checksums.json) lists SHA-256 digests of the release files except the digest list itself. The verifier checks the listed paths and ignores extra local files, including new runs. The [article manifest](../reference/article/MANIFEST.csv) records the exact contents of the data directory, including dimensions for the CSV tables. Keep the original line endings when copying these files.

## Checks for the current manuscript

The [numbering check](checks/numbering.log) records the comparison with both compiled manuscripts. It covers all 31 data identifiers, the 17 study groups and the current table and figure numbers. The package and data manifests cover file integrity. They can be verified with the first two commands above.

| Result | Where to check |
|---|---|
| Table 9 | [60 host and logo records](../reference/article/Table_9.csv) |
| Tables 11 to 14 | [S7](../reference/article/Table_S7.csv), [S9](../reference/article/Table_S9.csv) and [condition means](../reference/article/all_conditions.csv) |
| Table 16 | [S31](../reference/article/README_S31.md), using only CICT and CTU measurements |
| Table 36 | [Region selection results](../reference/article/Table_36.csv) |
| Figures 16, 18 and 19 | [PSNR targets](../reference/article/Figure_16.csv), [step profiles](../reference/article/Figure_18.csv) and [sensitivity](../reference/article/Figure_19.csv) |

The numbering update preserved the archived inputs, configuration D and experimental measurements. The region selection CSV was renamed to match the manuscript. Its contents and all other experimental data are unchanged. The saved runtime and codec checks below belong to the earlier local verification. This update did not repeat any embedding, attack, decoding, timing or statistical study. It does not establish public access to the repository.

## Earlier local execution checks

We used an existing Windows AMD64 environment with Python 3.12.10. The logs below refer to a local copy of the code, data and verification scripts. Local workspace paths have been shortened to &lt;repository&gt;.

| Check | Observation |
|---|---|
| [Data inventory](checks/article.log) | 109 files matched the manifest, including S1 through S31. |
| [Runtime and inputs](checks/doctor.log) | Dependencies, SIFT, JPEG, JPEG 2000, constants and the 32 input hashes passed. |
| [Unit tests](checks/tests.log) | All 23 tests passed. |
| [Experiment catalogue](checks/check.log) | The catalogue check passed. |
| [Example](checks/smoke.log) | Both logos reproduced the saved example on host 1.1.08. |
| [Region selection](checks/boundary.log) | The two filters agreed on both boundaries of Eq. (1). |

The [boundary test](checks/boundary.py) supplies synthetic keypoints before grid alignment on a 256 × 256 host with a 64 × 64 logo. The eligible distances were 0.125 and 25.875 pixels. The tests excluded 0, 26 and 26.125 pixels.

These checks do not measure the time needed for a clean installation or repeat the full benchmark. To rebuild the statistical reports from saved measurements, run `python -m reproduce.studies report all`. The [study guide](../docs/studies.md) describes which groups also support new runs from images.
