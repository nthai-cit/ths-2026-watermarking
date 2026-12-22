# Data for the manuscript

This index maps repository files to the tables and figures in both manuscripts. Section 4.7 describes the measurements and the unit of resampling. Select a data identifier to open its CSV file. Download large tables if the browser preview is incomplete. Repeated observations of the same host contribute multiple rows.

The [reading guide](INDEX.md) lists the supporting files and explains how to interpret the observations. The guide for S1 and S2 follows the table below. For the underlying report inputs and commands, see the [study guide](../../docs/studies.md).

| ID | Contents | Rows | Manuscript |
|---|---|---:|---|
| [S1](Table_S1.csv) | Feature matching by condition | 240 | Table 28 |
| [S2](Table_S2.csv) | Individual decoding trials | 17,280 | Table 28 |
| [S3](Table_S3.csv) | Wavelet contrasts by group | 300 | Table 27 |
| [S4](Table_S4.csv) | Wavelet measurements by image | 57,600 | Table 27 |
| [S5](Table_S5.csv) | System comparisons by condition or group | 3,289 | Tables 23 and 24 |
| [S6](Table_S6.csv) | Results by method, host, logo and attack | 208,560 | Tables 23 and 24 |
| [S7](Table_S7.csv) | Attack parameters and processing order | 239 | Tables 11 to 14 |
| [S8](Table_S8.csv) | Recovery by group of operations | 17 | Table 15 |
| [S9](Table_S9.csv) | Recovery by host, logo and condition | 14,340 | Tables 11 to 14 |
| [S10](Table_S10.csv) | Geometric operations combined with JPEG | 16 | Figure 15 |
| [S11](Table_S11.csv) | Software and search settings | 43 | Tables 21 and 29 |
| [S12](Table_S12.csv) | Time by method, budget and input pair | 540 | Tables 21 and 29 |
| [S13](Table_S13.csv) | Time to first attainment of each target | 54 | Table 30 |
| [S14](Table_S14.csv) | Scores over all 36 quantization steps | 2,160 | Figure 18 |
| [S15](Table_S15.csv) | Sensitivity to the scoring conditions | 60 | Figure 19 |
| [S16](Table_S16.csv) | Eight additional processing conditions | 24 | Table 31 |
| [S17](Table_S17.csv) | Paired estimates for search comparisons | 126 | Table 29 |
| [S18](Table_S18.csv) | Registration by reprojection threshold | 10 | Table 34 |
| [S19](Table_S19.csv) | Paired estimates for additional copies | 50 | Table 36 |
| [S20](Table_S20.csv) | Ranking rules and bit permutations | 63 | Table 36 |
| [S21](Table_S21.csv) | Voting decisions by copy count | 4 | Table 37 |
| [S22](Table_S22.csv) | Recovery across hosts by condition | 239 | Table 10 |
| [S23](Table_S23.csv) | Rotation by host group and angle | 30 | Table 17 |
| [S24](Table_S24.csv) | Host characteristics and eligibility | 62 | Table 18 |
| [S25](Table_S25.csv) | Logo agreement and negative controls | 17 | Table 19 |
| [S26](Table_S26.csv) | Acceptance by error tolerance | 153 | Table 20 |
| [S27](Table_S27.csv) | Image quality by host and patch | 92 | Table 7 |
| [S28](Table_S28.csv) | Text recovery by coding rule | 99 | Table 38 |
| [S29](Table_S29.csv) | Decoders with common reference data | 29 | Table 25 |
| [S30](Table_S30.csv) | Complete systems at matched PSNR | 3 | Table 24 |
| [S31](Table_S31.csv) | NC on Lena by operation | 17 | Table 16 |

Additional measurements cover [small hosts](Table_5a/), [individual hosts in Table 9](Table_9.csv) and [region selection in Table 36](Table_36.csv). The [S29 results by target and attack](Table_S29_targets_attacks.csv) give all 239 margins at each quality target.

Table 16 uses only the two proposed NC columns in S31. The [Lena guide](README_S31.md) describes the archived comparison fields. The measurements behind Figures 7, 16, 18 and 19 are linked in the [reading guide](INDEX.md).

Run `python scripts/verify_article_data.py` from the repository root to check the [file manifest](MANIFEST.csv) and the dimensions of the data tables.

# Table S1. Keypoint matching, repeatability and watermark recovery by condition

The first row reports the measurements immediately after embedding. The remaining 239 rows each describe one attack condition. The reference is the original host before embedding. Each of 30 hosts carries the CTU and CICT logos in separate trials. The same quantization step selected with SIFT is used for all three configurations on a given host and logo.

## Reading the columns

* The attack identifier and family specify the transformation. CenterCrop and corner masking replace the indicated square with white pixels. The image dimensions remain unchanged.
* selection equals 1 for the clean image and the five attacks in the embedding strength search. All 234 other rows have selection equal to 0.
* nseeds counts realizations per host and logo. The 12 noise settings each use seeds 1001 through 1005. Other conditions use one realization. trials counts received images per configuration, including all realizations.
* SIFT and ORB identify the features used for both region selection and registration. The unregistered decoder uses the same received images as SIFT and reads the stored coordinates directly.
* NC is normalized correlation. BER_pct is the percentage of incorrect bits out of 4096.
* accepted_pct is the percentage of reference descriptors that pass the nearest neighbor distance ratio test with threshold 0.75. This measures acceptance, not the fraction of geometrically correct matches.
* repeatability_pct is the percentage of visible reference locations paired with a detected location within 3 pixels of the projected position. Each distinct location is used at most once in a maximum cardinality matching. Only reference locations projected inside the search area and outside the mask are visible. The known transformation is used only to evaluate repeatability.
* mean_keypoints counts detected keypoints in the received search area on average. mean_matches and mean_inliers give the mean numbers of accepted descriptor matches and inliers for the selected model. A direct read contributes zero inliers. mean_visible and mean_repeated give the mean numbers of visible and paired reference locations.
* direct counts trials in which the decoder used the stored coordinates because no registration model was accepted. no_visible counts trials with no visible reference location. Such trials are omitted only from repeatability. Both columns contain counts across all realizations.

## Averaging

Rates are calculated per received image before averaging. The mean over realizations for each host, logo and condition is taken first. Within each condition, each host and logo pair with a defined value then contributes equally. Table 28 pools these pair means over the conditions in each group. For repeatability, group means weight each row by the number of valid pairs. All trials with zero visible locations occur in conditions with a single realization. The overall attack mean excludes the first row and includes the 100 JPEG quality levels individually.

# Table S2. Paired observations by host, logo, condition and realization

Each of the 17,280 rows contains the three recovery results for one trial. Of these, 60 describe the marked images before attack. The seed is zero for deterministic conditions. The shared alpha column records the quantization step. For each detector, n is the number of selected embedding regions, refs counts original reference descriptors and kp counts received keypoints after spatial filtering. psnr (dB) and ssim refer to the marked image before attack.

The matches, inliers, visible and repeated fields are the counts underlying the corresponding means in Table S1. The match_pct and repeat_pct fields give the individual acceptance and repeatability percentages. An empty repeat_pct denotes zero visible reference locations. The choice field records the selected model, with partial for similarity, full for full affine and identity for direct reading. The errors field counts incorrect bits. The two registered configurations share attack settings and noise seeds. The unregistered decoder reads the received SIFT image.
