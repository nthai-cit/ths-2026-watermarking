# Guide to the experimental data

**Robust Semi-Blind Image Watermarking with Adaptive Affine Registration and Region-Specific Bit Permutation**

Multimedia Tools and Applications

Phuong Ngan Truong Nguyen, Son Lam Dang, Tan Pham, Khoa Anh Le, Phuong Bich Dang, Tran Phuong Quang Nguyen, Hai Thanh Nguyen

Corresponding author: Hai Thanh Nguyen, College of Information and Communication Technology, Can Tho University, Can Tho, 900000, Vietnam. Email: nthai.cit@ctu.edu.vn

## Reading the data

The [data index](README.md) maps the 31 data identifiers to the results in Sections 4 and 5. The identifiers label repository files. Both manuscripts use the same table numbers. In S7, S9 and all_conditions.csv, the main_table or table field gives the number of the printed table (11 to 14). Blank entries identify conditions outside the 58 displayed settings. S31 preserves the table numbers of the source publications.

Figure 11 shows the original and marked patches evaluated in Section 4.4.1. Other figure data cover [image diversity](Figure_7.csv) in Figure 7, [systems at matched PSNR](Figure_16.csv) in Figure 16, [quantization steps](Figure_18.csv) in Figure 18 and [sensitivity](Figure_19.csv) in Figure 19.

Use UTF-8 and import identifiers as text to preserve periods and leading zeros. The manifest lists row counts excluding headers, column counts, file sizes and SHA256 digests. Field names and method labels are preserved for reuse. In method identifiers and column prefixes, D denotes the proposed method. Read each table with its guide because BER may be a proportion or a percentage.

| Labels | Contents | Guide |
|---|---|---|
| S1, S2 | Feature matching and keypoint repeatability | [README.md](README.md) |
| S3, S4 | RDWT and DWT with matched regions | [README_S3_S4.md](README_S3_S4.md) |
| S5, S6 | Complete systems at matched payload and image quality | [README_S5_S6.md](README_S5_S6.md) |
| S7 to S10 | Attack parameters, recovery and combined operations | [README_S7_S10.md](README_S7_S10.md) |
| S11 to S17 | Quantization step selection, runtime, sensitivity and additional settings | [README_S11_S17.md](README_S11_S17.md) and [raw records](raw/) |
| S18 to S21 | Registration, region selection, permutations and voting | [README_S18_S21.md](README_S18_S21.md) |
| S22 to S24 | Host variability, additional images and controls | [README_S22_S24.md](README_S22_S24.md) |
| S25, S26 | Logo agreement, tolerance and negative controls | [README_S25_S26.md](README_S25_S26.md) |
| S27 to S29 | Local image quality, text repetition and shared geometric information | [Tables_S27_S29_README.md](Tables_S27_S29_README.md) |
| S30 | Paired comparisons for Tables 23 and 24 | [README_S5_S6.md](README_S5_S6.md) and the explanation below |
| S31 | NC on Lena for CICT and CTU in Table 16 | [README_S31.md](README_S31.md) |

Each label has a corresponding file named Table_S followed by the table number and .csv. Some printed tables summarize selected rows. Related files provide the observations or estimates used in each summary. BER units depend on the file. Consult the guide for each group before comparing values.

## Capacity on resized hosts (Table 5a)

The Table_5a folder covers the 30 hosts resized by area interpolation to 256 × 256. We used nearest neighbor interpolation on the binary CICT and CTU logos. We tested six sizes separately with N = 12, seed 42, inner radius ratio zero and adaptive registration.

* hosts.csv identifies the inputs by digest before and after resizing.
* cases.csv records the 360 combinations of host, logo and side. The selected quantization step is blank for the 94 combinations without an eligible region.
* ctf5_trials.csv records five candidates for each of the 266 combinations with a region. The highest score J determines the selected step. The clean image and rotation by five degrees are also used in this selection.
* runs.csv retains the full grid of four conditions, including empty measurements when no embedding was possible. Of the 1,440 rows, 1,064 contain decoding results. The central mask covers nominally 20% of image area without changing the canvas. A direct read uses stored coordinates.
* summary.csv reports means by logo and pooled means. Select logo = both and attack = none for Table 5a. Count distinct hosts with a region and include all hosts in the mean number of regions. Compute the other means over marked images only. Multiply BER by 100 to obtain the percentages in the article.
* region_selection.csv compares circular and axis aligned selection only. The comparison provides no extraction measurements.

## Results by host and region rule

[Table_36.csv](Table_36.csv) summarizes the region selection and bit order experiments in Section 5.6. [Table_9.csv](Table_9.csv) gives 60 records for the main hosts and both logos before attack. These records use the SIFT measurements from Table S2 with Original_No_Attack. The two logo rows for each host appear side by side in the article. The archive file clean_60.csv also reports the underlying error counts.

## S24 and Figure 7

Table_S24.csv lists 30 main hosts, 20 additional images, ten smoothed variants and two synthetic controls. The printed Table 18 describes the five images in the sparse subset. Credits for the examples in Figure 7 appear in README_S25_S26.md.

## S30 and Tables 23 and 24

Table_S30.csv contains the three unchanged rows from Table_S5.csv with protocol A or B and attack all239. Each row compares two complete systems on 30 hosts. Hamidi denotes our implementation based on [4]. D denotes the proposed method. The column delta_pp gives the comparator BER minus the BER for D in percentage points. The columns ci_low and ci_high give the limits of the paired 95% bootstrap interval. The adjustment in p_holm_18 uses all 18 planned comparisons in Table_S5.csv. The three rows do not represent additional trials. Table S29 reports a separate comparison with common geometric information.
