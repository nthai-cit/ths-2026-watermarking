# Quantization step selection in the proposed method

These files accompany Table 21 in Section 4.5 and Tables 29 to 31 and Figures 18 and 19 in Section 5.2. Host images keep their original dimensions. The two logos produce separate observations for each of the 30 hosts. Table S11 specifies the common configuration and software versions.

| File | Contents |
| --- | --- |
| Table_S11.csv | Hardware, code fingerprints, software, random seeds, search rules and objective |
| Table_S12.csv | 540 means over three runs for 60 pairs and nine search configurations. Times in seconds |
| Table_S13.csv | Successes and misses over three timing repetitions. Times include preparation in select and exclude it in loop |
| Table_S14.csv | 2,160 points on the integer grid. The reference maximizes the full score for one pair |
| Table_S15.csv | Sensitivity after repeating selection for each omission. Differences from the complete criterion within each search budget |
| Table_S16.csv | CTF-5 results on eight additional settings. Intervals refer to BER in percent |
| Table_S17.csv | Paired differences by host. Only the two primary sign tests carry adjusted probabilities |
| Figure_18.csv and Figure_19.csv | Profiles across steps and changes under each omission. Figure 19 uses budget 5 and both logos |
| Search_scores.csv and Recovery_scores.csv | Method means for the score replay and recovery at the frozen steps |
| Timing_summary.csv and Timing_robustness.csv | Aggregation by pair using the mean and the median of three repetitions, respectively |
| Sensitivity_pairs.csv | Chosen step and outcomes by pair. J is evaluated with all terms after selection |
| Motion_diagnostic.csv and Motion_projection.csv | Exploratory analysis on three directions and seven filter lengths. The eight settings include only the two horizontal filters of lengths 5 and 9 |

## Reading the results

For Table 21, use CTF-5 and both logos in Timing_summary.csv and convert seconds to milliseconds. For Table 29 use gap and 100 times near in Search_scores.csv, total_s_mean in Timing_summary.csv and BER8 in Recovery_scores.csv. TPE2 denotes two startup trials. TPE10_control uses the full budget for initialization. Random and BO-TPE score estimates average 30 seeds. The three timing repetitions use seeds 42 to 44. The hit rates in S13 may therefore differ from Table 29. Exact matches have gap at most 1e-12. The second target allows a gap up to 0.001, including exact matches. Both are retrospective. Times to a hit are conditional on success.

The raw folder contains the six scores per candidate, individual queries, the frozen choices, individual timing runs, timing trials and separate results for each additional operation. Match records by image, watermark and alpha, adding the method, seed and budget when relevant. The hash of frozen_choices.csv is in S11. The original field ber is a fraction. BER5, BER8, clean in the recovery tables and BER_pct are percentages. In S15 and S17 differences in BER are percentage points. NC and SSIM are unitless. PSNR uses dB. Keep image identifiers as strings.

For the endpoint contrast in Figure 18, subtract BER8 at 120 from BER8 at 85 in S14 within each pair. Average logos within each host, sort hosts by their image identifiers, then sample 30 hosts with replacement in 20,000 draws using NumPy default_rng(20261224). The limits are the 2.5th and 97.5th percentiles of the draw means. The eight settings test new operations on the development hosts. All eight enter the reported mean with equal weights.

# Chọn bước lượng tử trong phương pháp đề xuất

Gói dữ liệu đi kèm Bảng 21, các Bảng 29 đến 31 và Hình 18, 19 ở Mục 4.5 và 5.2. Mỗi ảnh chủ giữ kích thước gốc và được nhúng riêng từng logo.

* S11 ghi cấu hình, phần mềm, trọng số và quy tắc tìm kiếm. S12 ghi thời gian theo từng cặp. S13 ghi số lượt và thời gian đạt từng mức điểm. Thời gian tính bằng giây. Bảng 21 đổi sang mili giây.
* S14 lưu đủ 36 bước nguyên của từng cặp. S15 so sánh từng biến thể với tiêu chí đầy đủ trong cùng ngân sách tìm kiếm. S16 tách kết quả theo tám thiết lập bổ sung. S17 ghi chênh lệch ghép cặp trên 30 ảnh chủ.
* Bảng 29 dùng trung bình 30 hạt giống cho điểm của các phương pháp ngẫu nhiên. S13 dựa trên ba lần đo riêng mỗi cặp. Hai tỷ lệ đạt tiêu chí có thể khác nhau. Thời gian chạm ngưỡng chỉ tính trên lần đạt. Mọi lần chạy đều dùng đủ ngân sách.
* Thư mục raw chứa điểm thành phần, từng lượt truy vấn, các bước đã cố định trước đánh giá, thời gian và kết quả từng phép xử lý. Đọc tên ảnh dưới dạng văn bản. Trường ber là tỷ lệ từ 0 đến 1. BER5, BER8 và BER_pct tính theo phần trăm. Chênh lệch BER tính theo điểm phần trăm.
* Hình 18 dùng số liệu theo bước lượng tử. Hình 19 dùng các dòng có budget bằng 5 và logo bằng both. Tám thiết lập được tính với trọng số bằng nhau trên cùng 30 ảnh chủ. Phân tích mở rộng về làm mờ được lưu riêng.
