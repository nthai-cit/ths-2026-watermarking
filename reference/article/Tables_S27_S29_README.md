# Guide to data tables S27 to S29

CSV files use UTF-8 and decimal points. BER, exact recovery and length errors are percentages. Margins are percentage points calculated before rounding. Clean results are separate. Each of 239 attack settings has equal weight after averaging repeated draws within that setting. The outside subset excludes the five settings used in step selection. Confidence intervals use 20,000 paired bootstrap resamples of hosts, retaining both logos when applicable. Intervals are pointwise.

## S27, Table 7 and Figure 11

* Table_S27_hosts.csv contains the 30 hosts and both logos. Area is the union of embedded regions. The outside count compares output pixels with the source, including differences due to color conversion. LPIPS and DISTS are full image distances. Full image RMSE is in Table_S27_scale.csv at block size 1.
* Table_S27.csv contains 21 pairs of disjoint 64 by 64 patches on 16 hosts for each logo. For rows marked paired, maxcoverage64 selects the highest smooth fraction at or above 0.5. contrast64 selects the disjoint patch with the largest mean local deviation in that region. Selection uses the original image. Average within a host before averaging hosts. Rows marked case show kodim16 separately and are excluded from the paired estimates.
* Table_S27_viewport.csv locates the examples. x and y are zero based upper left coordinates. w and h describe the host. Table_S27_scale.csv compares full image RMSE in RGB levels before and after block averaging. It does not measure human visibility.

## S28 and Table 38

The message file contains the exact 160 ASCII bytes without a final newline. It ends midword by design of the fixed length test. The payload is 1,280 data bits in a 4,096 position frame. A uses three copies of each bit followed by 256 zeros and a majority decision. B writes each bit only at the first position of its triplet and fills other positions with zeros. C reads the first position of each decoded triplet of A. It shares the received observations with A. Only A and B require embedding. The number of ones differs between A and B.

Data BER precedes byte parsing. Reading stops at the first zero byte or the end of complete bytes. Exact recovery requires the entire string to match. Early and late indicate shorter and longer strings. Files give summaries, paired differences in the indicated subtraction order, host means, condition means and embedding quality. Counts in the paired file refer to the sign of the host difference.

## S29 and Table 25

The shared reference contains host SIFT data and ordered region centers. D and H denote the primary registration controls Dp and Hp at 1,024 bits. Both use the same reference and registration rule. Dp reads selected regions without secondary refinement. Hp reads the full block grid in an adapted implementation based on Hamidi et al. Each uses its own embedding settings. Fields ending in original give the corresponding full systems from Table 23 for context. Reference bytes count geometry only.

Table_S29.csv and files without targets cover 30 hosts and two logos. The targets files use the same 20 hosts and two logos at each of 38, 40 and 42 dB. Each series includes group means, individual attack settings, paired observations and achieved PSNR. The margin is H minus D. Positive values favor D. Counts of lower BER are by host after averaging logos. The n field counts settings. A setting is not a separate host. Do not pool the 30 host and 20 host series.
