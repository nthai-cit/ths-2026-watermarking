# Registration, regional copies and voting

These CSV files accompany Tables 35, 37 and 38 and data records S18 to S21. Table 9 in the manuscript identifies the 30 hosts and the two quantization steps used per host, one for each logo. The payload is 4,096 distinct bits in a 64 × 64 binary image. The optional text format is outside these experiments.

## Units and pairing

PSNR in dB and SSIM refer to the marked image before attack. BER and rates with the suffix pct are percentages. NC is cosine similarity. A difference in BER is in percentage points. The 239 settings follow Table S7. Each host and logo pair has one clean result and 287 attacked realizations. For a mean over conditions we first average repeated noise realizations within a condition. Conditions receive equal weight unless specified. We average both logos and, where applicable, all ranking seeds within a host. The sampling unit is the host. Standard deviations use the sample formula across host means. In the file of raw counts each realization contributes once.

Delta is the first method minus the second, the reference threshold minus the alternative, or soft minus hard voting. The endpoints lo and hi are the 2.5th and 97.5th percentiles of 20,000 paired resamples of hosts with replacement using NumPy default_rng with seed 20261224. These intervals describe individual mean differences. Counts lower, ties and higher refer to host differences with a tolerance of 1e-10 for ties. The two sided exact sign test omits ties. It assesses the direction of change across hosts. Its null hypothesis differs from a hypothesis about the mean difference. The Holm adjustments are defined separately below. Other comparisons and subgroup intervals are descriptive.

## S18 and Table 35

The threshold in pixels applies to both RANSAC models. We refit the models at each threshold using the same SIFT matches and retain the refinement and selection rules of Algorithm 4. A choice of identity means that the decoder read at stored coordinates without registration. These trials contribute their measured BER and NC.

* Table_S18.csv gives summaries for rotation and shear separately, including raw counts of identity selections. Each row uses 30 hosts. The shear settings here contain no second operation.
* S18_conditions.csv gives the same metrics by angle or shear setting. Matches are accepted correspondences. Inliers are those of the selected fit. Full and identity are percentages of decisions. The remaining decisions use the similarity model. The QIM field records use of the QIM criterion.
* S18_trials.csv gives all 7,800 trials. The fields refs and kp count reference and received keypoints. Partial denotes the similarity model. Errors count mismatched bits out of 4,096.
* S18_contrasts.csv compares 3 pixels with each other threshold. The field bitstreams_changed counts pairs with any change in the extracted sequence. The field holm_family adjusts four tests for the overall mean within each transformation family. For individual settings, the correction covers 40 rotation tests and 64 shear tests separately.

## Table 37 and S19

D retains up to 12 disjoint regions in descending order of luminance entropy. N1, N2 and N3 cap the same list at one, two and three regions. Shared uses the first permutation in every region at both embedding and extraction. Var and Random replace the entropy ranking by luminance variance and random scores at distinct aligned origins. A suffix _one sets the cap to one. Marked images are regenerated for these comparisons using the step selected for D. The trials do not match PSNR. The number of copies is the realized region count, nroi.

* Table_37.csv gives means and standard deviations over the 30 hosts for all nine rows. The hard columns report the corresponding hard decision using the same coefficient observations.
* Table_S19.csv gives the paired differences in image quality and recovery. The minimum number of regions in D is min_n. For N2 versus N1 we retain the 29 hosts that accept a second copy. For N3 versus N2 we retain the 14 hosts that accept a third.
* S19_hosts.csv provides the corresponding host means. S19_conditions.csv includes one additional row for the clean image for each method.
* S19_tests.csv gives the Holm adjustment across the 11 aggregate BER comparisons. The two D versus Shared rows use 29 and 30 hosts, respectively. The comparison with hard voting uses all 30 hosts. Subgroup comparisons of voting rules are outside this family.

## Table S20

Ranking seeds 42 through 51 assign one independent pseudorandom score per distinct aligned position with NumPy default_rng. The order is shared by the two logos within each host for a given ranking seed. The embedding seed stays at 42. Every variant uses the same overlap test.

* Table_S20.csv gives paired BER by aggregation rule. The columns without_one_min and without_one_max give the range of mean differences when omitting one host at a time. The labels all239, outside234 and main58 refer to all settings, those outside the selection objective and those in Tables 11 to 14. The label equal26 gives equal weight to the 26 families in S7. The group noJPEG139 excludes only the 100 default JPEG settings. Other compression and combined settings remain. Center is the mean across four central masks. Shear16 denotes shear alone.
* S20_seeds.csv retains the individual random orders. S20_layouts.csv counts distinct ordered lists and unordered sets of centers for each host. The column d_k is the number of regions in D. The last two columns count layouts matching the number or ordered list of D.
* S20_matched.csv is an exploratory comparison restricted to layouts with the same realized number of regions as D. Copies equal to zero pools all matched counts. Each eligible host contributes once after averaging its eligible seeds. Different alternatives can retain different hosts.

## S21 and Table 38

The decoder restores the bit indices before summing signed scores or hard votes. A zero sum yields 1 in both cases. The same received image, alignment and coefficient observations are used in each pair.

* Table_S21.csv gives results over all 239 settings. Copies equal to zero pools all hosts. The single host with one copy is descriptive only. The printed table omits an interval for this deterministic equality. The columns tie0, first and even give alternative hard BER when a tie yields 0, the first region's bit or an equiprobable choice in expectation. The tie rate is the percentage of bit positions with tied hard votes.
* S21_groups.csv gives results by condition group. The groups can overlap. Fixed and added bits are mean counts per logo, relative to hard voting. Non_tie_changes counts decisions changed outside ties.
* S21_classes.csv reports NC and class specific errors. The metric err_0 is the error rate among original zeros and err_1 is the error rate among original ones. Balanced is their arithmetic mean within each host and logo. The primary BER weights every bit equally.
* S21_counts.csv contains totals for the 17,220 attacked realizations of D. Inputs counts realizations. Ties counts bit decisions. Soft_fixed and soft_added count errors corrected and introduced by switching to soft voting. Their difference equals hard_errors minus errors.
