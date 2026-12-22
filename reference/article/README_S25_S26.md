# Registered logo agreement and the additional examples in Figure 7

The main results appear in Section 4.4.5, Tables 19 and 20. S25 documents the controls and S26 the tolerance analysis.

## What was tested

The extractor is unchanged. The proposed method first returns a binary array without access to the registered logo pixels. For this evaluation only, the output is compared with the registered 64 × 64 binary logo after recovery. For a threshold t expressed in percent, accept if the number of differences is at most floor(4096 × t / 100). The protocol fixed 409 errors at 10% before the negative controls were scored. NC is descriptive. The nine thresholds are a sensitivity analysis.

The main set has 30 hosts and two logos per host. The additional set has 19 of the 20 external hosts. The image color had no eligible region. The two synthetic controls also had no region. These cases are reported in Table S24. Neither the ten smoothed variants nor the two synthetic controls are counted as new hosts in Tables S25 and S26.

## File guide

* Table_S25.csv contains counts and distributions by group and condition. The percentiles describe trials, not uncertainty in a mean. Table S25 in the manuscript reports the median followed by the 5th and 95th percentiles. S25_logos.csv separates the logos. The two constant outputs in the files are diagnostic scores, outside the positive and negative image trials in the printed table.
* S25_trials.csv contains 100,448 decisions, comprising 62,220 records for the main hosts and 38,228 for the additional hosts. The latter include 114 scores computed from archived bit errors for rotation by 30 degrees, JPEG at Q = 80 and the central mask. The clean decoded outputs and corresponding embedding steps agree with the earlier texture experiment on every shared pair. These rows are reused measurements. They are not independent new images.
* Table_S26.csv gives the maximum integer error count, accepted count, percentage and number of hosts with any acceptance for each set, condition and threshold. For a negative control the accepted fraction estimates the false positive rate in that control. The denominator is the number of trials in that row.
* S26_positive_239.csv gives the mean and sample SD of the percentage accepted for each of the 239 main attack settings. We applied the rule to each trial in Table S2, then averaged over noise realizations and logos within each host before summarizing across hosts. The 60 clean cases are separate. The file covers 17,220 attack trials. An acceptance rate cannot in general be obtained by thresholding a mean BER.
* Figure_7_examples.csv identifies the ten displayed inputs by filename, shape and hash of the decoded BGR pixel array, with counts and texture measures from Table S24. The images are displayed at reduced size with their aspect ratios preserved. All 20 additional inputs are listed in Table S24.

## Trial definitions

* clean, rotate30, jpeg80 and mask20 use the corresponding marked image and record, before attack or after one operation. The mask covers a nominal 20% of the original image area.
* unmarked uses the original unmarked host with the record for the target host and logo. other_logo uses the same host carrying the other logo while decoding with the target record. different_host uses each of the other 29 unmarked main hosts with the target record. Of 1,740 comparisons, 772 required resizing to the target dimensions using OpenCV area interpolation.
* wrong_seed varies only the permutation seed. Every marked pair contributes the same 1,000 alternative values from 1000 through 1999, instead of 42. The same coefficient observations are reordered and combined for each seed. The direct decoder cross-check used seeds 1000 and 1999 in both sets and 1500 in the main set. This is a mismatch diagnostic for bit placement. The seed is not a cryptographic credential.
* all_ones and all_zeros compare a constant estimate with the target without decoding any image. Repetition by host is for bookkeeping and provides no extra information. CICT has 641 zeros and CTU has 545. An all-one output has NC equal to the square root of the fraction of ones, up to the stabilizing term in Eq. (28).
* image and watermark identify the target host and logo. For different_host, source is the input host. For other_logo it is the embedded logo when recorded. Fields absent from the original additional records are blank. The column resized flags resizing when applicable. The columns nroi, alpha and seed give the region count, step and trial permutation seed. The fields errors, ber, nc and accepted record the number of incorrect bits, BER in percent, NC and the agreement decision at 10%.

Each host contributes multiple dependent observations. For the incorrect seed analysis, a host event means at least one acceptance over both logos and all 1,000 seeds per logo. With zero events and an independent common probability within a set, the one sided upper bound at 95% is 1 − 0.05^(1/n), where n counts hosts. The estimates are conditional on these images, logos and controls. The additional images were used during development. This evaluation does not establish an operational authentication error rate.

## Figure 7 credits

The ten original image files were taken from the local scikit-image 0.26.0 sample collection. Original provenance and reuse details are given in the [scikit-image data catalog](https://scikit-image.org/docs/0.26.x/api/skimage.data.html). The table follows reading order in Figure 7.

| File | Image credit and source | Reuse information in the catalog |
|---|---|---|
| clock_motion.png | [Stefan van der Walt](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.clock) | Public domain |
| cell.png | [Paul Müller and colleagues](https://doi.org/10.1364/OE.26.010729), [sample record](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.cell) | CC0 |
| retina.jpg | [Mikael Häggström](https://doi.org/10.15347/wjm/2014.008), [sample record](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.retina) | CC0 |
| rocket.jpg | [SpaceX](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.rocket) | Public domain |
| camera.png | [Lav Varshney](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.camera) | CC0 |
| chelsea.png | [Stefan van der Walt](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.chelsea) | CC0 |
| coffee.png | [Rachel Michetti, Pikolo Espresso Bar](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.coffee) | CC0 |
| brick.png | [CC0Textures](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.brick) | CC0 |
| grass.png | [DeviantArt via scikit-image](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.grass) | CC0 |
| gravel.png | [CC0Textures](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.gravel) | CC0 |
