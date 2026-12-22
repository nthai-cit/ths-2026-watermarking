# Evaluation inputs

The 30 host files come from the study's USC-SIPI and Kodak evaluation set. Seven files named `kodim*.png` are Kodak images. The remaining 23 host files belong to the USC-SIPI group used in the manuscript. The two logo files are the CICT and CTU watermark inputs used by the authors.

| Input | Location | Interpretation |
|---|---|---|
| Host images | `host_images/` | Decode at the stored dimensions as OpenCV BGR images |
| CTU (W1) | `watermark/ctu.png` | 64 × 64 grayscale input, threshold above 127 |
| CICT (W2) | `watermark/cict.png` | 64 × 64 grayscale input, threshold above 127 |

[manifest.csv](manifest.csv) gives the exact file SHA256 values. Treat identifiers such as `1.1.08` as strings. The host ID `House` maps to `house.tiff`. Preserve filename case and original file bytes. Re-encoding or resizing an image changes the input to the regression test.

The images and institutional marks retain their respective ownership and terms of use. Check redistribution permissions before publishing the data separately or in a public repository.
