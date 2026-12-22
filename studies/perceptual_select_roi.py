"""Check archive hashes, reconstruct the exact D positions, select crops on the original only."""

from pathlib import Path
import sys
import hashlib
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0, str(root / "experiments"))
from table18_setup import prepare, CODE, cv2, np, check
from external_inputs import source

check()
cv2.setNumThreads(1)
batch = root / "outputs/review_d_batch"
from study_inputs import manifest

paths = {r["image"]: root / r["source_path"] for r in manifest()}
x = pd.read_csv(batch / "summary/texture_inputs.csv")
manifest = []
crops = []
regions = []


def H(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def select(sd, mask, x0, y0, size, r):
    coords = np.arange(0, 184 - size + 1, 8)
    assert coords[-1] == 184 - size
    y, x = np.meshgrid(y0 + coords, x0 + coords, indexing="ij")

    def mean(a):
        return (a[y + size, x + size] + a[y, x] - a[y, x + size] - a[y + size, x]) / (size**2)

    v = mean(sd)
    f = mean(mask)
    for name, idx in [("low", np.argmin(v)), ("high", np.argmax(v))]:
        if size == 184 and name == "high":
            continue
        crops.append(
            dict(
                **r,
                area="roi" if size == 184 else name,
                side=size,
                x=int(x.flat[idx]),
                y=int(y.flat[idx]),
                sd=v.flat[idx],
                fraction=f.flat[idx],
            )
        )


for (group, name), pair in x.groupby(["group", "image"]):
    if group == "synthetic" or pair.iloc[0].nroi == 0:
        continue
    if group == "main":
        imfile = paths[name]
        im = cv2.imread(str(imfile))
    else:
        im, _, _ = source(name, group)
        imfile = here / "originals" / (group + "_" + name + ".png")
        imfile.parent.mkdir(exist_ok=True)
        assert cv2.imwrite(str(imfile), im)
    assert H(im) == pair.iloc[0].source
    ref = None
    for z in pair.itertuples():
        target = here / "marked" / (group + "_" + name + "_" + z.watermark + ".png")
        target.parent.mkdir(exist_ok=True)
        w = (
            cv2.imread(str(CODE / "data" / "watermark" / (z.watermark + ".png")), 0) > 127
        ).astype("uint8")
        plan = prepare(im, w, False)
        marked = plan.render(int(z.alpha))
        assert H(marked) == z.marked, (group, name, z.watermark)
        assert cv2.imwrite(str(target), marked)
        rois = [(int(round(pt.pt[0])) - 92, int(round(pt.pt[1])) - 92) for pt in plan.positions]
        assert len(rois) == z.nroi
        if ref is not None:
            assert ref == rois
        ref = rois
        manifest.append(
            dict(
                group=group,
                image=name,
                logo=z.watermark,
                alpha=int(z.alpha),
                nroi=z.nroi,
                source=str(imfile.relative_to(root)),
                marked=str(target.relative_to(root)),
                sha_src=z.source,
                sha_mark=z.marked,
            )
        )
    lum = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)

    def m(a):
        return cv2.blur(a, (9, 9))

    sd = np.sqrt(np.maximum(0, m(lum * lum) - m(lum) ** 2))
    cutoff = np.quantile(sd[4:-4, 4:-4], 0.25)
    low = sd <= cutoff
    sint = cv2.integral(sd)
    mint = cv2.integral(low.astype("uint8"))
    seen = np.zeros_like(low)
    for j, (x0, y0) in enumerate(rois, 1):
        assert (
            x0 >= 4 and y0 >= 4 and x0 + 184 <= im.shape[1] - 4 and y0 + 184 <= im.shape[0] - 4
        ), (name, x0, y0)
        loc = np.s_[y0 : y0 + 184, x0 : x0 + 184]
        assert not seen[loc].any()
        seen[loc] = 1
        r = dict(group=group, image=name, roi=j, rx=x0, ry=y0, threshold=cutoff)
        regions.append(dict(**r, low_pixels=int(low[loc].sum()), pixels=184**2))
        for size in (64, 128, 184):
            select(sint, mint, x0, y0, size, r)
assert len(manifest) == 118
for data, n in [(manifest, "pairs"), (regions, "regions"), (crops, "crops")]:
    pd.DataFrame(data).to_csv(here / (n + ".csv"), index=False)
print("Verified", len(manifest), "D reconstructions,", len(regions), "ROIs")
p = pd.DataFrame(crops).query("area=='low' and side==64")
print(p.groupby("group").fraction.agg(["size", "min", "mean", "max"]))
for f in [0.5, 0.9, 1.0]:
    print(f, p[p.fraction >= f].groupby("group").image.agg(["size", "nunique"]))
