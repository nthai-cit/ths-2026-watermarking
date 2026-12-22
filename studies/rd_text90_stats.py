"""Verify the saved bit streams independently before reporting host-paired estimates."""

from rd_text90 import (
    BASE,
    MSG,
    BITS,
    manifest,
    load,
    writecsv,
    writejson,
    digest,
    ROOT,
    np,
    json,
)
from collections import Counter, defaultdict
import hashlib

S = BASE / "summary"
cat = load(ROOT / "outputs/review_d_batch/summary/attack_catalog.csv")
names = [r["image"] for r in manifest() if r["watermark"] == "cict"]
meta = {r["attack"]: r for r in cat}
clean = "Original_No_Attack"
groups = {
    "clean": [clean],
    "all": list(meta),
    "outside": [a for a, r in meta.items() if r["in_search"] == "0"],
}
for a, r in meta.items():
    groups.setdefault("family_" + r["family"], []).append(a)
for a in ["JPEG_Q80", "Rotate_30deg", "CenterCrop_20%", "SaltPepper_0.05"]:
    groups["example_" + a] = [a]
metrics = ["ber", "exact", "wrong_length", "early", "late"]
M = {}
quality = []
ratios = []
cases = []
hosts = []
cond = []
pairs = []
assert len(groups["outside"]) == 234 and len(meta) == 239
for h in names:
    p = BASE / "full" / "data" / h
    info = json.loads((p / "record.json").read_text())
    assert (
        info["image"] == h
        and info["message"] == MSG
        and info["script"]
        in (
            "c2bf832e57dc331a2dfdcbed354183113150e6a84f85a82289c430627db21928",
            digest((ROOT / "experiments/rd_text90.py").read_bytes()),
        )
    )
    assert info["A"]["ones"] == 3 * info["B"]["ones"] == 3 * BITS.sum()
    assert (
        len(info["trials"]) == 5
        and info["alpha"] == max(info["trials"], key=lambda x: x["J"])["alpha"]
    )
    for arm in "AB":
        quality.append(
            dict(
                image=h, method=arm, alpha=info["alpha"], nroi=len(info["coords"]), **info[arm]
            )
        )
    rows = load(p / "metrics.csv")
    assert len(rows) == 864
    if h in ["House", "kodim16"]:
        pilot = load(BASE / "pilot" / "data" / h / "metrics.csv")
        assert all(row in rows for row in pilot)
    for arm in "ABC":
        r = [z for z in rows if z["method"] == arm]
        assert len(r) == 288 and len(set((z["attack"], z["seed"]) for z in r)) == 288
        if arm == "A":
            order = [(z["attack"], z["seed"]) for z in r]
            received = [z["received"] for z in r]
        else:
            assert order == [(z["attack"], z["seed"]) for z in r]
        if arm == "C":
            assert received == [z["received"] for z in r]
        packed = np.load(p / ("A.npz" if arm == "C" else arm + ".npz"))["bits"]
        assert packed.shape == (288, 512)
        tri = np.unpackbits(packed, axis=1)[:, :4095].reshape(288, -1, 3)
        arr = np.median(tri, axis=-1).astype(np.uint8) if arm == "A" else tri[:, :, 0]
        errs = (arr[:, :1280] != BITS).sum(axis=1)
        texts = np.packbits(arr[:, :1360], axis=1)
        vals = defaultdict(list)
        for i, z in enumerate(r):
            assert hashlib.sha256(packed[i].tobytes()).hexdigest() == z["packed_sha"]
            assert (
                int(z["errors"]) == errs[i]
                and abs(float(z["ber"]) - errs[i] * 100 / 1280) < 1e-10
            )
            text = texts[i].tobytes().split(bytes([0]), 1)[0]
            assert int(z["length"]) == len(text) and int(z["exact"]) == (text == MSG.encode())
            assert int(z["early"]) == (len(text) < 160) and int(z["late"]) == (len(text) > 160)
            assert int(z["wrong_length"]) == (len(text) != 160)
            assert int(z["alpha"]) == info["alpha"] and int(z["nroi"]) == len(info["coords"])
            vals[z["attack"]].append(
                [float(z[m]) * (1 if m == "ber" else 100) for m in metrics]
            )
        assert set(vals) == set(meta) | {clean}
        for a, v in vals.items():
            assert len(v) == (1 if a == clean else int(meta[a]["realizations"]))
            assert sorted(int(z["seed"]) for z in r if z["attack"] == a) == (
                [0] if len(v) == 1 else list(range(1001, 1006))
            )
            M[h, arm, a] = np.mean(v, 0)
            cases.append(
                dict(
                    image=h,
                    method=arm,
                    attack=a,
                    repeats=len(v),
                    **dict(zip(metrics, M[h, arm, a])),
                )
            )
rng = np.random.default_rng(20261224)
idx = rng.integers(0, 30, (20000, 30))
for g, aa in groups.items():
    X = np.array([[[M[h, arm, a] for a in aa] for arm in "ABC"] for h in names]).mean(2)
    for k, arm in enumerate("ABC"):
        for h, row in zip(names, X[:, k]):
            hosts.append(dict(image=h, group=g, method=arm, **dict(zip(metrics, row))))
        cond.append(dict(group=g, method=arm, n=len(aa), **dict(zip(metrics, X[:, k].mean(0)))))
    for k, arm in enumerate("BC", 1):
        for m, metric in enumerate(metrics):
            d = X[:, 0, m] - X[:, k, m]
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            pairs.append(
                dict(
                    group=g,
                    comparison="A-" + arm,
                    metric=metric,
                    delta=d.mean(),
                    low=lo,
                    high=hi,
                    lower=int(sum(d < -1e-10)),
                    tie=int(sum(abs(d) <= 1e-10)),
                    higher=int(sum(d > 1e-10)),
                )
            )
for k, rows in [
    ("quality", quality),
    ("conditions", cases),
    ("hosts", hosts),
    ("summary", cond),
    ("paired", pairs),
]:
    writecsv(S / (k + ".csv"), rows)
for m in "AB":
    print(
        m,
        {
            x: np.mean([v[x] for v in quality if v["method"] == m])
            for x in ["psnr", "ssim", "ones"]
        },
    )
print("alpha", Counter(v["alpha"] for v in quality if v["method"] == "A"))
for r in cond:
    if r["group"] in (
        "all",
        "clean",
        "outside",
        "family_jpeg",
        "family_rotate",
        "family_center",
        "family_average",
        "family_median",
        "family_saltpepper",
        "example_JPEG_Q80",
    ):
        print(r["group"], r["method"], *[round(r[m], 4) for m in metrics[:3]])
for r in pairs:
    if r["group"] == "all" and r["metric"] in ("ber", "exact"):
        print(r)
writejson(
    S / "verified.json",
    dict(
        hosts=len(names),
        embeddings=len(quality),
        decodes=288 * len(quality),
        rows=288 * 30 * 3,
        conditions=len(meta),
        exact_pilot_replays=60,
        seed=20261224,
        bootstrap=20000,
    ),
)
