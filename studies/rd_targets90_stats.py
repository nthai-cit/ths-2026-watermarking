"""Recompute Table 25 controls on the Figure 16 hosts from raw packed bits and verify input identity."""

from comparison_inputs import (
    PRE,
    RES,
    ROOT,
    S,
    T,
    archived_image,
    cv2,
    digest,
    fixed_names,
    json,
    load,
    np,
    read_input,
    sha,
    writecsv,
    writejson,
)
import os
from collections import defaultdict

meta = load(ROOT / "outputs/review_d_batch/summary/attack_catalog.csv")
att = ["Original_No_Attack"] + [r["attack"] for r in meta]
assert len(set(att)) == 240
names = fixed_names()
assert len(names) == 20
reps = {x["attack"]: int(x["realizations"]) for x in meta}
reps[att[0]] = 1
groups = {
    "clean": [0],
    "all": list(range(1, 240)),
    "outside": [j + 1 for j, x in enumerate(meta) if x["in_search"] == "0"],
}
for j, x in enumerate(meta):
    groups.setdefault("family_" + x["family"], []).append(j + 1)
summary = []
margins = []
trials = []
quality = []
hostrows = []
idx = np.random.default_rng(20261224).integers(0, 20, (20000, 20))
for g in ["C38", "C40", "C42"]:
    X = np.empty((20, 2, 240, 2))
    for i, n in enumerate(names):
        for j, logo_id in enumerate(["cict", "ctu"]):
            p = T / "full" / g / (n + "_" + logo_id)
            obj = json.loads((p / "record.json").read_text())
            assert obj["script"] in (
                "b9e6bb405bba2c8e6c1866fab2ad9cedacd12b131904ebb3501c1df80322d314",
                sha((ROOT / "experiments/rd_targets90.py").read_bytes()),
            )
            r = load(p / "metrics.csv")
            assert (
                len(r) == 576 and len({(a["method"], a["attack"], a["seed"]) for a in r}) == 576
            )
            if n in ["4.2.05", "4.2.07"]:
                assert all(t in r for t in load(T / "pilot" / g / p.name / "metrics.csv"))
            sid = json.loads((S / "full" / p.name / "record.json").read_text())["refid"]
            assert {t["refid"] for t in r} == {sid}
            y, w = read_input(n, logo_id, 1024)
            psnrs = []
            for k, kind in enumerate(["D", "Hamidi"]):
                part = [a for a in r if a["method"] == kind]
                job = f"{n}_{logo_id}_1024_{kind}_{g}"
                arc = np.load(RES / (job + ".npz"))
                if os.environ.get("WM_MODE") == "run":
                    im = cv2.imread(str(PRE / (job + ".png")), 0)
                    assert digest(im) == str(arc["marked"])
                    psnrs.append(cv2.PSNR(y, im))
                else:
                    record = archived_image(job)
                    assert record["marked_sha256"] == str(arc["marked"])
                    psnrs.append(record["psnr"])
                assert all(abs(float(t["psnr"]) - psnrs[-1]) < 1e-8 for t in part)
                bit = np.unpackbits(np.load(p / (kind + ".npz"))["bits"], axis=1)
                assert np.array_equal(
                    (bit != w.ravel()).sum(1), [int(t["errors"]) for t in part]
                )
                assert list(arc["hashes"].astype(str)) == [t["received"] for t in part]
                d = defaultdict(list)
                for t in part:
                    d[t["attack"]].append(float(t["errors"]) * 100 / 1024)
                for a, tag in enumerate(att):
                    assert len(d[tag]) == reps[tag]
                    X[i, j, a, k] = np.mean(d[tag])
                    if k:
                        v = X[i, j, a, :]
                        trials.append(
                            dict(
                                target=g,
                                image=n,
                                logo=logo_id,
                                attack=tag,
                                D=v[0],
                                H=v[1],
                                margin=v[1] - v[0],
                            )
                        )
            mx = max(abs(z - int(g[1:])) for z in psnrs)
            gap = abs(psnrs[0] - psnrs[1])
            assert max(gap, mx) <= 0.2
            quality.append(
                dict(
                    group=g,
                    image=n,
                    logo=logo_id,
                    refid=sid,
                    psnr_D=psnrs[0],
                    psnr_H=psnrs[1],
                    max_target_gap=mx,
                    gap=gap,
                )
            )
    for tg, items in [*groups.items(), *((t, [i]) for i, t in enumerate(att))]:
        x = X[:, :, items, :].mean((1, 2))
        d = x[:, 1] - x[:, 0]
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        row = dict(
            target=g,
            subset=tg,
            n=len(items),
            D=x[:, 0].mean(),
            H=x[:, 1].mean(),
            margin=d.mean(),
            low=lo,
            high=hi,
            D_lower=int((d > 1e-9).sum()),
            H_lower=int((d < -1e-9).sum()),
        )
        if tg in groups:
            summary.append(row)
            for v, u in zip(names, x):
                hostrows.append(
                    dict(target=g, image=v, subset=tg, D=u[0], H=u[1], margin=u[1] - u[0])
                )
        else:
            margins.append(row)
        if tg in ["all", "outside"]:
            print(g, tg, *[round(z, 4) for z in list(row.values())[3:]])
assert len(trials) == 28800 and len(quality) == 120 and len(margins) == 720
for tag, records in [
    ("results", summary),
    ("attacks", margins),
    ("pairs", trials),
    ("hosts", hostrows),
    ("quality", quality),
]:
    writecsv(T / (tag + ".csv"), records)
writejson(
    T / "verified.json",
    dict(
        hosts=len(names),
        pairs=120,
        decodes=69120,
        verified_pilot_runs=240,
        conditions=239,
        targets=[38, 40, 42],
        max_psnr_gap=max(t["gap"] for t in quality),
        max_target_gap=max(t["max_target_gap"] for t in quality),
        resamples=20000,
        seed=20261224,
    ),
)
