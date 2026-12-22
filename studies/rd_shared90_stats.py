"""Verify every attack margin and reconstruct the shared-reference experiment."""

from comparison_inputs import FULL, RES, ROOT, S, csv, hosts, json, load, np, read_input, sha
from collections import Counter, defaultdict
from rd_core import writecsv, writejson

SUP = ROOT / "new_paper/supplementary"
s5 = load(SUP / "Table_S5.csv")
meta = load(ROOT / "outputs/review_d_batch/summary/attack_catalog.csv")
clean = "Original_No_Attack"
att = [clean] + [r["attack"] for r in meta]
assert len(set(att)) == 240
reps = {m["attack"]: int(m["realizations"]) for m in meta}
reps[clean] = 1
names = sorted(h["host"] for h in hosts)
assert len(names) == 30
ok = {
    (r["protocol"], r["image"]) for r in load(FULL / "matching.csv") if r["host_pass"] == "True"
}
db = {}
with (SUP / "Table_S6.csv").open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        key = tuple(r[k] for k in ("group", "image", "logo", "method", "attack"))
        assert key not in db and int(r["realizations"]) == reps[r["attack"]]
        db[key] = [float(r["ber"]), float(r["nc"])]
assert len(db) == 208560


def find(g, n, logo_id, k, a):
    if (g, n, logo_id, k, a) in db:
        return db[g, n, logo_id, k, a]
    if g == "C38M" and (("C38X", n, logo_id, k, a) in db):
        return db["C38X", n, logo_id, k, a]
    return db["C38", n, logo_id, k, a]


check = []
for r in s5:
    if r["type"] not in ["clean", "condition"]:
        continue
    g, k, a = r["protocol"], r["other"], r["attack"]
    ns = [n for n in names if (g, n) in ok]
    assert len(ns) == int(r["hosts"]), (g, len(ns), r["hosts"])
    X = np.mean(
        [
            [[find(g, n, logo_id, z, a) for z in ("D", k)] for logo_id in ["cict", "ctu"]]
            for n in ns
        ],
        1,
    )
    means = X.mean(0)
    v = X[:, 1, 0] - X[:, 0, 0]
    vals = [*means[:, 0], v.mean(), *means[:, 1]]
    err = max(
        abs(f - float(r[j]))
        for f, j in zip(vals, ["D_ber", "other_ber", "delta_pp", "D_nc", "other_nc"])
    )
    check.append(dict(protocol=g, other=k, attack=a, max_difference=err))
writecsv(S / "audit_S5_S6.csv", check)
print(
    "audit",
    len(check),
    max(r["max_difference"] for r in check),
    Counter(t["protocol"] for t in check if t["max_difference"] > 1e-7),
)
assert len(check) == 13 * 240
X = np.empty((30, 2, 240, 4))
evidence = []
trials = []
dmax = 0
for i, n in enumerate(names):
    for j, logo_id in enumerate(["cict", "ctu"]):
        p = S / "full" / (n + "_" + logo_id)
        z = json.loads((p / "record.json").read_text())
        assert z["script"] in (
            "db8fe843e7b43aee9ee96e8dc799128aeff2c47e7a3b14a78c322fab94bdeff7",
            sha((ROOT / "experiments/rd_shared90.py").read_bytes()),
        )
        y, w = read_input(n, logo_id, 1024)
        data = np.load(p / "geometry.npz")
        assert z["refid"] == sha(b"".join(data[k].tobytes() for k in ("xy", "centers", "des")))
        assert data["des"].shape == (z["sift"], 128)
        rows = load(p / "metrics.csv")
        if n in ("4.2.05", "4.2.07"):
            assert all(r in rows for r in load(S / "pilot" / p.name / "metrics.csv"))
        assert len(rows) == 576 and {r["refid"] for r in rows} == {z["refid"]}
        assert len({(r["attack"], r["seed"], r["method"]) for r in rows}) == 576
        pp = []
        for k, m in enumerate(["D", "Hamidi"]):
            sub = [r for r in rows if r["method"] == m]
            bits = np.unpackbits(np.load(p / (m + ".npz"))["bits"], axis=1)
            assert np.array_equal((bits != w.ravel()).sum(1), [int(r["errors"]) for r in sub])
            arc = np.load(RES / (n + "_" + logo_id + "_1024_" + m + "_A.npz"))
            assert np.array_equal(
                (np.unpackbits(arc["bits"], axis=1) != w.ravel()).sum(1),
                [int(r["original_errors"]) for r in sub],
            )
            assert [r["received"] for r in sub] == list(arc["hashes"].astype(str))
            pp.append(float(sub[0]["psnr"]))
            d = defaultdict(list)
            for r in sub:
                d[r["attack"]].append([float(r["errors"]), float(r["original_errors"])])
            for u, a in enumerate(att):
                assert len(d[a]) == reps[a]
                mean, old = np.mean(d[a], axis=0) * 100 / 1024
                assert abs(old - db["A", n, logo_id, m, a][0]) < 1e-7
                X[i, j, u, k] = mean
                X[i, j, u, k + 2] = old
                if k == 1:
                    trials.append(
                        dict(
                            image=n,
                            logo=logo_id,
                            attack=a,
                            realizations=reps[a],
                            D_primary=X[i, j, u, 0],
                            Hamidi_primary=mean,
                            D_original=X[i, j, u, 2],
                            Hamidi_original=old,
                        )
                    )
        dmax = max(dmax, abs(pp[0] - pp[1]))
        evidence.append(
            {k: z[k] for k in ["image", "logo", "refid", "sift", "nroi", "reference_bytes"]}
            | dict(psnr_D=pp[0], psnr_H=pp[1])
        )
assert len(evidence) == 60 and len(trials) == 14400
assert all(evidence[i]["refid"] == evidence[i + 1]["refid"] for i in range(0, 60, 2))
groups = {
    "clean": [0],
    "all": list(range(1, 240)),
    "outside": [i + 1 for i, r in enumerate(meta) if r["in_search"] == "0"],
}
for i, r in enumerate(meta):
    groups.setdefault("family_" + r["family"], []).append(i + 1)
rng = np.random.default_rng(20261224)
indices = rng.integers(0, 30, (20000, 30))


def row(tag, idx):
    x = X[:, :, idx, :].mean((1, 2))
    a, b, c, d = x.mean(0)
    diff = x[:, 1] - x[:, 0]
    lo, hi = np.quantile(diff[indices].mean(1), [0.025, 0.975])
    pos = int((diff > 1e-9).sum())
    neg = int((diff < -1e-9).sum())
    return dict(
        group=tag,
        n=len(idx),
        D=a,
        H=b,
        margin=b - a,
        low=lo,
        high=hi,
        D_lower=pos,
        ties=30 - pos - neg,
        H_lower=neg,
        D_original=c,
        H_original=d,
    )


result = [row(g, v) for g, v in groups.items()]
writecsv(S / "quality.csv", evidence)
writecsv(S / "results.csv", result)
writecsv(S / "attacks.csv", [row(a, [i]) for i, a in enumerate(att)])
writecsv(S / "pairs.csv", trials)
print("max gap", dmax)
for r in result:
    if r["group"] in [
        "clean",
        "all",
        "outside",
        "family_jpeg",
        "family_center",
        "family_shear_16",
        "family_rotate",
        "family_median",
        "family_gaussian_filter",
        "family_scale",
        "family_corner",
        "family_saltpepper",
    ]:
        print(*[round(x, 5) if isinstance(x, float) else x for x in r.values()])
print("H lower families", [r["group"] for r in result if r["margin"] < 0])
assert max(t["max_difference"] for t in check) < 1e-7
writejson(
    S / "verified.json",
    dict(
        references=30,
        pairs=60,
        methods=2,
        registered_runs=34560,
        matched_pilot_runs=80,
        max_psnr_gap=dmax,
        table_S6_rows=len(db),
        verified_S5_rows=len(check),
    ),
)
