"""Audit saved outputs and summarize carrier/vote ablations. Supports partial reporting by stage."""

from rd_stats import D, ROOT, S, holm, jread, json, np, os, paired, pd, save, summary
import sys
from hashlib import sha256

path = D / "ablation"
supp = ROOT / "new_paper/supplementary"
source = pd.read_csv(supp / "Table_S7.csv")
assert source.attack.nunique() == 239
search = set(source.loc[source.in_search == 1, "attack"])
assert len(search) == 5
main = set(source[source.main_table.notna()].attack)
groupings = {
    "all239": set(source.attack),
    "outside234": set(source.attack) - search,
    "noJPEG139": set(source[source.family != "jpeg"].attack),
    "main58": main,
    "clean": {"Original_No_Attack"},
    "shear16": set(source[source.family == "shear_16"].attack),
    "combined_shear32": set(
        source[source.family.str.startswith("shear_") & (source.family != "shear_16")].attack
    ),
}
for group, g in source.groupby("family"):
    if group != "shear_16":
        groupings[group] = set(g.attack)
assert [len(groupings[k]) for k in list(groupings)[:7]] == [239, 234, 139, 58, 1, 16, 32]
keys = ["image", "watermark"]


def read_method(method, strict=True):
    fs = sorted((path / method).glob("*.json"))
    assert len(fs) == 60, (method, len(fs))
    frames = []
    q = []
    for f in fs:
        z = jread(f)
        assert z["method"] == method
        rr = pd.read_csv(f.with_suffix(".csv"))
        assert len(rr) == 288 and rr.attack.nunique() == 240
        assert (
            len(rr.attack.drop_duplicates().index) == 240
            and not rr.duplicated(["attack", "seed"]).any()
        )
        if strict:
            bits_file = path / (z["reuse"] or method) / f.with_suffix(".npz").name
            with np.load(bits_file) as b:
                wm = logos[z["watermark"]]
                for tag, col in [("soft", "errors"), ("hard", "hard_errors")]:
                    raw = np.unpackbits(b[tag], axis=1)
                    assert np.array_equal((wm != raw).sum(axis=1), rr[col]), (method, f, tag)
                    if tag == "soft":
                        assert all(
                            sha256(row.tobytes()).hexdigest() == h
                            for row, h in zip(raw, rr["hash"])
                        )
        z["coords"] = json.dumps(z["coords"])
        q.append(z)
        rr["image"] = z["image"]
        rr["watermark"] = z["watermark"]
        rr["method"] = method
        frames.append(rr)
    x = pd.concat(frames, ignore_index=True)
    assert (x.hard_errors - x.errors == x.soft_fixed - x.soft_added).all()
    assert set(x.attack) == groupings["all239"] | groupings["clean"]
    x["hard"] = x.hard_errors * (100 / 4096)
    x["tie0"] = x.tie0_errors * (100 / 4096)
    x["first"] = x.tie_first_errors * (100 / 4096)
    x["even"] = (x.hard + x.tie0) / 2
    x["tie_rate"] = x.ties * (100 / 4096)
    return pd.DataFrame(q), x


def averaged(x):
    return x.groupby(
        ["method", "image", "watermark", "family", "attack"], as_index=False, sort=False
    ).mean(numeric_only=True)


def pairsummary(t):
    cols = [
        "ber",
        "nc",
        "hard",
        "hard_nc",
        "tie0",
        "first",
        "even",
        "tie_rate",
        "soft_fixed",
        "soft_added",
        "non_tie_changes",
    ]
    blocks = []
    for grp, att in groupings.items():
        f = (
            t[t.attack.isin(att)]
            .groupby(["method", "image", "watermark"], as_index=False, sort=False)[cols]
            .mean()
        )
        f["group"] = grp
        blocks.append(f)
    return pd.concat(blocks, ignore_index=True)


def paired_stats(z, labels, differences, fields):
    results = []
    idx = labels + ["image"]
    for metric in fields:
        t = z.pivot(index=idx, columns="method", values=metric)
        for first, other, min_regions in differences:
            a = t.loc[t.index.get_level_values("image").isin(eligible[min_regions])]
            delta = a[first] - a[other]
            if not labels:
                seq = [(None, delta)]
            elif len(labels) == 1:
                seq = delta.groupby(level=labels[0])
            else:
                seq = delta.groupby(level=labels)
            for group, u in seq:
                if not isinstance(group, tuple):
                    group = (group,)
                label = dict(zip(labels, group))
                results.append(
                    dict(
                        **label,
                        first=first,
                        second=other,
                        min_n=min_regions,
                        metric=metric,
                        mean_first=a.loc[u.index, first].mean(),
                        mean_second=a.loc[u.index, other].mean(),
                        **paired(u),
                    )
                )
    return pd.DataFrame(results)


def vote(raw, agg, nmap):
    d = agg[agg.method == "D"].copy()
    d["copies"] = d.image.map(nmap)
    results = []
    for n in [0, 1, 2, 3]:
        sel = d if n == 0 else d[d.copies == n]
        for grp, g in sel.groupby("group"):
            h = g.groupby("image").mean(numeric_only=True)
            results.append(
                dict(
                    copies=n,
                    group=grp,
                    soft=h.ber.mean(),
                    hard=h.hard.mean(),
                    tie0=h.tie0.mean(),
                    first=h["first"].mean(),
                    even=h.even.mean(),
                    tie_rate=h.tie_rate.mean(),
                    fixed_bits=h.soft_fixed.mean(),
                    added_bits=h.soft_added.mean(),
                    non_tie_changes=h.non_tie_changes.mean(),
                    **paired(h.ber - h.hard),
                )
            )
    v = pd.DataFrame(results)
    save(v, "vote_paired")
    by = raw[(raw.method == "D") & (raw.family != "clean")].copy()
    by["copies"] = by.image.map(nmap)
    total = by.groupby("copies")[
        ["errors", "hard_errors", "soft_fixed", "soft_added", "non_tie_changes", "ties"]
    ].sum()
    total["inputs"] = by.groupby("copies").size()
    save(total.reset_index(), "vote_bit_counts")
    print(
        v[v.group == "all239"][
            [
                "copies",
                "hosts",
                "soft",
                "hard",
                "even",
                "first",
                "tie0",
                "tie_rate",
                "delta",
                "lo",
                "hi",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def results(mode):
    global eligible, logos
    import cv2

    logos = {
        k: (
            cv2.imread(str(ROOT / "code_wtm01/code_wtm01/data/watermark" / (k + ".png")), 0)
            > 127
        )
        .astype(np.uint8)
        .ravel()
        for k in ["cict", "ctu"]
    }
    methods = ["D", "N1", "N2", "N3", "Shared", "Var"]
    if mode in ["random", "complete"]:
        methods.extend("Rand" + str(k) for k in range(42, 52))
    if mode == "complete":
        methods += ["Var_one"] + ["Rand" + str(k) + "_one" for k in range(42, 52)]
    q = []
    x = []
    for key in methods:
        u, r = read_method(key, strict=os.environ.get("WM_MODE") == "run")
        q.append(u)
        x.append(r)
    quality = pd.concat(q, ignore_index=True)
    raw = pd.concat(x, ignore_index=True)
    save(quality, "quality_pairs")
    verified = pd.read_csv(ROOT / "outputs/config_d_verification/quality.csv")
    m = quality.merge(
        verified[keys + ["alpha", "nroi", "marked_sha256"]],
        on=keys,
        suffixes=("", "_D"),
        validate="many_to_one",
    )
    assert len(m) == len(quality) and m.alpha.eq(m.alpha_D).all()
    assert m[m.method.isin(["D", "N3"])].same_marked.all()
    assert (m.nbase == m.nroi_D).all()
    assert m[m.method.isin(["D", "N3", "Shared"])].same_positions.all()
    for n in [1, 2, 3]:
        tmp = m[m.method == "N" + str(n)]
        assert (tmp.nroi == tmp.nbase.clip(upper=n)).all()
    assert not quality.groupby(["method", "image"]).coords.nunique().gt(1).any()
    nmap = quality[quality.method == "D"].groupby("image").nroi.first()
    eligible = {n: nmap[nmap >= n].index for n in [1, 2, 3]}
    rawref = raw[raw.method == "D"]
    s2 = pd.read_csv(supp / "Table_S2.csv")
    aligned = rawref.merge(s2, on=keys + ["attack", "seed"], validate="one_to_one")
    assert len(aligned) == 17280 and aligned.errors.eq(aligned.SIFT_errors).all()
    assert np.max(abs(aligned.nc - aligned.SIFT_NC)) < 1e-8
    x = averaged(raw)
    d = pairsummary(x)
    save(d, "recovery_pairs")
    vote(raw, d, nmap)

    # One value per host, method and condition. Random runs average over order seeds before inference.
    def family(x):
        x = x.copy()
        x["method"] = x.method.replace(
            {r"^Rand[0-9]+$": "Random", r"^Rand[0-9]+_one$": "Random_one"}, regex=True
        )
        return x

    pcols = ["psnr", "ssim", "nroi"]
    q = family(quality).groupby(["method", "image"], as_index=False)[pcols].mean()
    h = (
        family(d)
        .groupby(["method", "group", "image"], as_index=False)[["ber", "nc", "hard"]]
        .mean()
    )
    save(summary(q, ["method"], pcols), "quality_methods")
    save(summary(h, ["method", "group"], ["ber", "nc", "hard"]), "recovery_methods")
    save(summary(family(x), ["method", "attack"], ["ber", "nc", "hard"]), "recovery_conditions")
    cond = h[h.group == "all239"].merge(q, on=["method", "image"])
    save(cond, "per_host")
    save(summary(cond, ["method"], pcols + ["ber", "nc", "hard"]), "overall")
    print(
        summary(cond, ["method"], pcols + ["ber", "nc", "hard"]).round(5).to_string(index=False)
    )
    diff = [
        ("N2", "N1", 2),
        ("N3", "N2", 3),
        ("D", "N1", 1),
        ("D", "N2", 1),
        ("D", "Shared", 2),
        ("D", "Shared", 1),
        ("D", "Var", 1),
    ]
    if mode in ["random", "complete"]:
        diff += [("D", "Random", 1)]
    if mode == "complete":
        diff += [("N1", "Var_one", 1), ("N1", "Random_one", 1)]
    qr = paired_stats(q, [], diff, ["psnr", "ssim", "nroi"])
    rr = paired_stats(h, ["group"], diff, ["ber", "nc"])
    save(qr, "quality_paired")
    save(rr, "recovery_paired")
    extra = d[d.group == "all239"].merge(quality, on=["method", "image", "watermark"])
    save(summary(extra, ["method"], ["ber", "nc", "psnr", "ssim", "nroi"]), "seed_stability")
    if mode == "complete":
        votes = pd.read_csv(S / "vote_paired.csv")
        targets = pd.concat(
            [
                rr[(rr.group == "all239") & (rr.metric == "ber")],
                votes[(votes.group == "all239") & (votes.copies == 0)].assign(
                    first="D",
                    second="hard",
                    min_n=1,
                    metric="ber",
                    mean_first=lambda u: u.soft,
                    mean_second=lambda u: u.hard,
                ),
            ],
            ignore_index=True,
        )
        targets = targets[
            [
                "first",
                "second",
                "min_n",
                "hosts",
                "mean_first",
                "mean_second",
                "delta",
                "lo",
                "hi",
                "lower",
                "ties",
                "higher",
                "p_sign",
            ]
        ]
        targets["holm"] = holm(targets.p_sign)
        save(targets, "global_tests")


if __name__ == "__main__":
    results(sys.argv[1])

# Shared dependencies imported explicitly by the study workers.
__all__ = ["ROOT", "S", "json", "np", "paired", "pd", "save", "summary", "sys"]
