"""Recompute metrics from all saved bit vectors. Aggregate seeds before attacks, logos before hosts."""

from comparison_inputs import (
    FULL,
    OUT,
    PRE,
    REF,
    RES,
    ROOT,
    cv2,
    digest,
    hosts,
    jobs,
    json,
    np,
    read_input,
    structural_similarity,
    sys,
)
import os
import pandas as pd
from functools import lru_cache
from scipy.stats import binomtest

CAT = pd.read_csv(ROOT / "outputs/system_pair/catalog.csv")
PILOT = pd.read_csv(REF / "pilot_conditions.csv")
OLD = set(PILOT.attack[1:])
clean = "Original_No_Attack"
assert len(CAT) == 240 and CAT.attack.is_unique and sum(CAT.nseeds) == 288
rep = np.repeat(np.arange(len(CAT)), CAT.nseeds)
start = np.r_[0, np.cumsum(CAT.nseeds)[:-1]]
names = CAT.attack.to_numpy()[rep]
seeds = np.array([s for n in CAT.nseeds for s in (range(1001, 1006) if n == 5 else [0])])
idx = {(a, int(s)): i for i, (a, s) in enumerate(zip(names, seeds))}
assert len(idx) == 288
native = [r["host"] for r in hosts if int(r["native_512"])]
assert len(native) == 22


def write(df, name, folder=FULL):
    df.to_csv(
        folder / name,
        index=False,
        float_format="%.11g",
        encoding="utf-8-sig",
        compression="infer",
    )


def quality_all():
    q = pd.DataFrame(
        jobs() + [json.loads(f.read_text()) for f in sorted((FULL / "extra").glob("*.json"))]
    ).drop(columns="history")
    assert q.job.is_unique
    return q


def layouts(q):
    modes = {k: q[q.group == k].copy() for k in ["A", "B", "C38", "C40", "C42"]}
    for label, over in [("C38X", ["C38", "C38X"]), ("C38M", ["C38", "C38X", "C38M"])]:
        modes[label] = (
            q[q.group.isin(over)]
            .sort_values("group", key=lambda col: col.map({v: i for i, v in enumerate(over)}))
            .drop_duplicates(["image", "logo", "method"], keep="last")
        )
    # C38M uses D's observed quality as the local target only on texmos.
    alt = modes["C38M"].copy()
    local = (alt.image == "texmos3.s512") & (alt.method == "D")
    alt.loc[local, "target"] = alt.loc[local, "psnr"]
    alt.loc[local, "gap"] = 0.0
    modes["C38M"] = alt
    info = []
    for key, subset in modes.items():
        assert len(subset) == (120 if key == "B" else 180)
        tab = subset.groupby(["image", "logo"]).agg(
            psnr_min=("psnr", "min"),
            psnr_max=("psnr", "max"),
            max_abs_target=("gap", lambda a: a.abs().max()),
        )
        tab["spread"] = tab.psnr_max - tab.psnr_min
        tab["pass_match"] = (tab.spread <= 0.2) & (tab.max_abs_target <= 0.2)
        tab["host_pass"] = tab.groupby(level=0).pass_match.transform("all")
        tab["protocol"] = key
        info.append(tab.reset_index())
    info = pd.concat(info, ignore_index=True)
    eligible = {
        k: list(g.loc[g.host_pass, "image"].unique()) for k, g in info.groupby("protocol")
    }
    return modes, info, eligible


@lru_cache(None)
def source(image, logo, bits):
    return read_input(image, logo, bits)


def collect(q, folder):
    oldrows = pd.read_csv(OUT / "quality.csv")
    oldruns = pd.read_csv(OUT / "runs.csv")
    checks = []
    records = []
    refs = []
    raw = []
    for r in q.itertuples():
        y, w = source(r.image, r.logo, r.bits)
        assert digest(y) == r.source_sha256 and digest(w) == r.watermark_sha256
        # Archived bit records retain the marked image digest and its measured quality.
        # Fresh runs additionally check the pixels, PSNR and SSIM of the generated PNG.
        if os.environ.get("WM_MODE") == "run":
            v = cv2.imread(str(PRE / (r.job + ".png")), 0)
            assert (
                digest(y) == r.source_sha256
                and digest(w) == r.watermark_sha256
                and digest(v) == r.marked_sha256
            )
            assert (
                abs(10 * np.log10(255**2 / np.mean((v.astype(float) - y) ** 2)) - r.psnr) < 1e-8
            )
            assert abs(structural_similarity(y, v, data_range=255) - r.ssim) < 1.0e-9
        with np.load(RES / (r.job + ".npz"), allow_pickle=False) as z:
            assert str(z["marked"]) == r.marked_sha256
            h = z["hashes"].astype(str)
            b = np.unpackbits(z["bits"], axis=1)
            kp, nroi = int(z["nkp"]), int(z["nroi"])
        assert h.shape == (288,) and h[0] == r.marked_sha256 and b.shape == (288, r.bits)
        refs.append(
            dict(
                job=r.job,
                keypoints=kp,
                roi_count=nroi,
                ref_array_bytes=kp * (128 * 4 + 8) + nroi * 8,
                unique_received=len(set(h)),
            )
        )
        if r.image in ["4.2.07", "4.2.05"] and r.group in ["A", "B", "C38", "C40", "C42"]:
            old = f"{r.image}_{r.logo}_{r.bits}_{r.method}_" + (
                "D_anchor" if r.group in ("A", "B") else "P" + r.group[1:]
            )
            assert oldrows[oldrows.job == old].iloc[0].marked_sha256 == r.marked_sha256
            ref = np.load(OUT / "bits" / (old + ".npy")).reshape(13, -1)
            for j, t in enumerate(oldruns[oldruns.job == old].itertuples()):
                i = idx[t.attack, t.seed]
                checks.append(
                    dict(
                        job=r.job,
                        attack=t.attack,
                        seed=t.seed,
                        same_image=h[i] == t.attack_sha256,
                        bit_diff=int((b[i] != ref[j]).sum()),
                    )
                )
        w = w.flatten()
        ones = b.sum(axis=1).astype(float)
        hit = (b * w).sum(axis=1).astype(float)
        error = (b != w).sum(axis=1)
        fn = w.sum() - hit
        fp = ones - hit
        assert (fn + fp == error).all()
        nc = hit / np.sqrt(np.maximum(ones, 1.0) * w.sum())
        metrics = np.stack(
            [
                100.0 * error / r.bits,
                nc,
                50.0 * (fn / w.sum() + fp / (r.bits - w.sum())),
                (ones == 0) | (ones == r.bits),
                100.0 * fn / w.sum(),
                100.0 * fp / (r.bits - w.sum()),
            ],
            axis=1,
        )
        mean = np.add.reduceat(metrics, start, axis=0) / CAT.nseeds.to_numpy()[:, None]
        records.append(mean)
        raw.append(
            pd.DataFrame(
                dict(
                    job=r.job,
                    attack=names,
                    seed=seeds,
                    bit_errors=error,
                    ones=ones.astype(int),
                    ber=metrics[:, 0],
                    nc=nc,
                    balanced_ber=metrics[:, 2],
                )
            )
        )
    check = pd.DataFrame(checks)
    if len(check):
        print(
            "Pilot check", len(check), check.same_image.sum(), check.bit_diff.sum(), flush=True
        )
        write(check, "pilot_check.csv", folder)
    write(pd.concat(raw, ignore_index=True), "per_run.csv.gz", folder)
    q = q.merge(pd.DataFrame(refs), validate="one_to_one")
    write(q, "quality.csv", folder)
    return q, np.stack(records)


def groups():
    f = CAT.family
    geo = ["rotate", "scale", "zoom", "center", "corner", "shear", "shear_extra"]
    proc = [
        "average",
        "brightness",
        "contrast",
        "gamma",
        "gaussian_filter",
        "gaussian_noise",
        "histogram",
        "median",
        "saltpepper",
        "sharpen",
        "speckle",
    ]
    g = {
        "all239": f != "clean",
        "holdout234": CAT.selection == 0,
        "jpeg100": f == "jpeg",
        "nonjpeg139": ~f.isin(["jpeg", "clean"]),
        "original8": CAT.attack.isin(OLD),
        "old_processing3": CAT.attack.isin(OLD) & (f != "rotate"),
        "old_rotations5": CAT.attack.isin(OLD) & (f == "rotate"),
        "geometry": f.isin(geo),
        "processing": f.isin(proc),
        "combined_attacks": f.isin(
            [
                "combined",
                "combined444",
                "shear_jpeg50",
                "shear_jpeg80",
                "shear_scale09",
                "shear_rotate5",
            ]
        ),
        "plain_shear": f.isin(["shear", "shear_extra"]),
        "jpeg50_100": (f == "jpeg")
        & (pd.to_numeric(CAT.attack.str.extract(r"^JPEG_Q(\d+)$")[0], errors="coerce") >= 50),
        "main_without_clean": (CAT.split == "main") & (f != "clean"),
        "clean": f == "clean",
    }
    g.update({k: f == k for k in f.unique() if k not in ["clean", "jpeg"]})
    for k, n in zip(list(g)[:7], [239, 234, 100, 139, 8, 3, 5]):
        assert g[k].sum() == n
    return g


@lru_cache(None)
def weights(n):
    rng = np.random.default_rng(20261219)
    ix = rng.integers(n, size=(20000, n))
    return np.stack([np.sum(ix == i, axis=1) for i in range(n)], axis=1) / n


def limits(z):
    return np.quantile(weights(len(z)) @ z, [0.025, 0.975], axis=0)


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


@lru_cache(None)
def signp(w, losses):
    return binomtest(w, w + losses).pvalue if w + losses else 1.0


def report(q, arr, modes, info, eligible, folder, selected):
    pos = dict(zip(q.job, q.index))
    G = groups()
    write(
        pd.DataFrame(
            [dict(subset=k, attack=a) for k, mask in G.items() for a in CAT.attack[mask]]
        ),
        "membership.csv",
        folder,
    )
    stats = []
    summaries = []
    quality = []
    deltas = []
    attacks = []
    d_attack = []
    pair_scores = []
    for protocol in selected:
        raw = modes[protocol]
        ms = ["D", "ReDMark"] if protocol == "B" else ["D", "Hamidi", "ReDMark"]
        ok = eligible[protocol]
        sets = {"matched": ok}
        if len(ok) < 30:
            sets["all_attempts"] = [h["host"] for h in hosts]
        if protocol in ["A", "B", "C40", "C42", "C38M"]:
            sets["native22"] = native
        if protocol in ["C40", "C42"]:
            sets["same_as_C38"] = eligible["C38"]
        for scope, hh in sets.items():
            n = len(hh)
            meta = {"protocol": protocol, "scope": scope, "hosts": n}
            ids = pd.MultiIndex.from_product(
                [hh, ["cict", "ctu"], ms], names=["image", "logo", "method"]
            )
            d = raw.set_index(["image", "logo", "method"]).loc[ids].reset_index()
            loc = [pos[j] for j in d.job]
            x = arr[loc].reshape(n, 2, len(ms), 240, 6)
            qm = (
                q.loc[loc, ["psnr", "ssim", "copies", "ref_array_bytes"]]
                .to_numpy()
                .reshape(n, 2, len(ms), 4)
            )
            for j, m in enumerate(ms):
                qq = qm[:, :, j].mean(axis=(0, 1))
                quality.append(
                    dict(
                        **meta,
                        method=m,
                        psnr=qq[0],
                        ssim=qq[1],
                        copies=qq[2],
                        ref_array_bytes=qq[3],
                    )
                )
            matrix = np.stack([mask.to_numpy() / mask.sum() for mask in G.values()])
            groupx = np.einsum("hlmac,ga->hlmgc", x, matrix, optimize=True)
            if scope == "matched":
                for i, host in enumerate(hh):
                    for logo_index, logo in enumerate(["cict", "ctu"]):
                        for j, m in enumerate(ms):
                            for k, gg in enumerate(G):
                                if gg in (
                                    "all239",
                                    "holdout234",
                                    "jpeg100",
                                    "nonjpeg139",
                                    "original8",
                                    "old_processing3",
                                    "old_rotations5",
                                    "clean",
                                    "rotate",
                                    "plain_shear",
                                    "center",
                                    "processing",
                                    "geometry",
                                    "combined_attacks",
                                ):
                                    z = groupx[i, logo_index, j, k]
                                    pair_scores.append(
                                        dict(
                                            **meta,
                                            image=host,
                                            logo=logo,
                                            method=m,
                                            subset=gg,
                                            ber=z[0],
                                            nc=z[1],
                                            balanced_ber=z[2],
                                        )
                                    )
            for logo_index, logo in enumerate(["both", "cict", "ctu"]):
                if logo_index and scope != "matched":
                    continue
                groupmean = groupx.mean(axis=1) if not logo_index else groupx[:, logo_index - 1]
                for j, m in enumerate(ms):
                    for k, (key, mask) in enumerate(G.items()):
                        z = groupmean[:, j, k, :].mean(axis=0)
                        summaries.append(
                            dict(
                                **meta,
                                logo=logo,
                                method=m,
                                subset=key,
                                conditions=int(mask.sum()),
                                ber=z[0],
                                nc=z[1],
                                balanced_ber=z[2],
                                constant_output_pct=z[3] * 100,
                                fn_rate=z[4],
                                fp_rate=z[5],
                            )
                        )
                    if scope == "matched":
                        byattack = (
                            x[:, :, j].mean(axis=(0, 1))
                            if not logo_index
                            else x[:, logo_index - 1, j].mean(axis=0)
                        )
                        for a, values in zip(CAT.attack, byattack):
                            attacks.append(
                                dict(
                                    **meta,
                                    method=m,
                                    logo=logo,
                                    attack=a,
                                    ber=values[0],
                                    nc=values[1],
                                    balanced_ber=values[2],
                                    constant_pct=100 * values[3],
                                )
                            )
                if logo_index or scope == "all_attempts":
                    continue
                for j, m in enumerate(ms[1:], 1):
                    diff = groupmean[:, j] - groupmean[:, 0]
                    lo, hi = limits(diff[:, :, 0])
                    nlo, nhi = limits(-diff[:, :, 1])
                    for k, (key, mask) in enumerate(G.items()):
                        z = diff[:, k, 0]
                        wins = int((z > 1e-10).sum())
                        losses = int((z < -1e-10).sum())
                        stats.append(
                            dict(
                                **meta,
                                other=m,
                                subset=key,
                                conditions=int(mask.sum()),
                                D_ber=groupmean[:, 0, k, 0].mean(),
                                other_ber=groupmean[:, j, k, 0].mean(),
                                delta_pp=z.mean(),
                                ci_low=lo[k],
                                ci_high=hi[k],
                                D_lower=wins,
                                ties=n - wins - losses,
                                D_higher=losses,
                                p_sign=signp(wins, losses),
                                nc_D_minus_other=-diff[:, k, 1].mean(),
                                nc_low=nlo[k],
                                nc_high=nhi[k],
                            )
                        )
                        if scope == "matched":
                            for i, host in enumerate(hh):
                                deltas.append(
                                    dict(
                                        **meta,
                                        image=host,
                                        other=m,
                                        subset=key,
                                        D_ber=groupmean[i, 0, k, 0],
                                        other_ber=groupmean[i, j, k, 0],
                                        delta_pp=z[i],
                                    )
                                )
                    if scope == "matched":
                        dx = (x[:, :, j, :, 0] - x[:, :, 0, :, 0]).mean(axis=1)
                        lo, hi = limits(dx)
                        for k, a in enumerate(CAT.attack):
                            z = dx[:, k]
                            wins = int((z > 1e-10).sum())
                            losses = int((z < -1e-10).sum())
                            d_attack.append(
                                dict(
                                    **meta,
                                    other=m,
                                    attack=a,
                                    delta_pp=z.mean(),
                                    ci_low=lo[k],
                                    ci_high=hi[k],
                                    D_lower=wins,
                                    ties=n - wins - losses,
                                    D_higher=losses,
                                    p_sign=signp(wins, losses),
                                )
                            )
    s = pd.DataFrame(stats)
    primary = (
        (s.scope == "matched")
        & s.protocol.isin(["A", "B", "C38", "C40", "C42"])
        & s.subset.isin(["all239", "holdout234"])
    )
    if primary.sum() == 18:
        s.loc[primary, "p_holm_18"] = holm(s.loc[primary, "p_sign"])
    a = pd.DataFrame(d_attack)
    a["p_holm_240"] = a.groupby(["protocol", "other"]).p_sign.transform(
        lambda x: holm(x.to_numpy())
    )
    for df, name in [
        (s, "paired"),
        (a, "paired_attack"),
        (summaries, "summary"),
        (quality, "quality_summary"),
        (attacks, "by_attack"),
        (deltas, "host_deltas"),
        (pair_scores, "by_pair"),
    ]:
        write(pd.DataFrame(df), name + ".csv", folder)
    print(
        s[(s.scope == "matched") & s.subset.isin(["all239", "holdout234", "original8"])]
        .iloc[:, :13]
        .round(3)
        .to_string(index=False)
    )


def main():
    q = quality_all()
    modes, info, eligible = layouts(q)
    write(info, "matching.csv")
    print(
        info.groupby("protocol").agg(
            valid=("pass_match", "sum"),
            complete_pairs=("host_pass", "sum"),
            max_spread=("spread", "max"),
        ),
        flush=True,
    )
    if sys.argv[1:] and sys.argv[1] == "quality":
        return
    selected = list(modes)
    folder = FULL
    if sys.argv[1:]:
        selected = sys.argv[1:]
        folder = FULL / "interim"
        folder.mkdir(exist_ok=True)
        q = q[q.group.isin(selected)].reset_index(drop=True)
    else:
        assert len(q) == 869
        assert {k: len(v) for k, v in eligible.items()} == dict(
            A=30, B=30, C38=20, C40=30, C42=30, C38X=29, C38M=30
        )
    q, arr = collect(q, folder)
    report(q, arr, modes, info, eligible, folder, selected)


if __name__ == "__main__":
    main()
