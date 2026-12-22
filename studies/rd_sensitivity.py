"""Descriptive sensitivity to attack weighting and host composition."""

from rd_diagnostics import get, paired, pd, save, source, summary


def more():
    # Use the family definition of Table S7 throughout, not the code's shear_extra split.
    d = get("recovery_pairs")
    d["method"] = d.method.str.replace(r"Rand[0-9]+", "Random", regex=True)
    families = set(source.family.str.replace("shear_16", "shear16"))
    assert len(families) == 26
    f = (
        d[d.group.isin(families)]
        .groupby(["method", "image", "group"])[["ber", "nc", "hard"]]
        .mean()
    )
    assert f.index.get_level_values("group").nunique() == 26
    u = f.groupby(level=[0, 1]).mean().reset_index()
    save(u, "equal_family_hosts")
    save(summary(u, ["method"], ["ber", "nc", "hard"]), "equal_family_methods")
    q = get("quality_pairs")
    k = q[q.method.eq("D")].groupby("image").nroi.first()
    extra = pd.concat(
        [
            u.assign(group="equal26"),
            d[
                d.group.isin(
                    [
                        "all239",
                        "outside234",
                        "noJPEG139",
                        "main58",
                        "center",
                        "jpeg",
                        "rotate",
                        "shear16",
                    ]
                )
            ]
            .groupby(["method", "image", "group"], as_index=False)[["ber", "nc", "hard"]]
            .mean(),
        ]
    )
    a = extra[extra.method.eq("D")].copy()
    a["method"] = "hard"
    a["ber"] = a.hard
    t = pd.concat([extra, a]).pivot(index=["group", "image"], columns="method", values="ber")
    rows = []
    for first, second, n in [
        ("D", "Shared", 2),
        ("D", "N1", 1),
        ("D", "Var", 1),
        ("D", "Random", 1),
        ("D", "hard", 1),
        ("N1", "Random_one", 1),
        ("N1", "Var_one", 1),
    ]:
        if second not in t.columns:
            continue
        f = t[t.index.get_level_values("image").isin(k[k >= n].index)]
        for name, r in f.groupby(level=0):
            v = r[first] - r[second]
            leave = (v.sum() - v) / (len(v) - 1)
            rows.append(
                dict(
                    group=name,
                    first=first,
                    second=second,
                    first_ber=r[first].mean(),
                    second_ber=r[second].mean(),
                    **paired(v),
                    without_one_min=leave.min(),
                    without_one_max=leave.max(),
                )
            )
    a = pd.DataFrame(rows)
    save(a, "sensitivity_ber")
    print(
        a.query("first=='D' and second=='Shared'")[
            ["group", "hosts", "first_ber", "second_ber", "delta", "lo", "hi"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    more()
