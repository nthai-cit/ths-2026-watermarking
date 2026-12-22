"""One change per scenario. Re-optimize CTF and all 36 points, evaluate with common metrics."""

from replay_ctf5_d import (
    np,
    ctf5,
    OUT,
    SCAN,
    proto,
    read,
    write,
    load,
    alphas,
    key,
    sha,
    tol,
    target,
    defaultdict,
    Path,
    json,
)

conditions = ["clean", "jpeg70", "jpeg50", "saltpepper005", "rotate5", "center25"]
scenarios = {
    "baseline": (),
    "drop_jpeg": ("jpeg50", "jpeg70"),
    "drop_rotate5": ("rotate5",),
    "drop_saltpepper005": ("saltpepper005",),
    "drop_center25": ("center25",),
    "drop_jpeg50": ("jpeg50",),
    "drop_jpeg70": ("jpeg70",),
    "remove_psnr_penalty_only": (),
    "remove_nc_penalty_only": (),
    "remove_explicit_ber_term_only": (),
}
assert list(scenarios)[5:] == proto["sensitivity"]["secondary"]
assert [list(v) for v in list(scenarios.values())[1:5]] == proto["sensitivity"]["drop"]


def main():
    data = load()
    env = json.loads((OUT / "environment.json").read_text())
    assert env["inputs"][str(Path("scan/condition_scores.csv"))] == sha(
        SCAN / "condition_scores.csv"
    )
    details = defaultdict(dict)
    for r in read(SCAN / "condition_scores.csv"):
        details[key(r), int(r["alpha"])][r["condition"]] = [
            float(r[f]) for f in ["psnr", "nc", "ber"]
        ]
    assert len(details) == 2160 and all(list(z) == conditions for z in details.values())
    changes = []
    surface = []
    source = {key(r): r for r in read(SCAN / "pair_best.csv")}
    for k, values in sorted(data.items()):
        for scenario, drop in scenarios.items():
            d = {}
            for a in alphas:
                part = details[k, a]
                p, n, b = [
                    float(np.mean([part[c][j] for c in conditions if c not in drop]))
                    for j in range(3)
                ]
                pp = 0.05 * max(0, 38 - p)
                pn = 3 * max(0, 0.9 - n)
                j = ctf5.objective(p, n, b)
                if scenario == "remove_psnr_penalty_only":
                    j += pp
                if scenario == "remove_nc_penalty_only":
                    j += pn
                if scenario == "remove_explicit_ber_term_only":
                    j += 0.2 * b
                if scenario == "baseline":
                    assert j == values[a]["J"] and p < 38 and p > 0
                d[a] = dict(J=j, P6_or_retained=p, C6_or_retained=n, B6_or_retained=b)
                surface.append(
                    dict(image=k[0], watermark=k[1], scenario=scenario, alpha=a, **d[a])
                )
            winner, trials = ctf5.search(lambda a: d[a])
            a = winner["alpha"]
            opt = max(alphas, key=lambda i: d[i]["J"])
            gap = d[opt]["J"] - d[a]["J"]
            if scenario == "baseline":
                a0 = a
                opt0 = opt
                assert a0 == int(source[k]["CTF-5"]) and opt0 == int(source[k]["Full_36"])

            def common(x):
                m = values[x]
                return dict(
                    J_full=m["J"],
                    PSNR=m["clean_psnr"],
                    SSIM=m["clean_ssim"],
                    BER5_pct=100 * m["attack_ber"],
                    **{c + "_pct": 100 * details[k, x][c][2] for c in conditions},
                )

            m = common(a)
            ref = common(a0)
            best = common(opt)
            best0 = common(opt0)
            changes.append(
                dict(
                    image=k[0],
                    watermark=k[1],
                    scenario=scenario,
                    alpha=a,
                    alpha_base=a0,
                    da=a - a0,
                    abs_da=abs(a - a0),
                    changed=int(a != a0),
                    increased=int(a > a0),
                    decreased=int(a < a0),
                    alpha_opt=opt,
                    alpha_opt_base=opt0,
                    changed_opt=int(opt != opt0),
                    da_opt=opt - opt0,
                    queries="|".join(str(t["alpha"]) for t in trials),
                    J_scenario=d[a]["J"],
                    Jstar_scenario=d[opt]["J"],
                    gap_scenario=gap,
                    exact=int(gap <= tol),
                    near=int(gap <= target + tol),
                    **m,
                    **{"delta_" + f: m[f] - ref[f] for f in m},
                    **{"opt_delta_" + f: best[f] - best0[f] for f in m},
                )
            )
    assert len(changes) == 600 and len(surface) == 21600
    write("sensitivity", changes)
    write("sensitivity_surface", surface)
    env["scripts"][Path(__file__).name] = sha(Path(__file__))
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    for name in scenarios:
        group = [r for r in changes if r["scenario"] == name]
        print(
            name,
            *[
                sum(r[f] for r in group)
                for f in ("changed", "increased", "decreased", "changed_opt")
            ],
            *[
                round(np.mean([r[f] for r in group]), 5)
                for f in (
                    "alpha",
                    "delta_PSNR",
                    "delta_BER5_pct",
                    "delta_J_full",
                    "opt_delta_BER5_pct",
                )
            ],
        )


if __name__ == "__main__":
    main()
