"""Validate CTF-5 against the complete integer grid and summarize search quality."""

import pandas as pd
from study_inputs import ROOT, ctf5, np

base = ROOT / "outputs/ctf5_phase2"


def read(name):
    return pd.read_csv(base / (name + ".csv"), float_precision="round_trip")


keys = ["image", "watermark"]
grid = read("scan/surface")
panel = read("heldout/surface_panel")
choices = read("replay/search_choices")
assert len(grid) == len(panel) == 2160 and len(choices) == 11100
expected = set(range(85, 121))
winners = []
for (image, logo), pair in grid.groupby(keys):
    assert set(pair.alpha) == expected and len(pair) == 36
    values = pair.set_index("alpha").J.to_dict()
    winner, trials = ctf5.search(lambda a: {"J": values[a]})
    winners.append(
        dict(
            image=image,
            watermark=logo,
            alpha_CTF=winner["alpha"],
            alpha_ref=max(values, key=values.get),
            J_ref=max(values.values()),
        )
    )
surface = panel.merge(pd.DataFrame(winners), on=keys, validate="m:1")
surface["gap"] = surface.J_ref - surface.J
surface.to_csv(base / "Table_S14.csv", index=False)
test = choices.merge(
    surface[keys + ["alpha", "alpha_CTF", "J", "gap"]], on=keys + ["alpha"], validate="m:1"
)
assert np.allclose(test.J_x, test.J_y, atol=1e-12, rtol=0)
assert np.allclose(test.gap_x, test.gap_y, atol=1e-12, rtol=0)
ctf = test[test.method == "CTF-5"]
assert len(ctf) == 60 and (ctf.alpha == ctf.alpha_CTF).all()
# A random seed is a repeat within a pair, never an independent host.
metrics = ["gap", "near", "exact", "requests", "unique"]
pair = choices.groupby(["method", "budget", *keys])[metrics].mean().reset_index()
stats = pair.groupby(["method", "budget"])[metrics].mean().reset_index()
stats["label"] = [m if m == "CTF-5" else f"{m}_{b}" for m, b in zip(stats.method, stats.budget)]
recovery = read("heldout/methods").query("logo=='both'")
summary = stats.merge(
    recovery[["method", "BER8", "NC8"]].rename(columns={"method": "label"}),
    on="label",
    validate="1:1",
)
assert len(summary) == 11
summary["near_pct"] = 100 * summary.near
summary.to_csv(base / "table30_search.csv", index=False)
print(summary.to_string(index=False))
