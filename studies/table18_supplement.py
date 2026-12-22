"""Build Table S1 from the trial records and verify it against Table 29."""

from pathlib import Path


import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/table18"
DEST = ROOT / "outputs/table18"


def build():
    catalog = pd.read_csv(DATA.parent / "system_pair/catalog.csv")
    data = pd.concat([pd.read_csv(f) for f in sorted((DATA / "main").glob("*.csv"))])
    pairs = ["image", "watermark"]
    keys = pairs + ["attack"]
    assert not data.duplicated(keys + ["seed"]).any()
    assert len(data) == 17280 and data.image.nunique() == 30 and data.watermark.nunique() == 2
    assert len(catalog) == data.attack.nunique() == 240
    counts = data.groupby(keys).size().unstack()
    assert counts.shape == (60, 240)
    assert counts.eq(catalog.set_index("attack").nseeds, axis="columns").all().all()
    quality = pd.read_csv(DATA / "main_quality.csv")
    data = data.merge(quality, on=pairs + ["alpha"], validate="many_to_one", how="left")
    table = catalog.set_index("attack")[["family", "selection", "nseeds"]].copy()
    table["trials"] = data.groupby("attack").size()
    trials = data[pairs + ["alpha", "attack", "seed"]].copy()
    check = pd.read_csv(DATA / "by_attack.csv").set_index("attack").loc[table.index]
    for code, label in [("S", "SIFT"), ("O", "ORB"), ("N", "unregistered")]:
        p = code + "_"
        fields = {"nc": "NC", "ber": "BER_pct"}
        data[p + "ber"] = 100 * data[p + "errors"] / 4096
        trials[label + "_errors"] = data[p + "errors"]
        trials[label + "_NC"] = data[p + "nc"]
        trials[label + "_BER_pct"] = data[p + "ber"]
        if code != "N":
            assert (data[p + "refs"] > 0).all()
            data[p + "match_pct"] = 100 * data[p + "matches"] / data[p + "refs"]
            data[p + "repeat_pct"] = (
                100 * data[p + "repeated"] / data[p + "visible"].replace(0, np.nan)
            )
            for col in [
                "n",
                "refs",
                "kp",
                "matches",
                "inliers",
                "choice",
                "visible",
                "repeated",
                "match_pct",
                "repeat_pct",
                "psnr",
                "ssim",
            ]:
                trials[label + "_" + col] = data[p + col]
            table[label + "_mean_keypoints"] = data.groupby("attack")[p + "kp"].mean()
            np.testing.assert_allclose(table[label + "_mean_keypoints"], check[p + "kp"])
            fields.update(
                match_pct="accepted_pct",
                repeat_pct="repeatability_pct",
                matches="mean_matches",
                inliers="mean_inliers",
                visible="mean_visible",
                repeated="mean_repeated",
            )
            for name, indicator in [
                ("direct", data[p + "choice"].eq("identity")),
                ("no_visible", data[p + "visible"].eq(0)),
            ]:
                table[label + "_" + name] = indicator.groupby(data.attack).sum()
        # Each pair contributes once to each condition regardless of seed count.
        means = data.groupby(keys)[[p + f for f in fields]].mean().groupby("attack").mean()
        for field, name in fields.items():
            col = label + "_" + name
            table[col] = means[p + field]
            np.testing.assert_allclose(table[col], check[p + field], atol=1e-10, rtol=0)
    registration = (
        pd.read_csv(DATA / "registration.csv")
        .query("logo=='both' and group=='all239'")
        .set_index("method")
    )
    attacked = table[table.family != "clean"]
    assert len(attacked) == 239 and attacked.trials.sum() == 17220
    for code, label in [("S", "SIFT"), ("O", "ORB")]:
        assert attacked[label + "_direct"].sum() == registration.loc[code, "fallback_count"]
        assert attacked[label + "_no_visible"].sum() == registration.loc[code, "no_visible"]
    DEST.mkdir(exist_ok=True)
    table.to_csv(DEST / "Table_S1.csv", float_format="%.8f", encoding="utf-8-sig")
    trials.to_csv(
        DEST / "Table_S2.csv", float_format="%.10f", encoding="utf-8-sig", index=False
    )


if __name__ == "__main__":
    build()
