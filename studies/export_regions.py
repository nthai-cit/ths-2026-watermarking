"""Build Table 36 and records S18 to S21 from host-level measurements."""

import csv
import io
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
batch = root / "outputs/review_d_batch"
catalog = {}


def data(name):
    if name not in catalog:
        p = batch / "summary" / (name + ".csv")
        with p.open(encoding="utf-8-sig", newline="") as f:
            catalog[name] = list(csv.DictReader(f))
    return catalog[name]


def select(name, **criteria):
    return [r for r in data(name) if all(r[k] == str(v) for k, v in criteria.items())]


def emit(name, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    payloads[name + ".csv"] = buf.getvalue().encode("utf-8")


def build():
    payloads.clear()
    if sys.argv[1] == "geometry":
        export_geometry()
    else:
        export_regions()
    for name, content in payloads.items():
        (batch / "summary" / name).write_bytes(content)


def export_geometry():
    assert len(data("geometry_all")) == 7800 and len(data("geometry_by_attack")) == 130
    geo = []
    for g in data("geometry_summary"):
        trials = select("geometry_all", family=g["family"], threshold=g["threshold"])
        geo.append(
            dict(
                **g,
                trials=len(trials),
                identity_count=sum(r["choice"] == "identity" for r in trials),
            )
        )
    emit("Table_S18", geo)
    emit("S18_conditions", data("geometry_by_attack"))
    emit("S18_contrasts", data("geometry_paired"))
    emit(
        "S18_trials",
        [
            {
                k: v
                for k, v in r.items()
                if k not in ("hash", "identity_pct", "full_pct", "qim_pct")
            }
            for r in data("geometry_all")
        ],
    )


def export_regions():
    assert len(data("global_tests")) == 11
    assert len(data("quality_pairs")) == 1620
    assert all(r["same_marked"] == "True" for r in select("quality_pairs", method="N3"))
    assert Counter(x["nroi"] for x in select("quality_pairs", method="D")) == {
        "1": 2,
        "2": 30,
        "3": 28,
    }
    paired = [dict(group="before_attack", **r) for r in data("quality_paired")] + select(
        "recovery_paired", group="all239"
    )
    emit("Table_S19", paired)
    emit("S19_hosts", data("per_host"))
    emit("S19_conditions", data("recovery_conditions"))
    emit("S19_tests", data("global_tests"))
    emit("Table_S20", data("sensitivity_ber"))
    emit("S20_matched", select("layout_matched", group="all239"))
    emit("S20_seeds", data("seed_stability"))
    emit("S20_layouts", data("layout_hosts"))
    emit("Table_S21", select("vote_paired", group="all239"))
    emit("S21_classes", select("vote_balance", group="all239"))
    emit("S21_counts", data("vote_bit_counts"))
    emit("S21_groups", data("vote_paired"))
    emit("Table_36", data("overall"))
    assert len(data("recovery_conditions")) == 9 * 240


import sys

payloads = {}
if __name__ == "__main__":
    build()
