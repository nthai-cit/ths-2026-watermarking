"""Prepare and verify carrier assignments only. Does not embed or decode any images."""

from pathlib import Path
from collections import Counter
import csv
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "table19_plan"
SEED = 190316
N = 4096


def assignment(side, name):
    rng = np.random.default_rng(SEED)
    if side == 184:
        # Keep the two bit slots in each occupied block of configuration D.
        cells = np.arange(N) // 2
        bands = np.tile(["HL", "LH"], N // 2)
        if name == "HL_LH_HH":
            perm = rng.permutation(N // 2)
            bands[2 * perm[:682]] = "HH"
            bands[2 * perm[682:1365] + 1] = "HH"
        else:
            assert name == "HL_LH"
    else:
        assert side == 256
        cells = np.arange(N)
        # Same spatial order, one coefficient per position for every arm.
        perm = rng.permutation(N)
        bands = np.full(N, "HL")
        if name == "HL_LH":
            bands[perm[:2048]] = "LH"
        elif name == "HL_LH_HH":
            bands[perm[:1365]] = "LH"
            bands[perm[1365:2730]] = "HH"
        else:
            assert name == "HL"
    return [(int(cell), str(band)) for cell, band in zip(cells, bands)]


def main():
    OUT.mkdir(exist_ok=True)
    totals = []
    for side in [184, 256]:
        reference = assignment(side, "HL_LH")
        for name in ["HL_LH", "HL_LH_HH"] if side == 184 else ["HL", "HL_LH", "HL_LH_HH"]:
            a = assignment(side, name)
            assert len(set(a)) == len(a) == N
            assert [x for x, _ in a] == [x for x, _ in reference]
            assert all(0 <= x < (side // 4) ** 2 for x, _ in a)
            counts = Counter(b for _, b in a)
            assert [counts[k] for k in ["HL", "LH", "HH"]] == {
                "HL": [4096, 0, 0],
                "HL_LH": [2048, 2048, 0],
                "HL_LH_HH": [1366, 1365, 1365],
            }[name]
            if name == "HL_LH_HH":
                assert sum(x != y for x, y in zip(a, reference)) == 1365
                assert all(new == prev or new[1] == "HH" for new, prev in zip(a, reference))
            for rank in range(3):
                order = np.random.RandomState(42 + rank).permutation(N)
                stored = dict(zip(a, order))
                recovered = np.empty_like(order)
                recovered[order] = [stored[v] for v in a]
                np.testing.assert_array_equal(recovered, np.arange(N))
            path = OUT / f"{side}_{name}.csv"
            with path.open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "slot_after_permutation",
                        "block_row",
                        "block_col",
                        "band",
                        "dct_row",
                        "dct_col",
                    ]
                )
                for i, (cell, band) in enumerate(a):
                    writer.writerow([i, *divmod(cell, side // 4), band, 1, 1])
            totals.append(
                [
                    side,
                    name,
                    len(set(c for c, _ in a)),
                    counts["HL"],
                    counts["LH"],
                    counts["HH"],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                ]
            )
    with (OUT / "maps.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["roi_side", "bands", "blocks", "HL", "LH", "HH", "sha256"])
        writer.writerows(totals)
    print(
        "PASS: five unique carrier maps, 4096 slots each, three ROI permutations checked per map."
    )


if __name__ == "__main__":
    main()
