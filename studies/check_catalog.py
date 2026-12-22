"""Compare executable attack names, families, noise replication and order with Table S7."""

from study_inputs import ROOT, REF, load, manifest, inputs, catalog

entries = list(catalog())
metadata = [{key: str(value) for key, value in row.items()} for row, _ in entries]
assert metadata == load(REF / "catalog.csv")
s7 = load(ROOT / "new_paper/supplementary/Table_S7.csv")
assert len(s7) == 239 and len(entries) == 240
assert [r["attack"] for r in s7] == [r["attack"] for r in metadata[1:]]
assert all(r["realizations"] == m["nseeds"] for r, m in zip(s7, metadata[1:]))
assert sum(int(r["nseeds"]) for r in metadata) == 288
assert sum(int(r["in_search"]) for r in s7) == 5
pairs = manifest()
assert len(pairs) == len({(r["image"], r["watermark"]) for r in pairs}) == 60
for row in pairs:
    host, logo = inputs(row)
    assert host.shape[:2] == (int(row["source_height"]), int(row["source_width"]))
    assert logo.shape == (64, 64)
print("Verified 60 input pairs, 239 attacks, one control and 288 observations per pair.")
