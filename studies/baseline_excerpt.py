"""Check the three reported aggregate contrasts against the complete paired family."""

import pandas as pd
from study_inputs import ROOT

folder = ROOT / "outputs/table15_full"
full = pd.read_csv(folder / "paired.csv")
source = pd.read_csv(ROOT / "new_paper/supplementary/Table_S30.csv")
rows = full.query("scope=='matched' and protocol in ['A','B'] and subset=='all239'")
assert len(rows) == len(source) == 3
keys = ["protocol", "other"]
fields = [
    "hosts",
    "conditions",
    "D_ber",
    "other_ber",
    "delta_pp",
    "ci_low",
    "ci_high",
    "D_lower",
    "ties",
    "D_higher",
    "p_sign",
    "p_holm_18",
]
pd.testing.assert_frame_equal(
    rows.set_index(keys)[fields].sort_index(),
    source.set_index(keys)[fields].sort_index(),
    atol=1e-10,
    rtol=1e-10,
    check_dtype=False,
)
rows[keys + fields].to_csv(folder / "Table_S30.csv", index=False)
print(rows.to_string(index=False))
