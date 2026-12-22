"""Check the experimental files using Python's standard library."""

import csv
import hashlib
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "reference" / "article"


def verify():
    """Check the published file inventory, SHA-256 digests and CSV dimensions."""
    manifest = DATA / "MANIFEST.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    names = {row["File"] for row in entries}
    actual = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    if len(names) != len(entries) or names | {manifest.name} != actual:
        raise ValueError("The file list differs from MANIFEST.csv.")
    if not {f"Table_S{i}.csv" for i in range(1, 32)}.issubset(names):
        raise ValueError("A numbered data table is missing.")
    for row in entries:
        path = DATA / row["File"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["SHA256"] or path.stat().st_size != int(row["Bytes"]):
            raise ValueError(f"File mismatch in {path.name}")
        if path.suffix == ".csv" and row["Data_rows"].isdigit():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream)
                columns = len(next(rows))
                if columns != int(row["Columns"]) or sum(1 for _ in rows) != int(row["Data_rows"]):
                    raise ValueError(f"Unexpected dimensions in {path.name}")
    print(f"Verified {len(names)} files, including data tables S1 to S31.")


if __name__ == "__main__":
    verify()
