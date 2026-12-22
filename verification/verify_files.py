"""Validate the release files listed in checksums.json from any working directory."""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    expected = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
    errors = []
    for name, digest in expected.items():
        path = HERE.parent / name
        if not path.is_file():
            errors.append(f"Missing file {name}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                errors.append(f"Changed file {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(expected)} tracked files against the release manifest.")


if __name__ == "__main__":
    main()
