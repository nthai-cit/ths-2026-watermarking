"""Prepare optional sources and weights, checking the recorded SHA-256 before use."""

import argparse
import hashlib
import json
import shutil
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs/assets.json").read_text(encoding="utf8"))


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the source and version.")


def prepare_assets(group, root, check_only=True):
    """Refuse to replace existing files. Copy only the files named in the manifest."""
    files = []
    for name, entry in MANIFEST[group].items():
        path = root / name
        if not check_only and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            source = entry["source"]
            print(f"Preparing {name} from {source}", flush=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                temp = Path(folder) / path.name
                if source.startswith("https://"):
                    with urlopen(source, timeout=120) as response, temp.open("wb") as out:
                        shutil.copyfileobj(response, out)
                else:
                    local = distribution(source).locate_file(Path(name).relative_to("iqapack"))
                    shutil.copyfile(local, temp)
                verify(temp, entry["sha256"])
                temp.rename(path)
        verify(path, entry["sha256"])
        files.append(Path(name))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=MANIFEST)
    parser.add_argument("--check", action="store_true", help="Verify existing files offline.")
    args = parser.parse_args()
    try:
        paths = prepare_assets(args.group, ROOT / "assets", args.check)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(f"{exc}. See docs/studies.md for setup instructions.")
    print(f"Verified {len(paths)} files for {args.group}.")


if __name__ == "__main__":
    main()
