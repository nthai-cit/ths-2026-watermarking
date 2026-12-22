"""Read prepared comparison records without importing any external decoder."""

from study_inputs import ROOT, CODE, load, cv2, np, hashlib, csv, json, sys
from skimage.metrics import structural_similarity
from rd_core import writecsv, writejson

REF = ROOT / "outputs/table15_research"
OUT = ROOT / "outputs/table15_pilot"
S = ROOT / "outputs/review_after_ctf5/revision90/shared"
T = S.parent / "targets"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def digest(arr):
    return sha(arr.tobytes())


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


FULL = ROOT / "outputs/table15_full"
PRE = FULL / "prepared"
RES = FULL / "runs"
for p in (PRE, RES):
    p.mkdir(parents=True, exist_ok=True)
hosts = load(REF / "host_inputs.csv")
paths = {r["image"]: ROOT / r["source_path"] for r in load(ROOT / "experiments/hosts.csv")}


def read_input(name, logo_id, bits):
    h = next(r for r in hosts if r["host"] == name)
    x, y = int(h["x0"]), int(h["y0"])
    path = paths[name]
    assert sha(path.read_bytes()) == h["source_sha256"]
    im = cv2.imread(str(path), 1)[y : y + 512, x : x + 512].copy()
    g = gray(im)
    assert digest(g) == h["gray512_sha256"]
    raw = cv2.imread(str(CODE / "data/watermark" / (logo_id + ".png")), 0)
    w = (
        (raw if bits == 4096 else cv2.resize(raw, (32, 32), interpolation=cv2.INTER_AREA)) > 127
    ).astype(np.uint8)
    assert digest(w) == next(
        r["bits_sha256"]
        for r in load(REF / "logo_inputs.csv")
        if r["watermark"] == logo_id and int(r["bits"]) == bits
    )
    return g, w


def tags():
    return [
        (h["host"], logo_id, b)
        for h in hosts
        for logo_id in ("cict", "ctu")
        for b in (1024, 4096)
    ]


def jobs():
    return [
        r
        for n, logo_id, b in tags()
        for r in json.loads((PRE / f"{n}_{logo_id}_{b}.json").read_text())
    ]


def fixed_names():
    elig = load(FULL / "matching.csv")
    return sorted(
        set.intersection(
            *[
                {r["image"] for r in elig if r["protocol"] == g and r["host_pass"] == "True"}
                for g in ["C38", "C40", "C42"]
            ]
        )
    )


def archived_image(job):
    return next(
        r
        for r in json.loads((PRE / ("_".join(job.split("_")[:3]) + ".json")).read_text())
        if r["job"] == job
    )


# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "ROOT",
    "csv",
    "cv2",
    "json",
    "load",
    "np",
    "structural_similarity",
    "sys",
    "writecsv",
    "writejson",
]
