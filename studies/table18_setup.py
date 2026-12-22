"""Fixed protocol for the SIFT, ORB and registration-off experiment."""

from ablate_d_registration import (
    CODE,
    ROOT,
    cv2,
    np,
    manifest,
    inputs,
    digest,
    ProcessPoolExecutor,
    json,
    clock,
    contextlib,
    io,
    pipe,
    aa,
    catalog,
    SEEDS,
    as_completed,
    Path,
    REF,
    load,
    save,
    VERIFIED,
)
from functools import partial

OUT = ROOT / "outputs" / "table18"


class ORBAdapter:
    # Swap only feature detection, descriptor and distance, locally in each worker.
    SIFT_create = staticmethod(partial(cv2.ORB_create, nfeatures=2000))
    NORM_L2 = cv2.NORM_HAMMING

    def __getattr__(self, name):
        return getattr(cv2, name)


orb = ORBAdapter()


@contextlib.contextmanager
def detector(use_orb):
    old = pipe.cv2
    pipe.cv2 = orb if use_orb else cv2
    try:
        yield
    finally:
        pipe.cv2 = old


def prepare(host, wm, use_orb):
    with detector(use_orb), contextlib.redirect_stdout(io.StringIO()):
        plan = pipe.prepare_embedding(host, wm, 12, 42, 0)
    if plan.positions:
        assert plan.safe_des.dtype == (np.uint8 if use_orb else np.float32)
        assert plan.safe_des.shape[1] == (32 if use_orb else 128)
    return plan


def check():
    env = json.loads((VERIFIED / "environment.json").read_text())
    for f, h in env["sha256"].items():
        assert digest((ROOT / f).read_bytes()) == h, f
    assert cv2.__version__ == env["opencv"] and np.__version__ == env["numpy"]
    assert pipe.SIFT_RATIO_TEST == 0.75
    return env


def preflight():
    check()
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    r = []
    for item in manifest():
        if item["watermark"] != "ctu":
            continue
        host, raw = inputs(item)
        a, b = [prepare(host, (raw > 127).astype(np.uint8), flag) for flag in (False, True)]
        r.append(
            dict(
                image=item["image"],
                sift=len(a.positions),
                orb=len(b.positions),
                sift_refs=len(a.safe_kp),
                orb_refs=len(b.safe_kp),
            )
        )
    assert len(r) == 30
    save(OUT / "preflight.csv", r)
    print(
        "ROI count pairs",
        [(v["image"], v["sift"], v["orb"]) for v in r if v["sift"] != v["orb"]],
    )
    print("min refs", min(v["orb_refs"] for v in r), "min ROI", min(v["orb"] for v in r))


if __name__ == "__main__":
    preflight()

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "CODE",
    "Path",
    "ProcessPoolExecutor",
    "REF",
    "ROOT",
    "SEEDS",
    "VERIFIED",
    "aa",
    "as_completed",
    "catalog",
    "clock",
    "contextlib",
    "cv2",
    "digest",
    "inputs",
    "io",
    "json",
    "load",
    "manifest",
    "np",
    "pipe",
    "save",
]
