"""Reproducible grayscale pilot for Table 23. See docs/studies.md for the input sources."""

import os

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ[k] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
import csv
import io
import json
import contextlib
import hashlib
import time
from pathlib import Path
import numpy as np
import cv2
import h5py
import scipy.io
import scipy.special
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code_wtm01/code_wtm01"
REF = ROOT / "outputs/table15_research"
OUT = ROOT / "outputs/table15_pilot"
EXT = ROOT / "tmp/t15_public"
for p in (OUT, OUT / "marked", OUT / "bits"):
    p.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(CODE))
from models import ctf5, watermark_pipeline as pipe

assert ctf5.pipe is pipe
cv2.setNumThreads(1)
cv2.setRNGSeed(42)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def load(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def bgr(y):
    return cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)


def pix(v):
    return np.clip(v, 0, 255).astype(np.uint8)


def digest(a):
    return sha(a.tobytes())


pinned = {
    "app.py": "41d509e8d1d01547d899286d96d93e6552f34a568fef8af037f1917040d18349",
    "DCT_coef.mat": "351358d6f2a0a0905f60a930a96762b78017cbea49c27ed976579bbdb4912951",
    "IDCT_coef.mat": "770bc9e7962370a7913157a5e94c40e426d8b9678b5f7c92e8c68a049b291e2a",
    "my_circular_layer.py": "5eca87e26eac699f23962df8e5985a2f2074d9993349bfe448778add170690d0",
    "sift_engine.py": "9ca305664b32b2e4f0901fbcefb346d52497f61632540174cbe59123d0d6d919",
    "test.py": "9edbdcca2935d11e72038a6a426cbe526fc9420147ea99b535bf3f5cc27b15e5",
    "transforms.py": "8713d02c61f061c3fb22e1a692fdec2236eb8a007ff0c0cf09595f04cb5965e2",
    "utils.py": "8c69163e7296e24daa55b7cbf2d4abed7e47c44daa3283c87877076f67a15d3b",
    "watermarker.py": "48ca1cd729419839ef7790783ade18ed1903a21de55ef6157674cc6437093b71",
    "weights_final.h5": "83cb8885a8974b775d6054ef3a743d8e368f8bad4c2a9ea7557f4abb659864fd",
}
for f, h in pinned.items():
    assert sha((EXT / f).read_bytes()) == h, f
assert not (EXT / "__init__.py").exists()
sys.path.insert(0, str(EXT.parent))
from t15_public.watermarker import Watermarker
from t15_public.sift_engine import SIFTEngine
from t15_public.transforms import apply_dwt, get_dct_blocks
from t15_public import utils as utils

assert all(
    Path(sys.modules["t15_public." + name].__file__).resolve() == EXT / (name + ".py")
    for name in ["watermarker", "sift_engine", "transforms", "utils"]
)

ORDER = np.array([i * 16 + (i + d) % 16 for d in range(16) for i in range(16)])
assert len(set(ORDER)) == 256


def packing(wm):
    copies = 4096 // wm.size
    bits = np.empty((256, 4, 4, 1), dtype="float32")
    bits[ORDER] = np.repeat(wm.reshape(-1, 4, 4, 1), copies, axis=0)
    return bits


def unpacking(bits, shape):
    copies = 4096 // int(np.prod(shape))
    votes = bits[ORDER].reshape(-1, copies, 16).sum(axis=1)
    return (votes > copies // 2).astype(np.uint8).reshape(shape)


def space(y):
    # Row-major 32 x 32 patches, each rearranged by TF space_to_depth(8).
    f = ((y.astype("float64") - 128.0) / 255.0).astype("float32")
    return f.reshape(16, 4, 8, 16, 4, 8).transpose(0, 3, 1, 4, 2, 5).reshape(256, 4, 4, 64)


def unspace(z):
    return z.reshape(16, 16, 4, 4, 8, 8).transpose(0, 2, 4, 1, 3, 5).reshape(512, 512)


class Red:
    def __init__(self):
        self.K = {}
        self.B = {}
        with h5py.File(EXT / "weights_final.h5", "r") as f:
            for name in (
                ["dct", "idct", "dec_output_depth2space"]
                + ["enc_conv" + str(i) for i in range(1, 6)]
                + ["dec_conv" + str(i) for i in range(1, 5)]
            ):
                g = f[name][name]
                self.K[name] = g["kernel:0"][()]
                if "bias:0" in g:
                    self.B[name] = g["bias:0"][()]
        assert len(self.K) == 12 and len(self.B) == 10
        for k in ("DCT_coef", "IDCT_coef"):
            m = scipy.io.loadmat(EXT / (k + ".mat"))[k].astype(np.float32).reshape(1, 1, 64, 64)
            np.testing.assert_array_equal(self.K[k[:-5].lower()], m)
        assert all(np.isfinite(x).all() for x in [*self.K.values(), *self.B.values()])

    def layer(self, x, name):
        k = self.K[name]
        if k.shape[0] == 2:
            # Right and bottom cyclic extension as in Conv2D_circular.call.
            x = np.concatenate(
                [np.roll(x, (-i, -j), axis=(1, 2)) for i in (0, 1) for j in (0, 1)], axis=3
            )
        v = (x.reshape(-1, x.shape[-1]) @ k.reshape(-1, k.shape[-1])).reshape(256, 4, 4, -1)
        if name not in self.B:
            return v
        v += self.B[name]
        if name == "dec_output_depth2space":
            return scipy.special.expit(v)
        return np.expm1(np.minimum(v, 0)) + np.maximum(v, 0)

    def residual(self, x, wm):
        z = np.concatenate([self.layer(x, "dct"), packing(wm)], axis=-1)
        for i in range(1, 6):
            z = self.layer(z, "enc_conv" + str(i))
        return self.layer(z, "idct")

    def scores(self, y):
        z = self.layer(space(y), "dct")
        for i in range(1, 5):
            z = self.layer(z, "dec_conv" + str(i))
        return self.layer(z, "dec_output_depth2space")

    def renderer(self, y, wm):
        x = space(y)
        res = self.residual(x, wm)
        np.testing.assert_array_equal(
            unspace(x), ((y.astype(float) - 128) / 255).astype("float32")
        )
        np.testing.assert_array_equal(unpacking(packing(wm), wm.shape), wm)

        def render(a):
            # Reference utils.tiling() uses double, test.py clips then truncates.
            return pix(unspace(x + np.float32(a) * res).astype(float) * 255 + 128)

        return render

    def decode(self, y, shape):
        return unpacking(self.scores(y) > 0.5, shape)


def inputs():
    data = load(ROOT / "experiments/hosts.csv")
    h = {x["host"]: x for x in load(REF / "host_inputs.csv")}
    logo = {(x["watermark"], int(x["side"])): x for x in load(REF / "logo_inputs.csv")}
    for name in ["4.2.07", "4.2.05"]:
        src = ROOT / next(r["source_path"] for r in data if r["image"] == name)
        y = gray(cv2.imread(str(src), cv2.IMREAD_COLOR))
        assert digest(y) == h[name]["gray512_sha256"] and y.shape == (512, 512)
        for logo_id in ["cict", "ctu"]:
            raw = cv2.imread(str(CODE / "data/watermark" / (logo_id + ".png")), 0)
            for side in [32, 64]:
                wm = (
                    (
                        raw
                        if side == 64
                        else cv2.resize(raw, (32, 32), interpolation=cv2.INTER_AREA)
                    )
                    > 127
                ).astype(np.uint8)
                assert digest(wm) == logo[logo_id, side]["bits_sha256"]
                yield name, logo_id, y, wm


def ham_probe(y, w):
    # 64 x 64 only. Confirm absence of any contribution from bits 1025..4096.
    assert w.size == 4096
    model = Watermarker(alpha=20.0)
    x = y.astype(np.float32)
    blocks = len(get_dct_blocks(apply_dwt(x)[1], model.block_size))
    other = w.copy()
    other.ravel()[blocks:] ^= 1
    e = model.embed(x, w * 255, key=123)
    assert blocks == 1024 and np.array_equal(e, model.embed(x, other * 255, key=123))
    try:
        model.extract(pix(e), key=123, wm_shape=w.shape)
    except IndexError as exc:
        return dict(
            available=blocks,
            requested=w.size,
            ignored=w.size - blocks,
            tail_flip_same=True,
            decode=type(exc).__name__,
        )
    raise AssertionError("Reassess capacity")


def gray_checked(im):
    if im.ndim == 2:
        return im
    y = gray(im)
    assert np.array_equal(im, bgr(y))
    return y


def conditions(y):
    scenarios = dict(pipe.get_attack_scenarios())
    for r in load(REF / "pilot_conditions.csv"):
        name = r["attack"]
        for seed in range(1001, 1006) if int(r["nseeds"]) == 5 else [0]:
            if seed:
                np.random.seed(seed)
            v = gray_checked(scenarios[name](y.copy()))
            assert v.shape == y.shape and v.dtype == np.uint8
            yield name, seed, v


def calibrate(render, y, target, lo, hi):
    # Clean image only. The target and bounds are fixed before decoding.
    history = []

    def ask(a):
        p = cv2.PSNR(y, render(a))
        history.append((float(a), float(p)))
        return p

    ask(lo)
    ask(hi)
    for _ in range(15):
        a = (lo + hi) * 0.5
        if ask(a) > target:
            lo = a
        else:
            hi = a
    chosen, p = min(history, key=lambda item: abs(item[1] - target))
    return chosen, history


def build_methods(net, y, w, tag):
    cv2.setRNGSeed(42)
    src = bgr(y)
    with contextlib.redirect_stdout(io.StringIO()):
        a, j, trials = ctf5.optimize_alpha_ctf5(
            src, w * 255, N=12, seed=42, use_affine_correction=True
        )
        plan = pipe.prepare_embedding(src, w, 12, 42, 0)
    assert len(plan.positions) > 0 and len(trials) == 5
    assert len(plan.positions) == next(x["roi_count"] for x in trials if x["alpha"] == a)
    (OUT / (tag + "_ctf.json")).write_text(json.dumps(trials, indent=2, default=float))

    def d_render(alpha):
        return gray_checked(plan.render(alpha))

    def d_dec(alpha, image):
        return lambda v: pipe.extract_watermark(
            bgr(v), plan.safe_des, plan.safe_kp, alpha, plan.positions, w.shape, 42
        )

    def rm_dec(alpha, image):
        return lambda v: net.decode(v, w.shape)

    methods = {
        "D": (d_render, d_dec, a, (50.0, 180.0), len(plan.positions)),
        "ReDMark": (net.renderer(y, w), rm_dec, 1.0, (0.2, 1.0), 4096 // w.size),
    }
    if w.size == 1024:
        array = y.astype(np.float32)
        ham = Watermarker(alpha=20.0)

        def embed(alpha):
            ham.alpha = float(alpha)
            return ham.embed(array, w * 255, key=123)

        def h_render(alpha):
            return pix(embed(alpha))

        def h_dec(alpha, image):
            # As in gui/app.py: capture features from the floating-point marked image.
            real = embed(alpha)
            assert np.array_equal(pix(real), image)
            engine = SIFTEngine()
            kp, des = engine.get_features(real)
            assert len(kp) > 4

            def decode(v):
                corrected = engine.correct_geometric_attacks(v.astype(np.float32), kp, des)
                return (ham.extract(corrected, key=123, wm_shape=w.shape) > 127).astype(
                    np.uint8
                )

            return decode

        methods["Hamidi"] = (h_render, h_dec, 20.0, (0.5, 20.0), 1)
    return methods


# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "Path",
    "SIFTEngine",
    "Watermarker",
    "apply_dwt",
    "contextlib",
    "cv2",
    "io",
    "json",
    "np",
    "pipe",
    "structural_similarity",
    "sys",
    "time",
]
