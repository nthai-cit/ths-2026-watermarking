"""Reconstruct all 239 attack settings plus the unmodified control in study order."""

from functools import partial
from study_inputs import cv2, np, pipe as p

ALIASES = {
    "No Attack": "Original_No_Attack",
    "JPEG_QF90": "JPEG_Q90",
    "SaltPepperNoise_0.01": "SaltPepper_0.01",
    "AverageFiltering_3x3": "Average_3x3",
    "MedianFiltering_3x3": "Median_3x3",
    "Rotation_10": "Rotate_10deg",
}
TUNING = {
    "Original_No_Attack": "clean",
    "JPEG_Q70": "jpeg70",
    "JPEG_Q50": "jpeg50",
    "SaltPepper_0.05": "saltpepper005",
    "Rotate_5deg": "rotate5",
    "CenterCrop_25%": "center25",
}
FAMILIES = {
    "Original": "clean",
    "JPEG": "jpeg",
    "SaltPepper": "saltpepper",
    "Sharpening": "sharpen",
    "Average": "average",
    "Median": "median",
    "Gaussian": "gaussian_filter",
    "GaussianBlur": "gaussian_filter",
    "Rotate": "rotate",
    "Cropping": "center",
    "CornerCrop": "corner",
    "CenterCrop": "center",
    "Scale": "scale",
    "Brightness": "brightness",
    "Contrast": "contrast",
    "BrightnessAdjustment": "brightness",
    "Speckle": "speckle",
    "Gamma": "gamma",
    "JPEG2000": "jpeg2000",
    "HistogramEqualization": "histogram",
}
RANDOM = {"saltpepper", "speckle", "gaussian_noise"}
SEEDS = range(1001, 1006)
WIDE_Q = (40, 50, 60, 70, 80, 90, 100)


def zoom(x, s):
    h, w = x.shape[:2]
    return cv2.warpAffine(
        x, cv2.getRotationMatrix2D((w / 2, h / 2), 0, s), (w, h), borderValue=(255,) * 3
    )


def shear(x, axis, v):
    h, w = x.shape[:2]
    m = np.array(
        [[1, v, -v * h / 2], [0, 1, 0]] if axis == "x" else [[1, 0, 0], [v, 1, -v * w / 2]],
        np.float64,
    )
    return cv2.warpAffine(x, m, (w, h), borderValue=(255,) * 3)


def jpeg_format(x, q, fmt):
    enc = getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_" + fmt)
    ok, data = cv2.imencode(
        ".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, enc]
    )
    assert ok
    blob = data.tobytes()
    sof = blob.index(b"\xff\xc0")
    assert blob[sof + 11] == {"444": 17, "420": 34}[fmt]
    return cv2.imdecode(data, 1)


def base_catalog():
    cases = {}

    def add(name, group, func, split="extra"):
        assert name not in cases
        cases[name] = (group, func, split)

    for name, fn in p.get_attack_scenarios():
        if name not in ALIASES:
            add(name, FAMILIES[name.split("_")[0]], fn, "main")
    assert len(cases) == 56
    for q in range(1, 101):
        if "JPEG_Q" + str(q) not in cases:
            add(
                "JPEG_Q" + str(q),
                "jpeg",
                lambda x, q=q: p.attack_jpeg(x, q),
                "main" if q in WIDE_Q else "sweep",
            )
    for pct in (90, 110):
        add(f"Zoom_{pct}", "zoom", lambda x, s=pct / 100: zoom(x, s), "main")
    combo = {
        "rotate5": lambda x: p.attack_rotation(x, 5),
        "resize09": lambda x: p.attack_scaling(x, 0.9),
        "center20": lambda x: p.attack_center_cropping(x, 20),
    }
    for q in [80, 50]:
        for tag, fn in combo.items():
            add(
                f"{tag}_jpeg{q}",
                "combined",
                lambda x, fn=fn, q=q: p.attack_jpeg(fn(x), q),
                "main",
            )
    for v in (0.5, 1.1, 1.5):
        add(f"Scale_{v}", "scale", lambda x, v=v: p.attack_scaling(x, v))
    for v in (0.8, 1.1):
        add(f"Gain_{v}", "contrast", lambda x, v=v: p.attack_contrast(x, v))
    for v in (-30, 30):
        add(
            f"Brightness_{v}",
            "brightness",
            lambda x, v=v: np.clip(x.astype(np.int16) + v, 0, 255).astype(np.uint8),
        )
    for v in (1.2, 1.5):
        add(f"Gamma_{v}", "gamma", lambda x, v=v: p.attack_gamma_correction(x, v))
    for axis in "xy":
        for v in (-0.1, -0.05, 0.05, 0.1):
            add(f"Shear_{axis}_{v}", "shear", lambda x, axis=axis, v=v: shear(x, axis, v))
    for v in (5, 7):
        add(f"Median_{v}x{v}", "median", lambda x, v=v: p.attack_median_filter(x, v))
    for v in (9, 11):
        add(
            f"Gaussian_{v}x{v}_s0.5",
            "gaussian_filter",
            lambda x, v=v: p.attack_gaussian_filter(x, v, 0.5),
        )
    add("Rotate_70deg", "rotate", lambda x: p.attack_rotation(x, 70))
    add(
        "GaussianNoise_var0.001",
        "gaussian_noise",
        lambda x: np.clip(
            x.astype(float) + np.random.normal(0, 255 * np.sqrt(0.001), x.shape), 0, 255
        ).astype(np.uint8),
    )
    for v in (0.001, 0.005):
        add(f"SaltPepper_{v}", "saltpepper", lambda x, v=v: p.attack_salt_pepper(x, v))
    for v in (0.001, 0.005, 0.01, 0.1):
        add(f"Speckle_var{v}", "speckle", lambda x, v=v: p.attack_speckle_noise(x, np.sqrt(v)))
    for q in (50, 80):
        for tag, fn in combo.items():
            add(
                f"{tag}_jpeg{q}_444",
                "combined444",
                lambda x, fn=fn, q=q: jpeg_format(fn(x), q, "444"),
            )
        add(f"jpeg{q}_444", "jpeg444", lambda x, q=q: jpeg_format(x, q, "444"))
    for rate in (100, 500):
        add(
            f"JP2_{rate}",
            "jpeg2000",
            lambda x, rate=rate: cv2.imdecode(
                cv2.imencode(".jp2", x, [cv2.IMWRITE_JPEG2000_COMPRESSION_X1000, rate])[1], 1
            ),
        )
    return cases


CASES = base_catalog()


COMBINED = {
    "jpeg80": lambda x: p.attack_jpeg(x, 80),
    "jpeg50": lambda x: p.attack_jpeg(x, 50),
    "rotate5": lambda x: p.attack_rotation(x, 5),
    "scale09": lambda x: p.attack_scaling(x, 0.9),
}


def catalog():
    """Yield protocol metadata and the corresponding image transformation."""
    tests = dict(CASES)
    cli = {k for k, fn in p.get_attack_scenarios() if k not in ALIASES}
    assert len(cli) == 56 and cli.issubset(tests)

    def seq(x, axis, v, fn):
        y = shear(x, axis, v)
        return fn(y) if fn else y

    for axis in "xy":
        for v in [-0.1, -0.075, -0.05, -0.03, 0.03, 0.05, 0.075, 0.1]:
            name = f"Shear_{axis}_{v}"
            if name not in tests:
                tests[name] = (
                    "shear_extra",
                    partial(seq, axis=axis, v=v, fn=None),
                    "extension",
                )
            else:
                for key, fn in COMBINED.items():
                    tests[name + "_" + key] = (
                        "shear_" + key,
                        partial(seq, axis=axis, v=v, fn=fn),
                        "extension",
                    )
    assert len(tests) == 240
    for name, (family, fn, split) in tests.items():
        meta = dict(
            attack=name,
            family=family,
            split=split,
            cli=int(name in cli),
            selection=int(name in TUNING),
            nseeds=5 if family in RANDOM else 1,
        )
        yield meta, fn
