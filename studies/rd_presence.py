"""Exploratory logo agreement only. The production codec is unchanged."""

from rd_core import (
    OUT,
    cv2,
    digest,
    getmain,
    inputs,
    jobs,
    metrics,
    now,
    np,
    os,
    pipe,
    poolrun,
    refs,
    scenarios,
    writecsv,
    writejson,
)

B = OUT / "presence"
# Fixed prior to this diagnostic. The threshold is descriptive, not fitted or validated for deployment.
RULE = dict(
    bits=4096,
    max_errors=409,
    positive=["clean", "rotate30", "jpeg80", "mask20"],
    negative=["unmarked", "wrong_seed", "different_host", "other_logo"],
    seeds=list(range(1000, 2000)),
    different_host="all other 29 unmarked hosts, adjusted to target shape only when required",
    interpretation="Agreement to registered logo after decoding. No authentication claim. No selection from scored controls.",
    exploratory_thresholds_pct=[1, 2, 5, 10, 12.5, 15, 20, 25, 30],
)


def results(job):
    item, q = job
    key = q["image"]
    mark = q["watermark"]
    path = B / "pairs" / (key + "_" + mark + ".csv")
    if path.exists():
        return "saved " + path.stem
    h, wm, p, a, img = getmain(item, q)
    ref = refs(key, mark)

    def decode_image(image, seed=42):
        return pipe.extract_watermark(
            image, p.safe_des, p.safe_kp, a, p.positions, wm.shape, seed
        )

    rows = []

    def record(category, source, b, seed=42, resized=False):
        values = metrics(b, wm)
        rows.append(
            dict(
                image=key,
                watermark=mark,
                nroi=len(p.positions),
                alpha=a,
                category=category,
                source=source,
                seed=seed,
                resized=int(resized),
                predicted_one=b.mean(),
                original_one=wm.mean(),
                accepted=int(values["errors"] <= RULE["max_errors"]),
                **values,
            )
        )

    obs = []
    original = pipe._soft_votes

    def capture(values, a):
        v = original(values, a)
        obs.append(v)
        return v

    try:
        pipe._soft_votes = capture
        correct = decode_image(img)
    finally:
        pipe._soft_votes = original
    assert (
        len(obs) == 1
        and digest(correct.tobytes()) == ref["Original_No_Attack", 0]["bits_sha256"]
    )
    record("clean", key, correct)
    keys = {"Rotate_30deg": "rotate30", "JPEG_Q80": "jpeg80", "CenterCrop_20%": "mask20"}
    for attack, _, seed, fn in scenarios("texture"):
        if attack in keys:
            out = decode_image(fn(img))
            assert digest(out.tobytes()) == ref[attack, 0]["bits_sha256"]
            record(keys[attack], key, out)
    record("unmarked", key, decode_image(h))
    record("all_ones", key, np.ones_like(wm))
    record("all_zeros", key, np.zeros_like(wm))
    # Only the bit ordering depends on seed. Reuse the fixed coefficient observations.
    v = obs[0]
    restored = np.empty_like(v)
    for seed in RULE["seeds"]:
        for rank in range(len(v)):
            restored[rank, pipe._roi_order(wm.size, seed, rank)] = v[rank]
        b = (restored.sum(axis=0) >= 0).astype(np.uint8).reshape(wm.shape)
        if seed in [1000, 1500, 1999]:
            assert np.array_equal(b, decode_image(img, seed))
        record("wrong_seed", key, b, seed)
    for it, other in jobs():
        if other["image"] == key and other["watermark"] != mark:
            _, _, _, _, im = getmain(it, other)
            record("other_logo", other["watermark"], decode_image(im))
        elif other["image"] != key and other["watermark"] == mark:
            x, _ = inputs(it)
            resized = x.shape != h.shape
            if resized:
                x = cv2.resize(x, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
            record("different_host", it["image"], decode_image(x), resized=resized)
    assert len(rows) == 1037
    writecsv(path, rows)
    return path.stem


if __name__ == "__main__":
    if not os.environ.get("RD_SHARD"):
        writejson(B / "protocol.json", dict(defined_before_scoring=now(), **RULE))
    poolrun("presence", results, jobs(), 3)
