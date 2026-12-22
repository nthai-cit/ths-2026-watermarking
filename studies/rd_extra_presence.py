"""Apply the unchanged 409-error rule to eligible external photos, separately."""

from rd_core import (
    CODE,
    OUT,
    cv2,
    digest,
    json,
    load,
    metrics,
    np,
    pipe,
    poolrun,
    prepare,
    writecsv,
)
from external_inputs import source

P = OUT / "presence"
X = OUT / "texture"


def validate(item):
    image = item["image"]
    logo = item["watermark"]
    file = P / "external" / (image + "_" + logo + ".csv")
    if file.exists():
        return "saved " + file.stem
    d = json.loads((X / "pairs" / ("external_" + file.stem + ".json")).read_text())
    info = d["info"]
    assert info["nroi"] > 0
    protocol = json.loads((P / "protocol.json").read_text())
    assert protocol["max_errors"] == 409
    h = source(image, "external")[0]
    wm = (cv2.imread(str(CODE / "data/watermark" / (logo + ".png")), 0) > 127).astype("uint8")
    p = prepare(h, wm, False)
    a = info["alpha"]
    img = p.render(a)
    assert digest(img.tobytes()) == info["marked"]

    def dec(x, seed=42):
        return pipe.extract_watermark(x, p.safe_des, p.safe_kp, a, p.positions, wm.shape, seed)

    out = []

    def rec(k, b, seed=42):
        m = metrics(b, wm)
        out.append(
            dict(
                image=image,
                watermark=logo,
                category=k,
                seed=seed,
                alpha=a,
                nroi=info["nroi"],
                accepted=int(m["errors"] <= 409),
                **m,
            )
        )

    cache = []
    old = pipe._soft_votes

    def hook(x, a):
        z = old(x, a)
        cache.append(z)
        return z

    try:
        pipe._soft_votes = hook
        b = dec(img)
    finally:
        pipe._soft_votes = old
    assert len(cache) == 1
    rec("clean", b)
    assert out[-1]["hash"] == next(r["hash"] for r in d["results"] if r["family"] == "clean")
    rec("unmarked", dec(h))
    complement = next(k for k in ["ctu", "cict"] if k != logo)
    rec(
        "other_logo",
        dec(cv2.imread(str(X / "marked" / ("external_" + image + "_" + complement + ".png")))),
    )
    v = cache[0]
    ordered = np.empty_like(v)
    for seed in protocol["seeds"]:
        for i in range(len(v)):
            ordered[i, pipe._roi_order(wm.size, seed, i)] = v[i]
        b = (ordered.sum(axis=0) >= 0).astype("uint8").reshape(wm.shape)
        if seed in (1000, 1999):
            assert np.array_equal(b, dec(img, seed))
        rec("wrong_seed", b, seed)
    writecsv(file, out)
    return file.stem


if __name__ == "__main__":
    tasks = [
        r
        for r in load(OUT / "summary/texture_inputs.csv")
        if r["group"] == "external" and r["status"] == "ok"
    ]
    assert len(tasks) == 38
    poolrun("external_presence", validate, tasks, 3)
