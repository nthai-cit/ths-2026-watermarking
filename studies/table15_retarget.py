"""Additional C38 sensitivity: use the observed D PSNR for the two discontinuous texmos pairs."""

from table15_evaluate import (
    FULL,
    PRE,
    Watermarker,
    calibrate,
    cv2,
    digest,
    execute,
    jobs,
    json,
    network,
    np,
    pix,
    read_input,
    run,
    structural_similarity,
)


def matched(r):
    rows = jobs()
    target = next(
        x["psnr"]
        for x in rows
        if x["group"] == "C38"
        and x["method"] == "D"
        and x["image"] == r["image"]
        and x["logo"] == r["logo"]
    )
    assert abs(target - 38.0) > 0.2
    y, w = read_input(r["image"], r["logo"], 1024)
    if r["method"] == "Hamidi":

        def render(a):
            return pix(Watermarker(alpha=a).embed(y.astype(np.float32), w * 255, key=123))

        bounds = (0.5, 20.0)
    else:
        render = network().renderer(y, w)
        bounds = (1.0, 1.4)
    a, history = calibrate(render, y, target, *bounds)
    im = render(a)
    job = r["job"] + "M"
    ps = cv2.PSNR(y, im)
    assert abs(ps - target) < 0.1
    assert cv2.imwrite(str(PRE / (job + ".png")), im)
    r.update(
        job=job,
        group="C38M",
        alpha=a,
        history=history,
        marked_sha256=digest(im),
        gap=ps - target,
        target=target,
        psnr=ps,
        ssim=structural_similarity(y, im, data_range=255),
    )
    (FULL / "extra" / f"{job}.json").write_text(json.dumps(r))
    return run(r)


if __name__ == "__main__":
    (FULL / "extra").mkdir(exist_ok=True)
    rows = [
        r
        for r in jobs()
        if r["group"] == "C38" and r["method"] != "D" and r["image"] == "texmos3.s512"
    ]
    assert len(rows) == 4
    execute(matched, rows, 2, "retarget")
