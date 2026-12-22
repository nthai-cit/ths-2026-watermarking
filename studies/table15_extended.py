"""Sensitivity protocol only. Re-evaluate every ReDMark strength clipped to 1 at 38 dB."""

from table15_evaluate import (
    FULL,
    PRE,
    calibrate,
    cv2,
    digest,
    execute,
    jobs,
    json,
    network,
    read_input,
    run,
    structural_similarity,
)


def extra(r):
    y, w = read_input(r["image"], r["logo"], 1024)
    render = network().renderer(y, w)
    a, history = calibrate(render, y, 38.0, 1.0, 1.4)
    im = render(a)
    job = r["job"] + "X"
    ps = cv2.PSNR(y, im)
    assert 1 < a < 1.4 and abs(ps - 38) < 0.01
    assert cv2.imwrite(str(PRE / (job + ".png")), im)
    r.update(
        job=job,
        group="C38X",
        alpha=a,
        history=history,
        marked_sha256=digest(im),
        gap=ps - 38,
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
        if r["group"] == "C38" and r["method"] == "ReDMark" and r["alpha"] == 1.0
    ]
    execute(extra, rows, 3, "extra")
