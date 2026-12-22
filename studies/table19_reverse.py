"""Secondary sensitivity. Use the 256 HL-only clean PSNR as anchor throughout."""

import table19_run as t
from table19_run import load, save, OUT, digest
import json
import sys


def generate():
    items = {(v["image"], v["watermark"]): v for v in t.manifest()}
    rows = load(OUT / "prepare_quality.csv")
    ref = {
        (r["image"], r["watermark"]): r
        for r in rows
        if r["arm"] == "C" and r["mode"] == "fixed"
    }
    jobs = []
    for r in rows:
        if r["arm"] != "D2":
            continue
        key = r["image"], r["watermark"]
        goal = float(ref[key]["psnr"])
        a0 = int(r["alpha"])
        ps = float(r["psnr"])
        if abs(ps - goal) > 0.2:
            host, wm = t.init(items[key])
            v = t.Variant(t.plan_for(host, wm, 256), "D2")
            assert digest(v.render(a0, True).tobytes()) == r["marked"]
            a, trace = t.match(v, host, a0, goal, ps)
            img = v.render(a, True)
            ps = t.cv2.PSNR(host, img)
            r.update(
                mode="reverse",
                alpha=a,
                marked=digest(img.tobytes()),
                psnr=ps,
                ssim=t.pipe.ssim_func(host, img, channel_axis=2),
                search=json.dumps(trace),
            )
            print(key, a, goal, ps, ps - goal)
            jobs.append((items[key], r, "reverse"))
        else:
            r.update(search=json.dumps([[a0, ps]]))
        r.update(ref_psnr=goal, gap=ps - goal, eligible=int(abs(ps - goal) <= 0.2), matched=1)
    pairs = [r for r in rows if r["arm"] == "D2"]
    assert len(pairs) == 60 and len(jobs) == 2
    save(OUT / "reverse_quality.csv", pairs)
    return jobs


if __name__ == "__main__":
    t.check()
    jobs = generate()
    if "run" in sys.argv:
        (OUT / "reverse").mkdir(exist_ok=True)
        for job in jobs:
            print(t.run(job), flush=True)
