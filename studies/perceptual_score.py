"""Paired full reference evaluation on unresized images and crops. No adaptation of weights."""

from pathlib import Path
import sys
import os
import hashlib
import json
import time
import shutil
import numpy as np
import pandas as pd
import cv2

here = Path(__file__).resolve().parent
root = here.parents[2]
pack = root / "tmp/iqapack"
sys.path.insert(0, str(pack))
import torch
import torchvision
import lpips
from DISTS_pytorch import DISTS

torch.set_num_threads(4)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
cv2.setNumThreads(1)
torch.hub.set_dir(str(pack / "hub"))
cache = pack / "hub/checkpoints"
cache.mkdir(exist_ok=True, parents=True)
model = "vgg16-397923af.pth"
if not (cache / model).exists():
    try:
        os.link(pack / model, cache / model)
    except OSError:
        shutil.copyfile(pack / model, cache / model)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


files = [
    cache / model,
    pack / "DISTS_pytorch/weights.pt",
    pack / "lpips/weights/v0.1/vgg.pth",
    here / "pairs.csv",
    here / "crops.csv",
]
hashes = {str(f.relative_to(root)): digest(f) for f in files}
assert (
    hashes[str(files[0].relative_to(root))]
    == "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Starting", device, flush=True)
net = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval()
dist = DISTS(load_weights=False)
weights = torch.load(files[1], map_location="cpu", weights_only=True)
assert set(weights) == {"alpha", "beta"}
with torch.no_grad():
    for k, v in weights.items():
        getattr(dist, k).copy_(v)
dist = dist.to(device).eval()
assert torch.equal(net.net.slice1[0].weight, dist.stage1[0].weight)
print("Models ready", flush=True)


@torch.inference_mode()
def compute(a, b):
    def data(images):
        return (
            torch.from_numpy(np.stack(images))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device=device, dtype=torch.float32)
            / 255.0
        )

    x, y = data(a), data(b)
    u = net(2 * x - 1, 2 * y - 1).flatten().cpu().numpy()
    v = dist(x, y, require_grad=False, batch_average=False).flatten().cpu().numpy()
    assert len(u) == len(v) == len(a) and np.isfinite(u).all() and np.isfinite(v).all()
    assert min(u.min(), v.min()) >= -1e-5
    return np.stack([u, v], axis=1)


def image(p, sha):
    im = cv2.imread(str(root / p))
    assert hashlib.sha256(im.tobytes()).hexdigest() == sha
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


pairs = pd.read_csv(here / "pairs.csv")
crops = pd.read_csv(here / "crops.csv")
df = []
checks = []
start = time.time()
for i, r in enumerate(pairs.itertuples(), 1):
    a = image(r.source, r.sha_src)
    b = image(r.marked, r.sha_mark)
    case = dict(group=r.group, image=r.image, logo=r.logo)
    H, W = a.shape[:2]
    c = crops[(crops.group == r.group) & (crops.image == r.image)]
    assert len(c) == 5 * r.nroi
    if i == 1:
        zero = compute([a[:128, :128]], [a[:128, :128]])[0]
        assert np.abs(zero).max() < 1e-5
        checks.append(dict(name="identity", lpips=float(zero[0]), dists=float(zero[1])))
    u, v = compute([a], [b])[0]
    df.append(dict(**case, scope="full", roi=0, x=0, y=0, width=W, height=H, lpips=u, dists=v))
    y0 = cv2.cvtColor(a, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)

    def m(x):
        return cv2.blur(x, (9, 9))

    sd = np.sqrt(np.maximum(0, m(y0 * y0) - m(y0) ** 2))
    mask = sd <= c.threshold.iloc[0]
    meta = []
    for j, rc in c.groupby("roi"):
        rx, ry = map(int, rc[["rx", "ry"]].iloc[0])
        for w in rc.itertuples():
            meta.append(
                dict(
                    **case,
                    scope=w.area + str(w.side),
                    roi=j,
                    x=w.x,
                    y=w.y,
                    width=w.side,
                    height=w.side,
                    sd=w.sd,
                    fraction=w.fraction,
                )
            )
        # Select the 64x64 square with greatest coverage of original smooth pixels.
        # Compare it to a disjoint 64x64 square in the same ROI with highest local contrast.
        y, x = np.mgrid[ry : ry + 121 : 8, rx : rx + 121 : 8]
        x = x.ravel()
        y = y.ravel()

        def mean(u):
            z = cv2.integral(u[ry : ry + 184, rx : rx + 184].astype(float))
            X = x - rx
            Y = y - ry
            return (z[Y + 64, X + 64] + z[Y, X] - z[Y + 64, X] - z[Y, X + 64]) / 4096

        f = mean(mask)
        s = mean(sd)
        k = np.lexsort((x, y, s, -f))[0]
        separate = (abs(x - x[k]) >= 64) | (abs(y - y[k]) >= 64)
        index = np.argmax(np.where(separate, s, -1))
        for typ, id_ in [("maxcoverage64", k), ("contrast64", index)]:
            meta.append(
                dict(
                    **case,
                    scope=typ,
                    roi=j,
                    x=x[id_],
                    y=y[id_],
                    width=64,
                    height=64,
                    sd=s[id_],
                    fraction=f[id_],
                )
            )
    for size in (64, 128, 184):
        batch = [w for w in meta if w["width"] == size]

        def cuts(im):
            return [im[z["y"] : z["y"] + size, z["x"] : z["x"] + size] for z in batch]

        A, B = cuts(a), cuts(b)
        uv = compute(A, B)
        if i in (1, 59, 118) and size == 64:
            single = compute(B[:1], A[:1])[0]
            assert np.allclose(single, uv[0], atol=2e-5)
            checks.append(
                dict(
                    name="symmetry_batch_" + str(i),
                    lpips=float(single[0] - uv[0, 0]),
                    dists=float(single[1] - uv[0, 1]),
                )
            )
        for w, (u, v) in zip(batch, uv):
            w.update(lpips=u, dists=v)
            df.append(w)
    if i % 10 == 0 or i == len(pairs):
        print(i, r.group, r.image, round(time.time() - start, 2), flush=True)
        pd.DataFrame(df).to_csv(here / "scores.csv", index=False, float_format="%.10g")
assert len(df) == 118 + 135 * 2 * 7
info = dict(
    torch=torch.__version__,
    torchvision=torchvision.__version__,
    numpy=np.__version__,
    cv2=cv2.__version__,
    device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
    lpips="0.1.4 VGG v0.1",
    dists="DISTS-pytorch 0.1",
    tf32=False,
    hashes=hashes,
    checks=checks,
    elapsed_s=time.time() - start,
)
(here / "environment.json").write_text(json.dumps(info, indent=2))
