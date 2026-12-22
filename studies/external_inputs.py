"""Read the external sample files and regenerate controlled low-texture inputs."""

from study_inputs import Path, cv2, np, digest
import skimage
import sklearn
import matplotlib

FILES = (
    "astronaut.png brick.png camera.png cell.png chelsea.png clock_motion.png coffee.png "
    "coins.png color.png grass.png gravel.png hubble_deep_field.jpg ihc.png moon.png "
    "motorcycle_left.png retina.jpg rocket.jpg"
).split()
EXTERNAL = {Path(k).stem: Path(skimage.__file__).parent / "data" / k for k in FILES}
EXTERNAL.update(
    {
        k: Path(sklearn.__file__).parent / "datasets/images" / (k + ".jpg")
        for k in ("china", "flower")
    }
)
EXTERNAL["grace_hopper"] = (
    Path(matplotlib.__file__).parent / "mpl-data/sample_data/grace_hopper.jpg"
)
SMOOTH = (
    "astronaut camera chelsea coffee coins moon motorcycle_left rocket china flower".split()
)


def source(name, group):
    if group == "synthetic":
        x = np.full((512, 512, 3), 128, np.uint8)
        if name == "gradient":
            x[:] = np.linspace(0, 255, 512).astype(np.uint8)[None, :, None]
        return x, "synthetic", ""
    path = EXTERNAL[name]
    x = cv2.imread(str(path))
    assert x is not None
    if group == "smoothed":
        # Controlled perturbation of the host prior to embedding.
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=4.0)
        x = np.rint(128 + 0.65 * (x.astype(float) - 128)).clip(0, 255).astype(np.uint8)
    return (
        x,
        str(
            path.relative_to(
                path.parents[2]
                if name not in ("china", "flower", "grace_hopper")
                else path.parents[3]
            )
        ),
        digest(path.read_bytes()),
    )
