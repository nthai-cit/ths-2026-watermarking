"""Run from the extracted repository root with its locked Python environment."""
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import numpy as np
import cv2
sys.path.insert(0, str(Path.cwd()))
from models import watermark_pipeline as model

distances = [0.0, 0.125, 25.875, 26.0, 26.125]
points = [cv2.KeyPoint(128 + d, 128.0, 1.0) for d in distances]
descriptors = np.arange(len(points) * 128, dtype=np.float32).reshape(-1, 128)
detector = Mock()
detector.detectAndCompute.return_value = (points, descriptors)
with patch.object(model.cv2, 'SIFT_create', return_value=detector):
    plan = model.prepare_embedding(np.zeros((256, 256, 3), dtype=np.uint8),
                                   np.zeros((64, 64), dtype=np.uint8), N=12, seed=42, inner_ratio=0)
filtered, kept = model.filter_keypoints_in_annulus(points, descriptors, 128, 128, 0, 26)
for name, result in [('embedding', plan[-1]), ('registration filter', filtered)]:
    values = [point.pt[0] - 128 for point in result]
    assert values == distances[1:3], (name, values)
    print(name, 'eligible distances', values)
assert np.array_equal(kept, descriptors[1:3])
print('PASS strict lower and upper bounds. Synthetic keypoints only.')
