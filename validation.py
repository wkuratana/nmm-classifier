import numpy as np
from main import extract_nmm_features

def validate_span_features(arr: np.ndarray, label: str | None = None):
    # Shape & finiteness
    assert arr.shape == (117, 60), f"Expected (117, 60), got {arr.shape}"
    assert arr.dtype == np.float32, f"Expected float32, got {arr.dtype}"
    assert np.isfinite(arr).all(), "Found NaN or Inf values"

    blendshapes = arr[0:52, :]
    pose = arr[52:58, :]
    deltas = arr[58:116, :]
    detected = arr[116, :]

    # 2. Value bounds
    assert (blendshapes >= 0.0).all() and (blendshapes <= 1.0).all(), "Blendshapes out of [0, 1]"
    assert np.isin(detected, [0.0, 1.0]).all(), "detected_flag must be binary"

    # 3. Head-pose centering check (on detected frames only)
    det_mask = detected == 1.0
    if det_mask.any():
        med_pose = np.median(pose[:, det_mask], axis=1)
        assert np.allclose(med_pose, 0.0, atol=1e-4), f"Pose not centered: {med_pose}"

    # 4. Detection rate warning (catches occluded/failed tracking spans)
    det_rate = detected.mean()
    if det_rate < 0.7:
        print(f"[WARN] Low detection rate ({det_rate:.1%}) for label={label}")
