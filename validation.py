import numpy as np

def validate_span_features(
    arr: np.ndarray,
    label: str | None = None,
    padding_mask: np.ndarray | None = None,
):
    # Shape & finiteness
    assert arr.shape == (117, 60), f"Expected (117, 60), got {arr.shape}"
    assert arr.dtype == np.float32, f"Expected float32, got {arr.dtype}"
    assert np.isfinite(arr).all(), "Found NaN or Inf values"

    if padding_mask is not None:
        assert padding_mask.shape == (60,), f"Expected (60,), got {padding_mask.shape}"
        assert padding_mask.dtype == np.bool_, f"Expected bool, got {padding_mask.dtype}"

    blendshapes = arr[0:52, :]
    pose = arr[52:58, :]
    deltas = arr[58:116, :]
    detected = arr[116, :]

    # Value bounds
    assert (blendshapes >= 0.0).all() and (blendshapes <= 1.0).all(), "Blendshapes out of [0, 1]"
    assert np.isin(detected, [0.0, 1.0]).all(), "detected_flag must be binary"

    # Head-pose centering check (on detected frames only)
    det_mask = detected == 1.0
    if det_mask.any():
        med_pose = np.median(pose[:, det_mask], axis=1)
        assert np.allclose(med_pose, 0.0, atol=1e-4), f"Pose not centered: {med_pose}"

    # Detection rate warning (for occluded/failed tracking spans on real frames only)
    if padding_mask is not None:
        real_detected = detected[~padding_mask]
        det_rate = float(real_detected.mean()) if len(real_detected) > 0 else 0.0
    else:
        det_rate = float(detected.mean())
    if det_rate < 0.7:
        print(f"Low detection rate ({det_rate:.1%}) for label={label}")