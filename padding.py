# Imports
import numpy as np

def pad_span_feature_matrix(
    span_feature_matrix: np.ndarray, 
    target_frames: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    '''
    Enforces a fixed frame count of `target_frames`.
    Shorter spans are front-padded with zero rows, and longer 
    spans are resampled down to `target_frames`.

    Returns a transposed matrix of shape `(num_features, target_frames)`, and
    a boolean `padding_mask` of shape `(target_frames,)` 
    (True = padded, False = real)
    '''
    num_frames, num_features = span_feature_matrix.shape
    padding_mask = np.zeros(target_frames, dtype=bool)

    if num_frames < target_frames:
        pad_len = target_frames - num_frames
        # Prepend zero rows to front-pad shorter spans
        pad_block = np.zeros((pad_len, num_features), dtype=np.float32)
        resized = np.vstack([pad_block, span_feature_matrix])
        padding_mask[:pad_len] = True  # True = padded frame, False = real frame
    elif num_frames > target_frames:
        # Uniformly sample indices to fit target_frames (e.g., 120 → 60 frames)
        sample_indices = np.linspace(0, num_frames - 1, target_frames).round().astype(int)
        resized = span_feature_matrix[sample_indices]
    else:
        resized = span_feature_matrix

    # Transpose (60, 117) → (117, 60)
    return resized.T.astype(np.float32), padding_mask