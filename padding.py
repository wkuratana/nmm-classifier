# Imports
import numpy as np

'''
A function that takes in span feature matrix for a span that is less 
than 2 seconds long, and pads it for use in NMM feature extraction.
'''
def pad_span_feature_matrix(
    span_feature_matrix: np.ndarray, fps: int) -> np.ndarray:
    num_frames, num_features = span_feature_matrix.shape

    target_frames = fps * 2

    if num_frames < target_frames:
        pad_len = target_frames - num_frames
        # Prepend zero rows to front-pad shorter spans
        pad_block = np.zeros((pad_len, num_features), dtype=np.float32)
        padded = np.vstack([pad_block, span_feature_matrix])
    else:
        padded = span_feature_matrix

    # Transpose (60, 117) → (117, 60)
    return padded.T.astype(np.float32)