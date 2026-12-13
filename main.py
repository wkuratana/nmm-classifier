# Imports
import cv2
import os
import re
import mediapipe as mp
import numpy as np
from padding import pad_span_feature_matrix
from validation import validate_span_features
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerOptions
)
from scipy.spatial.transform import Rotation
from pre_processing import pre_processing

TARGET_FRAMES = 60
TARGET_FPS = 30.0
NUM_BASE_FEATURES = 58
NUM_TOTAL_FEATURES = 117  # 58 static + 58 deltas + 1 detected_flag
MIN_DETECTION_RATE = 0.5  # Drop spans with <50% detected real frames
VIDEO_EXTENSIONS = (".mov", ".mp4")
NO_NMM_LABEL = "no_nmm"


def extract_video_raw_features(
    video_path: str,
    options: FaceLandmarkerOptions,
) -> tuple[np.ndarray, np.ndarray, float]:
    '''
    Runs FaceLandmarker once sequentially across the whole video.
    Returns `(raw_features, face_detected, fps)` where `raw_features` 
    has shape `(num_frames, 58)` (NaN rows if face missing), and
    `face_detected` has shape `(num_frames,)` with 1.0 or 0.0
    '''
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS

    raw_features = []  # For 58-dim vectors (or NaNs if face missing)
    face_detected = []  # 1.0 or 0.0 bool

    with vision.FaceLandmarker.create_from_options(options) as detector:
        frame_index = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # BGR (OpenCV) → RGB (MediaPipe)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            # Increasing timestamp in ms
            timestamp_ms = int((frame_index / fps) * 1000)

            result = detector.detect_for_video(mp_image, timestamp_ms)
            if result.face_blendshapes and result.facial_transformation_matrixes:
                # 52 Blendshapes have shape (52,) → first 0–51 indices
                blendshapes = np.array(
                    [b.score for b in result.face_blendshapes[0]], dtype=np.float32
                )

                # 4x4 Matrix has 3 rotation angles + 3 translations. Shape is (6,) → indices 52–57
                mat = result.facial_transformation_matrixes[0]  # Shape (4, 4)
                rot_euler = Rotation.from_matrix(mat[:3, :3]).as_euler("xyz", degrees=False)
                translation = mat[:3, 3]  # [tx, ty, tz]

                # Combine into 58-dim vector
                frame_vec = np.concatenate([blendshapes, rot_euler, translation])
                raw_features.append(frame_vec)
                # Track whether face was detected for frame
                face_detected.append(1.0)
            else:
                # Face occluded by hands or out of frame
                raw_features.append(np.full(58, np.nan, dtype=np.float32))
                # Track whether face was detected for frame
                face_detected.append(0.0)

            frame_index += 1
    cap.release()
    if len(raw_features) == 0:
        return (
            np.zeros((0, NUM_BASE_FEATURES), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            fps
        )
    return (
        np.array(raw_features, dtype=np.float32),
        np.array(face_detected, dtype=np.float32),
        fps
    )


# For a span slice
def extract_nmm_features(
    video_raw_features: np.ndarray,
    video_face_detected: np.ndarray,
    fps: float,
    start_frame: int,
    end_frame: int,
) -> np.ndarray | None:
    features = video_raw_features[start_frame:end_frame].copy()
    detected_1d = video_face_detected[start_frame:end_frame].copy()

    # Unreadable/empty spans → skip
    if len(features) == 0:
        return None

    # Normalize high-FPS spans (60 fps) or >60-frame spans down to ~30 Hz before pose centering & deltas
    span_len = len(features)
    if fps > TARGET_FPS + 1.0 or span_len > TARGET_FRAMES:
        # Preserve real duration in 30 Hz frames (e.g., 1.5s @ 60fps = 90 → 45 frames)
        target_count = min(TARGET_FRAMES, max(1, round(span_len * (TARGET_FPS / fps))))
        keep_indices = np.linspace(0, span_len - 1, target_count).round().astype(int)
        features = features[keep_indices]
        detected_1d = detected_1d[keep_indices]
    # Turn face detections (1s and 0s) to a 2D column vector for easy appending to ↑
    detected_flag = detected_1d[:, None]

    # Find the frames where a face was detected
    valid_indices = np.where(detected_flag[:, 0] == 1.0)[0]
    # Drop all-zero or heavily occluded spans before they enter the dataset
    if len(valid_indices) == 0 or (len(valid_indices) / len(features)) < MIN_DETECTION_RATE:
        return None

    # Interpolate values of frames where a face wasn't detected with nearest frames before and after
    all_indices = np.arange(len(features))
    for col in range(58):
        features[:, col] = np.interp(all_indices, valid_indices, features[valid_indices, col])

    # Center neutral head pose
    # Don't let interpolated frames skew the baseline
    median_pose = np.median(features[valid_indices, 52:58], axis=0)
    # Signer's neutral posture to 0.0, so non-zero is only for relative movement
    features[:, 52:58] -= median_pose

    # Compute frame-to-frame deltas
    # prepend=features[:1] makes the delta for frame 0 equal to 0
    deltas = np.diff(features, axis=0, prepend=features[:1])

    # Concatenate 58 (static) + 58 (deltas) + 1 (flag)
    final_vector = np.concatenate([features, deltas, detected_flag], axis=1)
    return final_vector


def extract_features_for_span(
    span: tuple[str, int, int, str | None, str | None, bool],
    video_raw_features: np.ndarray,
    video_face_detected: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, str | None, str | None] | None:
    '''
    Returns `(features, padding_mask, label, value)` where `features` 
    has shape `(num features = 117) x (num frames = 60` and `padding_mask` 
    has shape `(60,)` with True for padded frames, False for real frames.

    Number of frames will always be 60. If a smaller span is passed, then it's
    front-padded.
    '''
    start_frame: int = span[1]
    end_frame: int = span[2]
    label: str | None = span[3]
    value: str | None = span[4]

    span_features = extract_nmm_features(
        video_raw_features=video_raw_features,
        video_face_detected=video_face_detected,
        fps=fps,
        start_frame=start_frame,
        end_frame=end_frame,
    )

    # Skip spans that were unreadable or had too few detected faces
    if span_features is None:
        return None

    # Enforce 60 frames (front-padding shorter spans) and transpose → (117, 60)
    final_117_x_60, padding_mask = pad_span_feature_matrix(span_features, TARGET_FRAMES)

    return final_117_x_60, padding_mask, label, value


def find_matching_xml(folder_name: str, xml_dir: str) -> str:
    """
    Matches a video folder to its XML file in `xml_dir`.
    """
    session_id = folder_name.removeprefix("video_")
    pattern = re.compile(
        rf"^(?:xml_extract_)?{re.escape(session_id)}(?:_\d+)?\.xml$",
        re.IGNORECASE,
    )

    candidates = [
        f for f in os.listdir(xml_dir)
        if pattern.match(f) and os.path.isfile(os.path.join(xml_dir, f))
    ]
    if len(candidates) == 1:
        return os.path.join(xml_dir, candidates[0])

    raise FileNotFoundError(
        f"Expected 1 matching XML for '{folder_name}' (session_id='{session_id}') "
        f"in '{xml_dir}', found {len(candidates)}: {candidates}"
    )


def build_dataset_from_folder(
    split_folder: str,
    options: FaceLandmarkerOptions,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str | None]]]:
    '''
    Processes every video/XML pair in `<split_folder>/videos` and `<split_folder>/xml`.

    Returns numpy array of shape `(N, 117, 60)`, 
    numpy array of shape `(N, 60)`, dtype `bool` (True = padded), and
    ordered list of `(label, value)` tuples
    '''
    videos_dir = os.path.join(split_folder, "videos")
    xml_dir = os.path.join(split_folder, "xml")

    video_folders = sorted(
        f for f in os.listdir(videos_dir)
        if os.path.isdir(os.path.join(videos_dir, f))
    )

    all_features: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_labels: list[tuple[str, str | None]] = []

    # Videos are in unique subfolders
    for video_folder in video_folders:
        folder_path = os.path.join(videos_dir, video_folder)
        xml_path = find_matching_xml(video_folder, xml_dir)

        video_files = sorted(
            f for f in os.listdir(folder_path)
            if f.lower().endswith(VIDEO_EXTENSIONS)
        )
        for video_file in video_files:
            video_path = os.path.join(folder_path, video_file)
            pre_processing_output = pre_processing(video_path, xml_path)

            # Extract all frames once per video, then slice spans in memory
            video_raw_features, video_face_detected, fps = extract_video_raw_features(
                video_path, options
            )

            for nmm in pre_processing_output:
                span_result = extract_features_for_span(
                    nmm, video_raw_features, video_face_detected, fps
                )
                if span_result is None:
                    continue

                features_117_x_60, padding_mask, label, value = span_result
                validate_span_features(features_117_x_60, label, padding_mask)

                # Map unlabeled gap spans (None) to explicit background label
                clean_label = label if label is not None else NO_NMM_LABEL
                all_features.append(features_117_x_60)
                all_masks.append(padding_mask)
                all_labels.append((clean_label, value))

    if not all_features:
        return (
            np.zeros((0, NUM_TOTAL_FEATURES, TARGET_FRAMES), dtype=np.float32),
            np.zeros((0, TARGET_FRAMES), dtype=bool),
            [],
        )

    # Stack into (N, 117, 60) and (N, 60) arrays
    x_tensor_np = np.stack(all_features, axis=0).astype(np.float32)
    masks_np = np.stack(all_masks, axis=0).astype(bool)
    return x_tensor_np, masks_np, all_labels

if __name__ == "__main__":
    model_path: str = "face_landmarker.task"

    # Collect (features, label) tuple for every span 
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )

    train_X, train_masks, train_labels = build_dataset_from_folder("training", options)
    print(f"Loaded {train_X.shape[0]} spans → shape {train_X.shape}")

    np.savez_compressed(
        "training_raw.npz",
        X=train_X,
        padding_masks=train_masks,
        labels=np.array(train_labels, dtype=object),
    )