# Imports
import cv2
import json
import os
import re
import time
from collections import Counter
import mediapipe as mp
import numpy as np
from padding import pad_span_feature_matrix
from validation import validate_span_features
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarkerOptions
from scipy.spatial.transform import Rotation
from pre_processing import pre_processing

TARGET_FRAMES = 60
TARGET_FPS = 30.0
NUM_BASE_FEATURES = 58
NUM_TOTAL_FEATURES = 117  # 58 static + 58 deltas + 1 detected_flag
MIN_DETECTION_RATE = 0.5  # Drop spans with <50% detected real frames
VIDEO_EXTENSIONS = (".mov", ".mp4")
NO_NMM_LABEL = "no_nmm"
MIN_CLASS_COUNT = 10  # Drop rare classes with fewer than 10 training spans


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

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = TARGET_FPS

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
    video_median_pose: np.ndarray,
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

    # Center neutral head pose using the whole video's baseline
    # Preserves held head positions (e.g., head turn/tilt) instead of zeroing out each span
    features[:, 52:58] -= video_median_pose

    # Compute frame-to-frame deltas
    # prepend=features[:1] makes the delta for frame 0 equal to 0
    deltas = np.diff(features, axis=0, prepend=features[:1])

    # Concatenate 58 (static) + 58 (deltas) + 1 (flag)
    final_vector = np.concatenate([features, deltas, detected_flag], axis=1)
    return final_vector


def extract_features_for_span(
    span: tuple[str, int, int, list[tuple[str, str]], bool],
    video_raw_features: np.ndarray,
    video_face_detected: np.ndarray,
    fps: float,
    video_median_pose: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]] | None:
    '''
    Returns `(features, padding_mask, active_labels)` where `features` 
    has shape `(num features = 117) x (num frames = 60)` and `padding_mask` 
    has shape `(60,)` with True for padded frames, False for real frames.

    Number of frames will always be 60. If a smaller span is passed, then it's
    front-padded.
    '''
    start_frame: int = span[1]
    end_frame: int = span[2]
    active_labels: list[tuple[str, str]] = span[3]

    span_features = extract_nmm_features(
        video_raw_features=video_raw_features,
        video_face_detected=video_face_detected,
        fps=fps,
        start_frame=start_frame,
        end_frame=end_frame,
        video_median_pose=video_median_pose,
    )

    # Skip spans that were unreadable or had too few detected faces
    if span_features is None:
        return None

    # Enforce 60 frames (front-padding shorter spans) and transpose → (117, 60)
    final_117_x_60, padding_mask = pad_span_feature_matrix(span_features, TARGET_FRAMES)

    return final_117_x_60, padding_mask, active_labels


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


def normalize_label_pair(label: str, value: str) -> tuple[str, str]:
    '''
    Standardizes typos, story-specific values, and intensity prefixes
    to merge sparse variants into cleaner multi-label targets
    '''
    # Collapse character-specific role shift names
    if label == "role shift":
        return (label, "active")

    # Merge secondary rhetorical question tag into rhq
    if label == "rhetorical question" and value == "rhq2":
        return (label, "rhq")

    # Fix SignStream typo in nose annotations
    if label == "nose" and value in {"slightly wrinkle", "slightly wrinkled"}:
        return (label, "wrinkle")

    # Collapse slight/rapid/slow phrasing in head nod & shake
    if label in {"head mvmt: nod", "head mvmt: shake"}:
        if "rapid" in value:
            return (label, "rapid")
        if "single" in value:
            return (label, "single")
        if "slow" in value:
            return (label, "slow")

    # Strip intensity prefixes (slightly / further / less / more) on physical channels
    for prefix in ("slightly ", "further ", "less ", "more "):
        if value.startswith(prefix):
            value = value.removeprefix(prefix)
            break

    # Align eye aperture wording after stripping intensity prefixes
    if label == "eye aperture":
        aperture_map = {
            "lowered": "lowered lid",
            "squinted": "squint",
            "wider": "wide",
        }
        value = aperture_map.get(value, value)

    return (label, value)


def encode_multilabel_targets(
    all_labels: list[list[tuple[str, str]]],
    class_names: list[str] | None = None,
    min_count: int = 1,
    normalize: bool = True,
) -> tuple[np.ndarray, list[str]]:
    '''
    Per-span `(label, value)` lists → binary multi-hot matrix
    of shape `(N, C)` (dtype `float32`) and matching `class_names` list.
    All-zero row = `no_nmm`
    '''
    # Convert each span's labels into a deduplicated set of "label::value" keys
    span_key_sets: list[set[str]] = []
    for span_labels in all_labels:
        keys: set[str] = set()
        for label, value in span_labels:
            if normalize:
                label, value = normalize_label_pair(label, value)
            keys.add(f"{label}::{value}")
        span_key_sets.append(keys)

    if class_names is None:
        # Discover classes dynamically from this split (typically training)
        pair_counts = Counter(
            key
            for keys in span_key_sets
            for key in keys
        )
        class_names = sorted(
            name for name, count in pair_counts.items()
            if count >= min_count
        )

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    y_multihot = np.zeros((len(all_labels), len(class_names)), dtype=np.float32)
    skipped_unseen: Counter[str] = Counter()

    for row_idx, keys in enumerate(span_key_sets):
        for key in keys:
            if key in class_to_idx:
                y_multihot[row_idx, class_to_idx[key]] = 1.0
            else:
                skipped_unseen[key] += 1

    if skipped_unseen:
        print(f"Skipped {len(skipped_unseen)} unseen/rare classes: {dict(skipped_unseen)}")

    return y_multihot, class_names


def build_dataset_from_folder(
    split_folder: str,
    options: FaceLandmarkerOptions,
) -> tuple[np.ndarray, np.ndarray, list[list[tuple[str, str]]]]:
    '''
    Processes every video/XML pair in `<split_folder>/videos` and `<split_folder>/xml`.

    Returns numpy array of shape `(N, 117, 60)`, 
    numpy array of shape `(N, 60)`, dtype `bool` (True = padded), and
    ordered list of active `(label, value)` lists per span (empty list = no_nmm)
    '''
    split_name = os.path.basename(os.path.normpath(split_folder))
    videos_dir = os.path.join(split_folder, "videos")
    xml_dir = os.path.join(split_folder, "xml")

    video_folders = sorted(
        f for f in os.listdir(videos_dir)
        if os.path.isdir(os.path.join(videos_dir, f))
    )

    # Pre-collect all (folder, xml, video) jobs so we know total count and catch missing XMLs early
    video_jobs: list[tuple[str, str, str, str]] = []
    for video_folder in video_folders:
        folder_path = os.path.join(videos_dir, video_folder)
        xml_path = find_matching_xml(video_folder, xml_dir)

        video_files = sorted(
            f for f in os.listdir(folder_path)
            if f.lower().endswith(VIDEO_EXTENSIONS)
        )
        for video_file in video_files:
            video_path = os.path.join(folder_path, video_file)
            video_jobs.append((video_folder, video_file, video_path, xml_path))

    total_videos = len(video_jobs)
    print(
        f"[{split_name}] Found {len(video_folders)} session folders ({total_videos} videos)",
        flush=True,
    )

    all_features: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_labels: list[list[tuple[str, str]]] = []
    split_start = time.perf_counter()

    # Videos are in unique subfolders
    for idx, (video_folder, video_file, video_path, xml_path) in enumerate(video_jobs, start=1):
        video_start = time.perf_counter()
        print(
            f"[{split_name}] ({idx}/{total_videos}) {video_folder}/{video_file}...",
            flush=True,
        )

        pre_processing_output = pre_processing(video_path, xml_path)

        # Extract all frames once per video, then slice spans in memory
        video_raw_features, video_face_detected, fps = extract_video_raw_features(
            video_path, options
        )

        # Compute signer's neutral head pose across all detected frames in this video
        valid_video_frames = np.where(video_face_detected == 1.0)[0]
        if len(valid_video_frames) == 0:
            print(
                f"  → Skipped (0 detected faces across {len(video_face_detected)} frames)",
                flush=True,
            )
            continue
        video_median_pose = np.median(
            video_raw_features[valid_video_frames, 52:58], axis=0
        ).astype(np.float32)

        kept_spans = 0
        for nmm in pre_processing_output:
            span_result = extract_features_for_span(
                nmm, video_raw_features, video_face_detected, fps, video_median_pose
            )
            if span_result is None:
                continue

            features_117_x_60, padding_mask, active_labels = span_result
            validate_span_features(
                features_117_x_60,
                active_labels if active_labels else NO_NMM_LABEL,
                padding_mask,
            )

            all_features.append(features_117_x_60)
            all_masks.append(padding_mask)
            all_labels.append(active_labels)
            kept_spans += 1

        elapsed = time.perf_counter() - video_start
        num_frames = len(video_face_detected)
        proc_fps = num_frames / elapsed if elapsed > 0 else 0.0
        det_pct = float(video_face_detected.mean()) * 100.0 if num_frames > 0 else 0.0
        print(
            f"  → Done in {elapsed:.1f}s ({proc_fps:.1f} fps) | "
            f"frames={num_frames}, face_det={det_pct:.1f}%, "
            f"kept {kept_spans}/{len(pre_processing_output)} spans",
            flush=True,
        )

    total_min = (time.perf_counter() - split_start) / 60.0
    print(
        f"[{split_name}] Finished {total_videos} videos in {total_min:.1f} min "
        f"→ {len(all_features)} total valid spans",
        flush=True,
    )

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


def main(
    data_root: str = ".",
    output_dir: str = ".",
    model_path: str = "face_landmarker.task",
) -> None:
    '''
    Runs dataset extraction across training, validating, and testing splits
    and saves `{split}_raw.npz` files to `output_dir`
    '''
    os.makedirs(output_dir, exist_ok=True)
    train_dir = os.path.join(data_root, "training")
    assert os.path.isdir(train_dir), f"Missing training folder at '{train_dir}'"

    # Collect (features, mask, active_labels) for every unified span
    print(f"Loading FaceLandmarker model from '{model_path}'...", flush=True)
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )

    pipeline_start = time.perf_counter()
    # Process training first so class_names defines the column order for all splits
    class_names: list[str] | None = None
    for split in ["training", "validating", "testing"]:
        split_path = os.path.join(data_root, split)
        if not os.path.isdir(split_path):
            print(f"[{split}] Folder not found at '{split_path}' → skipping", flush=True)
            continue

        print(f"\n=== Starting split: {split} ===", flush=True)
        split_X, split_masks, split_raw_labels = build_dataset_from_folder(split_path, options)
        split_y, class_names = encode_multilabel_targets(
            split_raw_labels,
            class_names=class_names,
            min_count=MIN_CLASS_COUNT,
        )

        no_nmm_count = int((split_y.sum(axis=1) == 0).sum()) if len(split_y) > 0 else 0
        print(
            f"[{split}] Loaded {split_X.shape[0]} spans → X {split_X.shape}, "
            f"y {split_y.shape} ({no_nmm_count} no_nmm spans)",
            flush=True,
        )

        # Save raw labels as JSON strings
        raw_labels_json = np.array([json.dumps(lbls) for lbls in split_raw_labels])
        out_path = os.path.join(output_dir, f"{split}_raw.npz")
        print(f"[{split}] Saving compressed dataset to '{out_path}'...", flush=True)

        np.savez_compressed(
            out_path,
            X=split_X,
            padding_masks=split_masks,
            y=split_y,
            class_names=np.array(class_names),
            raw_labels=raw_labels_json,
        )
        print(f"[{split}] Saved '{out_path}'", flush=True)

    total_min = (time.perf_counter() - pipeline_start) / 60.0
    print(f"\nAll splits complete in {total_min:.1f} min.", flush=True)


if __name__ == "__main__":
    main()