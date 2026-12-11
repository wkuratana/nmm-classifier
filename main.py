# Imports
import cv2
import os
import mediapipe as mp
import numpy as np
from padding import pad_span_feature_matrix
from validation import validate_span_features
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerResult,
)
from scipy.spatial.transform import Rotation
from preProcessingFunction import preProcessing

TARGET_FRAMES = 60
FPS = 30
NUM_BASE_FEATURES = 58
NUM_TOTAL_FEATURES = 117  # 58 static + 58 deltas + 1 detected_flag


# For a frame
def extract_nmm_features(
    video_path: str, 
    detector: FaceLandmarker,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    raw_features = []  # For 58-dim vectors (or NaNs if face missing)
    face_detected = []  # 1.0 or 0.0

    frame_index = start_frame
    while cap.isOpened() and frame_index < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR (OpenCV) to RGB (MediaPipe)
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
            mat = result.facial_transformation_matrixes[0]  # shape (4, 4)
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
    # Convert list of arrays for each frame to a single array where every row is a frame
    features = np.array(raw_features, dtype=np.float32)
    # Turn list of face detections bools (1s and 0s) to a 2D column vector for easy appending to ↑
    detected_flag = np.array(face_detected, dtype=np.float32)[:, None]

    # Find the frames where a face was detected
    valid_indices = np.where(detected_flag[:, 0] == 1.0)[0]
    # Interpolate values of frames where a face wasn't detected with nearest frames before and after
    if len(valid_indices) > 0:
        all_indices = np.arange(len(features))
        for col in range(58):
            features[:, col] = np.interp(all_indices, valid_indices, features[valid_indices, col])
    else:
        features = np.zeros_like(features)

    # Center neutral head pose
    # Don't let interpolated frames skew the baseline
    if len(valid_indices) > 0:
        median_pose = np.median(features[valid_indices, 52:58], axis=0)
        # Shift signer's neutral posture to 0.0, so non-zero is only for relative movement
        features[:, 52:58] -= median_pose

    # Compute frame-to-frame deltas
    # prepend=features[:1] makes the delta for frame 0 equal to 0
    deltas = np.diff(features, axis=0, prepend=features[:1])

    # Concatenate 58 (static) + 58 (deltas) + 1 (flag)
    final_vector = np.concatenate([features, deltas, detected_flag], axis=1)
    return final_vector

def extract_features_for_span(
    span: tuple[str, int, int, str | None, str | None, bool],
    # detector: FaceLandmarker,
    options
) -> tuple[np.ndarray, str | None, str | None]:
    '''
    Returns a numpy array that is of dimensions:
    `(num features = 117) x (num frames = 60)`

    Number of frames will always be 60. If a smaller span is passed, then it
    is front-padded. Add returned tuples to list.
    '''
    detector = vision.FaceLandmarker.create_from_options(options)
    video_path: str = span[0]
    start_frame: int = span[1]
    end_frame: int = span[2]
    label: str | None = span[3]
    value: str | None = span[4]
    should_pad: bool = span[5]
    span_features = extract_nmm_features(
        video_path=video_path,
        detector=detector,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    
    final_117_x_60: np.ndarray

    # Front-pad if bool is True (or enforce 60 frames) and transpose → (117, 60)
    if should_pad or span_features.shape[0] != TARGET_FRAMES:
        print(should_pad)
        print(span_features.shape)
        final_117_x_60 = pad_span_feature_matrix(span_features, FPS)
    else:
        final_117_x_60 = span_features.T.astype(np.float32)

    print(final_117_x_60.shape)

    return final_117_x_60, label, value


if __name__ == "__main__":
    video_path: str = os.path.join("data", "1-Introduction-SD.mov")
    xml_path: str = os.path.join("data", "xml_extract_1-Ben-Introduction_32.xml")
    model_path: str = "face_landmarker.task"
    pre_processing_output = preProcessing(video_path, xml_path)

    # Collect (features, label) tuple for every span 
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    # detector = vision.FaceLandmarker.create_from_options(options)

    for nmm in pre_processing_output:
        # span_features_label_value = extract_features_for_span(nmm, detector)
        span_features_label_value = extract_features_for_span(nmm, options)
        validate_span_features(span_features_label_value[0], span_features_label_value[1])
        print(span_features_label_value)

    # random_test = pre_processing_output[15]
    # random_output = extract_features_for_span(random_test, detector)

    # validate_span_features(random_output[0], random_output[1])

    # detector.close()
