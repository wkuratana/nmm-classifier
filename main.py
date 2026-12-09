# Imports
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation

from preProcessingFunction import preProcessing


def extract_nmm_features(video_path: str, model_path: str = "face_landmarker.task") -> np.ndarray:
    # Configure FaceLandmarker for video
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    raw_features = []  # For 58-dim vectors (or NaNs if face missing)
    face_detected = []  # 1.0 or 0.0

    frame_index = 0
    while cap.isOpened():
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
    detector.close()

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

if __name__ == "__main__":
    video_path: str = "1-Introduction-SD.mov"
    xml_path: str = "xml_extract_1-Ben-Introduction_32.xml"
    pre_processing_output = preProcessing(video_path, xml_path)

    for nmm in pre_processing_output:
        print(nmm)

    print(pre_processing_output[0])

    assert pre_processing_output[0] == ('1-Introduction-SD.mov', 109, 124, "'head pos: tilt fr/bk'", True)