import xml.etree.ElementTree as ET
import cv2
import numpy as np

# Body channels not visible to FaceLandmarker
IGNORED_LABELS = {"shoulders", "body lean", "neck"}

def pre_processing(video_path: str, xml_path: str) -> list[tuple[str, int, int, list[tuple[str, str]], bool]]:

    #open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    #read frames/second
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    # read TOTAL frames in video
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # seconds -> frame steps
    window_frames = round(2.0 * fps) # 2 seconds of frames
    min_frames = round(1.0 * fps) #minimum 1 second of frames
    # change stride to round(1.0 * fps) if we want 50% overlapping windows
    stride_frames = window_frames

    #parse XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()

    #(start_frame, end_frame, label, value)
    nmm_frame_intervals: list[tuple[int, int, str, str]] = []

    #Find NMMs
    for elem in root.iter("NON_MANUAL"):
        # label = elem.attrib.get("LABEL", "unknown")
        label = "unknown"
        for elem_label in elem.iter("LABEL"):
            if elem_label.text is not None:
                # strip whitespace and SignStream's single quotes (plus inner trailing spaces)
                label = elem_label.text.strip().strip("'").strip()
        value = "unknown"
        for elem_value in elem.iter("VALUE"):
            if elem_value.text is not None:
                value = elem_value.text.strip().strip("'").strip()

        # skip body-only channels that FaceLandmarker cannot see
        if label in IGNORED_LABELS:
            continue

        start_frame = max(0, int(elem.attrib["START_FRAME"]))
        end_frame = min(total_frame, int(elem.attrib["END_FRAME"]))

        #keep and add valid intervals
        if end_frame > start_frame:
            nmm_frame_intervals.append((start_frame, end_frame, label, value))
    #sort from start to end of video
    nmm_frame_intervals.sort(key = lambda x:x[0])

    #slice the whole video once into unified 2 second windows and collect all active NMMs per window
    all_spans: list[tuple[str, int, int, list[tuple[str, str]], bool]] = []
    cur_start_frame = 0

    while cur_start_frame < total_frame:
        splice_end = min(total_frame, cur_start_frame + window_frames)
        win_len = splice_end - cur_start_frame

        # skip trailing leftovers shorter than 1 second
        if win_len < min_frames:
            break

        needs_padding = win_len < window_frames

        # Don't add spans of black frames to span list
        check_frame = (cur_start_frame + splice_end) // 2
        if not is_frame_black(cap, check_frame):
            # gather all NMMs (both physical and grammatical) active in this window
            active_labels: list[tuple[str, str]] = []
            for nmm_start, nmm_end, marker_label, marker_value in nmm_frame_intervals:
                # stop checking once annotations start after this window
                if nmm_start >= splice_end:
                    break
                overlap = min(splice_end, nmm_end) - max(cur_start_frame, nmm_start)
                if overlap <= 0:
                    continue

                nmm_len = nmm_end - nmm_start
                # keep marker if it covers >=30% of the window, or >=50% of a short marker (>=3 frames)
                if overlap >= 0.3 * win_len or (overlap >= 0.5 * nmm_len and overlap >= 3):
                    pair = (marker_label, marker_value)
                    if pair not in active_labels:
                        active_labels.append(pair)

            all_spans.append((video_path, cur_start_frame, splice_end, active_labels, needs_padding))

        # update current start frame for next window
        cur_start_frame = cur_start_frame + stride_frames

    #close video
    cap.release()

    #return all our intervals
    return all_spans

def is_frame_black(cap, check_frame, threshold=10.0) -> bool:
    '''
    Returns true if the frame is black
    '''
    cap.set(cv2.CAP_PROP_POS_FRAMES, check_frame)
    ret, frame = cap.read()

    # Treat unreadable trailing frames as black so skipped
    if not ret or frame is None:
        return True

    # Convert to grayscale and check avg brightness (0–255)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < threshold