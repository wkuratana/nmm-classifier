import xml.etree.ElementTree as ET
import cv2

def preProcessing(video_path: str, xml_path: str) -> list[tuple[str, int, int, str | None, bool]]:

    #open video file
    cap = cv2.VideoCapture(video_path)
    #read frames/second
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # read TOTAL frames in video
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    #close video
    cap.release()
    # seconds -> frame steps
    window_frames = round(2.0 * fps) # 2 seconds of frames
    min_frames = round(1.0 * fps) #minimum 1 second of frames

    #parse XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()

    #(start_frame, end_frame, label)
    nmm_frame_intervals: list[tuple[int, int, str]] = []

    #Find NMMs
    for elem in root.iter("NON_MANUAL"):
        label = elem.attrib.get("label", "unknown")
        start_frame = int(elem.attrib["start_frame"])
        end_frame = int(elem.attrib["end_frame"])

        #keep and add valid intervals
        if end_frame > start_frame:
            nmm_frame_intervals.append((start_frame, end_frame, label))
    #sort from start to end of video
    nmm_frame_intervals.sort(key = lambda x:x[0])

    
    nmm_spliced_frame_intervals: list[tuple[str, int, int, str | None, bool]] = []
    for nmm in nmm_frame_intervals:
        marker = nmm[0]
        nmm_end = nmm[1]
        marker_label = nmm[2]
        cur_start_frame = marker
        needs_padding = False
        while nmm_end - cur_start_frame >= window_frames:
            splice_end = cur_start_frame + window_frames
            nmm_spliced_frame_intervals.append((video_path, cur_start_frame, splice_end, marker_label, needs_padding))
            cur_start_frame = cur_start_frame + window_frames
        leftover_frames = nmm_end - cur_start_frame
        if leftover_frames == 0:
            needs_padding = False
        elif leftover_frames >= min_frames:
            needs_padding = False
            nmm_spliced_frame_intervals.append((video_path, cur_start_frame, nmm_end, marker_label, needs_padding))
        else:
            needs_padding = True
            nmm_spliced_frame_intervals.append((video_path, cur_start_frame, nmm_end, marker_label, needs_padding))

    check = 0
    gap_unlabeled_intervals: list[tuple[str, int, int, str | None, bool]] = []
    marker_label = None
    for nmm in nmm_frame_intervals:
        current_start, current_end, _ = nmm
        needs_padding = False
        if current_start > check:
            marker = check
            gap_end = current_start
            cur_start_frame = marker
            needs_padding = False
            while gap_end - cur_start_frame >= window_frames:
                    splice_end = cur_start_frame + window_frames
                    gap_unlabeled_intervals.append((video_path, cur_start_frame, splice_end, marker_label, needs_padding))
                    cur_start_frame = cur_start_frame + window_frames
            leftover_frames = gap_end - cur_start_frame
            if leftover_frames == 0:
                needs_padding = False
            elif leftover_frames >= min_frames:
                needs_padding = False
                gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end , marker_label, needs_padding))
            else:
                needs_padding = True
                gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end, marker_label, needs_padding))
            check = current_start
        check = max(check, current_end)

    if total_frame > check:
        marker = check
        gap_end = total_frame
        cur_start_frame = marker
        needs_padding = False
        while gap_end - cur_start_frame >= window_frames:
            splice_end = cur_start_frame + window_frames
            gap_unlabeled_intervals.append((video_path, cur_start_frame, splice_end, marker_label, needs_padding))
            cur_start_frame = cur_start_frame + window_frames
        leftover_frames = gap_end - cur_start_frame
        if leftover_frames == 0:
            needs_padding = False
        elif leftover_frames >= min_frames:
            needs_padding = False
            gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end, marker_label, needs_padding))
        else:
            needs_padding = True
            gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end, marker_label, needs_padding))
    all_spans: list[tuple[str, int, int, str | None, bool]] = (
        nmm_spliced_frame_intervals + gap_unlabeled_intervals
    )
    return all_spans

def helper_function():
    return
