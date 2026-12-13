import xml.etree.ElementTree as ET
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerResult,
)

def preProcessing(video_path: str, xml_path: str) -> list[tuple[str, int, int, str | None, str | None, bool]]:

    #open video file
    cap = cv2.VideoCapture(video_path)
    #read frames/second
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # read TOTAL frames in video
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # [(video frame), (video frame)], (video frame)

    # seconds -> frame steps
    window_frames = round(2.0 * fps) # 2 seconds of frames
    min_frames = round(1.0 * fps) #minimum 1 second of frames

    #parse XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()

    #(start_frame, end_frame, label)
    nmm_frame_intervals: list[tuple[int, int, str, str]] = []

    #Find NMMs
    for elem in root.iter("NON_MANUAL"):
        # label = elem.attrib.get("LABEL", "unknown")
        label = "unknown"
        for elem_label in elem.iter("LABEL"):
            if elem_label.text is not None:
                label = elem_label.text
        value  = "unknown"
        for elem_value in elem.iter("VALUE"):
            if elem_value.text is not None:
                value = elem_value.text
        start_frame = int(elem.attrib["START_FRAME"])
        end_frame = int(elem.attrib["END_FRAME"])


        #keep and add valid intervals
        if end_frame > start_frame:
            nmm_frame_intervals.append((start_frame, end_frame, label, value))
    #sort from start to end of video
    nmm_frame_intervals.sort(key = lambda x:x[0])

    #split the nmm's into 2 second intervals, 1 second intervals minimum for leftovers
    nmm_spliced_frame_intervals: list[tuple[str, int, int, str | None, str | None, bool]] = []
    for nmm in nmm_frame_intervals:
        #keep track of frst starting frame
        marker = nmm[0]
        #keep track of first end frame 
        nmm_end = nmm[1]
        #create variable for nmm label
        marker_label = nmm[2]
        #create variable for nmm value 
        marker_value = nmm[3]
        # set current start frame to first starting frame
        cur_start_frame = marker
        # set padding to false
        needs_padding = False
        #while we have more than or 2 seconds left of the nmm:
        while nmm_end - cur_start_frame >= window_frames:
            #end of the 2 second interval is current start frame + 2 seconds
            splice_end = cur_start_frame + window_frames
            #add this 2 second interval to list of tuples with labels and info
            nmm_spliced_frame_intervals.append((video_path, cur_start_frame, splice_end, marker_label, marker_value, needs_padding))
            #set current start frame to +2 seconds
            cur_start_frame = cur_start_frame + window_frames
        # make variable for leftover frames that are less than 2 seconds (cur start frame to end frame of nmm)
        leftover_frames = nmm_end - cur_start_frame
        # if we have no leftover frames:
        if leftover_frames:
            #set padding needed to true
            needs_padding = True
            #add to list 
            nmm_spliced_frame_intervals.append((video_path, cur_start_frame, nmm_end, marker_label, marker_value, needs_padding))
    #starting at zero
    check = 0
    # initialize empty list of tuples of info for gaps
    gap_unlabeled_intervals: list[tuple[str, int, int, str | None, str | None, bool]] = []
    # these gaps have no nmms
    marker_label = None
    #these gaps have no values for the nmms
    marker_value = None
    # for every nmm in our current list of intervals
    for nmm in nmm_frame_intervals:
        #set variables (except label)
        current_start, current_end, _, _ = nmm
        # if the current interval starts later than our check we have a gap
        if current_start > check:
            # keep track of our check
            marker = check
            # the end of the gap is where the current interval starts
            gap_end = current_start
            # set the current start frame to check
            cur_start_frame = marker
            #set padding to false
            needs_padding = False
            #while the gap has 2 or more than 2 seconds of frames
            while gap_end - cur_start_frame >= window_frames:
                    #end of the 2 second splice is the current start frame + 2 seconds
                    splice_end = cur_start_frame + window_frames

                    # Don't add spans of black frames to span list
                    check_frame = splice_end - 20  # Look at frame inside of span
                    if not is_frame_black(cap, check_frame):
                        #add 2 second gap splice to list of gaps with current start frame and splce end
                        gap_unlabeled_intervals.append((video_path, cur_start_frame, splice_end, marker_label, marker_value, needs_padding))
                        # update current start frame + 2 seconds
                        cur_start_frame = cur_start_frame + window_frames
            # calculate leftover gap frames 
            leftover_frames = gap_end - cur_start_frame
            # if there is no leftover gap frames
            if leftover_frames:
                #padding is needed
                needs_padding = True
                #add interval to list of gap intervals with info
                # Don't add spans of black frames to span list
                check_frame = splice_end - 20  # Look at frame inside of span
                if not is_frame_black(cap, check_frame):
                    gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end, marker_label, marker_value, needs_padding))
            #update our checkpoint to be the start frame of this nmm
            check = current_start
        #update check based on whwther the checkpoint or end fram is greater (if next nmm starts before this end frame we have an overlap)
        check = max(check, current_end)
    #deal with leftovers from the last check point to end of video
    if total_frame > check:
        #create variable for current checkpt
        marker = check
        #set end of this gap to end of video
        gap_end = total_frame
        #set current start frame to checkpt
        cur_start_frame = marker
        #set padding needed to false
        needs_padding = False
        #while the last gap is longer than or equal to 2 seconds
        while gap_end - cur_start_frame >= window_frames:
            #set end of this 2 second gap to cur start frame + 2 seconds
            splice_end = cur_start_frame + window_frames
            #add gap interval to list of gaps
            # Don't add spans of black frames to span list
            check_frame = splice_end - 20  # Look at frame inside of span
            if not is_frame_black(cap, check_frame):
                gap_unlabeled_intervals.append((video_path, cur_start_frame, splice_end, marker_label, marker_value, needs_padding))
            # update current start frame to + 2 seconds for next interval calculation
            cur_start_frame = cur_start_frame + window_frames
        #calculate leftover frames
        leftover_frames = gap_end - cur_start_frame
        #if we have no leftovers
        if leftover_frames:
            #we need padding
            needs_padding = True
            #add gap to list of gap intervals
            # Don't add spans of black frames to span list
            check_frame = splice_end - 20  # Look at frame inside of span
            if not is_frame_black(cap, check_frame):
                gap_unlabeled_intervals.append((video_path, cur_start_frame, gap_end, marker_label, marker_value, needs_padding))
    #combine nmm info and gap info
    all_spans: list[tuple[str, int, int, str | None, str | None, bool]] = (
        nmm_spliced_frame_intervals + gap_unlabeled_intervals
    )

    #close video
    cap.release()

    #return all our intervals
    return all_spans

def is_frame_black(cap, check_frame, threshold=10) -> bool:
    '''
    Returns true if the frame is black
    '''
    # TODO: Add gap black screen logic
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, check_frame)
    ret, frame = cap.read()

    # Verify the frame was read successfully
    if not ret or frame is None:
        raise ValueError(f"Could not read frame at index {check_frame}.")

    # Convert to grayscale and check average brightness
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) < threshold  # Low threshold on scale of 0 to 255