#!/usr/bin/env python3
"""
Real-time emoji display based on camera pose and facial expression detection.
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configuration
SMILE_THRESHOLD = 0.25  # Lowered for more sensitive smile detection
FINGER_EXTENDED_THRESHOLD = 0.1  # Threshold for finger extension detection
MOUTH_AREA_MARGIN = 0.15  # Margin around mouth area for finger detection
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 450
EMOJI_WINDOW_SIZE = (WINDOW_WIDTH, WINDOW_HEIGHT)  # (width, height) for cv2.resize

# Load emoji images
import os
try:
    print("Loading emoji images...")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Files in directory: {os.listdir('.')}")
    
    # Try different possible paths
    emoji_files = {
        'finger_in_mouth': ['finger_in_mouth.jpeg', './finger_in_mouth.jpeg'],
        'idea': ['idea.jpeg', './idea.jpeg'],
        'straight_face': ['straight_face.jpeg', './straight_face.jpeg'],
        'tongue': ['tongue.jpeg', './tongue.jpeg']
    }
    
    finger_in_mouth_emoji = None
    idea_emoji = None
    straight_face_emoji = None
    tongue_emoji = None
    
    # Try to load each emoji
    for name, paths in emoji_files.items():
        loaded = False
        for path in paths:
            if os.path.exists(path):
                print(f"Found {name} at: {path}")
                if name == 'finger_in_mouth':
                    finger_in_mouth_emoji = cv2.imread(path)
                elif name == 'idea':
                    idea_emoji = cv2.imread(path)
                elif name == 'straight_face':
                    straight_face_emoji = cv2.imread(path)
                elif name == 'tongue':
                    tongue_emoji = cv2.imread(path)
                loaded = True
                break
        
        if not loaded:
            print(f"Warning: Could not find {name} emoji file")

    print(f"finger_in_mouth.jpeg loaded: {finger_in_mouth_emoji is not None}")
    print(f"idea.jpeg loaded: {idea_emoji is not None}")
    print(f"straight_face.jpeg loaded: {straight_face_emoji is not None}")
    print(f"tongue.jpeg loaded: {tongue_emoji is not None}")

    if finger_in_mouth_emoji is None:
        raise FileNotFoundError("finger_in_mouth.jpeg not found")
    if idea_emoji is None:
        raise FileNotFoundError("idea.jpeg not found")
    if straight_face_emoji is None:
        raise FileNotFoundError("straight_face.jpeg not found")
    if tongue_emoji is None:
        raise FileNotFoundError("tongue.jpeg not found")

    # Check image dimensions before resizing
    print(f"Original finger_in_mouth size: {finger_in_mouth_emoji.shape}")
    print(f"Original idea size: {idea_emoji.shape}")
    print(f"Original straight_face size: {straight_face_emoji.shape}")
    print(f"Original tongue size: {tongue_emoji.shape}")

    # Resize emojis
    finger_in_mouth_emoji = cv2.resize(finger_in_mouth_emoji, EMOJI_WINDOW_SIZE)
    idea_emoji = cv2.resize(idea_emoji, EMOJI_WINDOW_SIZE)
    straight_face_emoji = cv2.resize(straight_face_emoji, EMOJI_WINDOW_SIZE)
    tongue_emoji = cv2.resize(tongue_emoji, EMOJI_WINDOW_SIZE)
    
    print(f"Resized emoji size: {EMOJI_WINDOW_SIZE}")
    print("All emoji images loaded successfully!")
    
except Exception as e:
    print("Error loading emoji images!")
    print(f"Details: {e}")
    print("\nExpected files:")
    print("- finger_in_mouth.jpeg (finger in mouth)")
    print("- idea.jpeg (finger and smile)")
    print("- straight_face.jpeg (straight face)")
    print("- tongue.jpeg (tongue out)")
    exit()

# Create a fallback blank emoji
blank_emoji = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
# Fill with a light gray color instead of black
blank_emoji.fill(128)
print(f"Blank emoji created with size: {blank_emoji.shape}")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cv2.namedWindow('Emoji Output', cv2.WINDOW_NORMAL)
cv2.namedWindow('Camera Feed', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Camera Feed', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.resizeWindow('Emoji Output', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.moveWindow('Camera Feed', 100, 100)
cv2.moveWindow('Emoji Output', WINDOW_WIDTH + 150, 100)

print("Controls:")
print("  Press 'q' to quit")
print("  Put finger in mouth for finger-in-mouth emoji")
print("  Show finger and smile for idea emoji")
print("  Stick out tongue for tongue emoji")
print("  Straight face for neutral emoji")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
     mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5) as face_mesh, \
     mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        current_state = "STRAIGHT_FACE"
        is_smiling = False
        finger_near_mouth = False
        finger_extended = False
        tongue_out = False

        # Check for hands and finger positions
        results_hands = hands.process(image_rgb)
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                # Get finger tip positions
                thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
                pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
                
                # Get finger joint positions for better detection
                index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
                index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
                index_dip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_DIP]
                
                # Improved finger extension detection
                # Check if index finger is extended by comparing tip to joints
                index_extended = (index_tip.y < index_pip.y and 
                                index_pip.y < index_mcp.y and
                                abs(index_tip.x - index_mcp.x) < 0.1)
                
                if index_extended:
                    finger_extended = True
                
                # Check if any finger tip is near mouth area
                finger_tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
                for tip in finger_tips:
                    # Dynamic mouth area detection based on face landmarks
                    if results_face.multi_face_landmarks:
                        for face_landmarks in results_face.multi_face_landmarks:
                            # Get mouth corners for dynamic mouth area
                            left_corner = face_landmarks.landmark[291]
                            right_corner = face_landmarks.landmark[61]
                            upper_lip = face_landmarks.landmark[13]
                            lower_lip = face_landmarks.landmark[14]
                            
                            # Calculate mouth bounding box with margin
                            mouth_left = min(left_corner.x, right_corner.x) - MOUTH_AREA_MARGIN
                            mouth_right = max(left_corner.x, right_corner.x) + MOUTH_AREA_MARGIN
                            mouth_top = min(upper_lip.y, lower_lip.y) - MOUTH_AREA_MARGIN
                            mouth_bottom = max(upper_lip.y, lower_lip.y) + MOUTH_AREA_MARGIN
                            
                            # Check if finger tip is in mouth area
                            if (mouth_left <= tip.x <= mouth_right and 
                                mouth_top <= tip.y <= mouth_bottom):
                                finger_near_mouth = True
                                break
                    else:
                        # Fallback to static mouth area if no face detected
                        if 0.25 <= tip.x <= 0.75 and 0.35 <= tip.y <= 0.65:
                            finger_near_mouth = True
                            break

        # Check facial expression
        results_face = face_mesh.process(image_rgb)
        if results_face.multi_face_landmarks:
            for face_landmarks in results_face.multi_face_landmarks:
                # Get multiple mouth landmarks for better smile detection
                left_corner = face_landmarks.landmark[291]
                right_corner = face_landmarks.landmark[61]
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]
                
                # Additional landmarks for more accurate smile detection
                upper_lip_center = face_landmarks.landmark[12]
                lower_lip_center = face_landmarks.landmark[15]

                # Calculate mouth width and height
                mouth_width = ((right_corner.x - left_corner.x)**2 + (right_corner.y - left_corner.y)**2)**0.5
                mouth_height = ((lower_lip_center.x - upper_lip_center.x)**2 + (lower_lip_center.y - upper_lip_center.y)**2)**0.5
                
                # Also check if mouth corners are raised (smile indicator)
                mouth_corner_height = (left_corner.y + right_corner.y) / 2
                mouth_center_height = (upper_lip_center.y + lower_lip_center.y) / 2
                corner_raise = mouth_center_height - mouth_corner_height
                
                if mouth_width > 0:
                    mouth_aspect_ratio = mouth_height / mouth_width
                    # Smile if mouth is wide relative to height OR corners are raised
                    if mouth_aspect_ratio > SMILE_THRESHOLD or corner_raise > 0.02:
                        is_smiling = True
                    
                    # Tongue detection - check for tongue sticking out
                    # When tongue is out, mouth height increases significantly
                    # and the mouth opening is more vertical
                    if mouth_aspect_ratio > 0.4 and mouth_height > 0.03:
                        tongue_out = True

        # Determine state based on immediate detections (no smoothing)
        if finger_near_mouth:
            current_state = "FINGER_IN_MOUTH"
        elif finger_extended and is_smiling:
            current_state = "IDEA"
        elif tongue_out:
            current_state = "TONGUE_OUT"
        elif is_smiling:
            current_state = "SMILING"
        else:
            current_state = "STRAIGHT_FACE"
        
        # Select emoji based on state with error handling
        try:
            if current_state == "FINGER_IN_MOUTH":
                emoji_to_display = finger_in_mouth_emoji
                emoji_name = "🤔"
            elif current_state == "IDEA":
                emoji_to_display = idea_emoji
                emoji_name = "💡"
            elif current_state == "TONGUE_OUT":
                emoji_to_display = tongue_emoji
                emoji_name = "😛"
            elif current_state == "STRAIGHT_FACE":
                emoji_to_display = straight_face_emoji
                emoji_name = "😐"
            else:
                emoji_to_display = blank_emoji
                emoji_name = "❓"
                
            # Verify emoji is valid before displaying
            if emoji_to_display is None or emoji_to_display.size == 0:
                print(f"Warning: Invalid emoji for state {current_state}, using blank")
                emoji_to_display = blank_emoji
                
        except Exception as e:
            print(f"Error selecting emoji for state {current_state}: {e}")
            emoji_to_display = blank_emoji
            emoji_name = "❓"

        camera_frame_resized = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
        
        # Debug information
        debug_text = f'STATE: {current_state} {emoji_name}'
        cv2.putText(camera_frame_resized, debug_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Debug info
        debug_info = f'Smile: {is_smiling} | Finger Extended: {finger_extended} | Near Mouth: {finger_near_mouth} | Tongue: {tongue_out}'
        cv2.putText(camera_frame_resized, debug_info, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        
        cv2.putText(camera_frame_resized, 'Press "q" to quit', (10, WINDOW_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Camera Feed', camera_frame_resized)
        cv2.imshow('Emoji Output', emoji_to_display)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
