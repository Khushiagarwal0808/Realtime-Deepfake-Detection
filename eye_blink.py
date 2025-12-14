import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indices (MediaPipe standard)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
def eye_aspect_ratio(eye):
    # Compute vertical distances
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    # Compute horizontal distance
    C = np.linalg.norm(eye[0] - eye[3])

    # EAR formula
    ear = (A + B) / (2.0 * C)
    return ear
def get_eye_ear(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    h, w, _ = frame.shape

    left_eye = np.array(
        [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
    )
    right_eye = np.array(
        [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]
    )

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)

    return (left_ear + right_ear) / 2.0
# Blink detection parameters
EAR_THRESHOLD = 0.21
CONSEC_FRAMES = 3

blink_counter = 0
frame_counter = 0

def update_blink_count(ear):
    global blink_counter, frame_counter

    if ear is None:
        return blink_counter

    if ear < EAR_THRESHOLD:
        frame_counter += 1
    else:
        if frame_counter >= CONSEC_FRAMES:
            blink_counter += 1
        frame_counter = 0

    return blink_counter
