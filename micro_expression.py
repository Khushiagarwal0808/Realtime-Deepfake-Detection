import cv2
import numpy as np

# Store previous frame
prev_gray = None
def get_micro_expression_score(frame):
    global prev_gray

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if prev_gray is None:
        prev_gray = gray
        return 0.0

    # Calculate optical flow
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    # Magnitude of motion
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    motion_score = np.mean(magnitude)

    prev_gray = gray
    return motion_score
