import cv2
from face_detection import detect_bounding_box
from deepfake_detection import predict
from eye_blink import get_eye_ear, update_blink_count
from micro_expression import get_micro_expression_score

def main():
    video_capture = cv2.VideoCapture("test.mp4")

    while True:
        result, video_frame = video_capture.read()
        if not result:
            break

        # CNN prediction
        video_frame = predict(video_frame)

        # Eye blink
        ear = get_eye_ear(video_frame)
        blink_count = update_blink_count(ear)

        # Micro-expression motion
        motion_score = get_micro_expression_score(video_frame)

        # Fusion logic
        final_label = "Real"
        if blink_count < 2 and motion_score > 0.02:
            final_label = "Fake"

        # Display blink count
        cv2.putText(
            video_frame,
            f"Blinks: {blink_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display motion score
        cv2.putText(
            video_frame,
            f"Micro-Expression Motion: {motion_score:.4f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        # Display final decision
        color = (0, 255, 0) if final_label == "Real" else (0, 0, 255)
        cv2.putText(
            video_frame,
            f"FINAL RESULT: {final_label}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.imshow("Deepfake Detection", video_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
