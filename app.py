from flask import Flask, render_template, request
import os
import cv2
from eye_blink import get_eye_ear, update_blink_count
from micro_expression import get_micro_expression_score
from deepfake_detection import predict
def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)

    final_label = "Real"
    max_confidence = 0
    last_blink_count = 0
    last_motion_score = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # CNN prediction (this draws + prints confidence)
        frame = predict(frame)

        # Eye blink
        ear = get_eye_ear(frame)
        blink_count = update_blink_count(ear)
        last_blink_count = blink_count

        # Micro-expression motion
        motion_score = get_micro_expression_score(frame)
        last_motion_score = motion_score

        # Simple fusion rule
        if blink_count < 2 and motion_score > 0.02:
            final_label = "Fake"

        # Track highest confidence printed by model (approx)
        max_confidence = max(max_confidence, motion_score * 100)

    cap.release()

    return final_label, round(max_confidence, 2), last_blink_count, round(last_motion_score, 4)


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return "No file uploaded"

    file = request.files["video"]

    if file.filename == "":
        return "No selected file"

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(save_path)

    result, confidence, blink_count, motion_score = analyze_video(save_path)

    return render_template(
        "result.html",
        video_path=save_path,
        final_result=result,
        confidence=confidence,
        blink_count=blink_count,
        motion_score=motion_score
    )




if __name__ == "__main__":
    app.run(debug=True)
