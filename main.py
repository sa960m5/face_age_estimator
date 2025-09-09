import os
import cv2
import numpy as np
import argparse
from pathlib import Path

# ==============================
# Model paths
# ==============================
FACE_PROTO = "models/deploy.prototxt"
FACE_MODEL = "models/res10_300x300_ssd_iter_140000.caffemodel"

AGE_PROTO = "models/age_deploy.prototxt"
AGE_MODEL = "models/age_net.caffemodel"

GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

# ==============================
# Labels and constants
# ==============================
AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)",
               "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDER_LIST = ["Male", "Female"]

# Mean values for model training (BGR)
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)


# ==============================
# Load models
# ==============================
def load_nets():
    if not (os.path.exists(FACE_PROTO) and os.path.exists(FACE_MODEL)):
        raise FileNotFoundError("Face detector model files not found.")
    if not (os.path.exists(AGE_PROTO) and os.path.exists(AGE_MODEL)):
        raise FileNotFoundError("Age model files not found.")
    if not (os.path.exists(GENDER_PROTO) and os.path.exists(GENDER_MODEL)):
        raise FileNotFoundError("Gender model files not found.")

    face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)
    age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
    gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
    return face_net, age_net, gender_net


# ==============================
# Detection & Estimation
# ==============================
def detect_faces(face_net, frame, conf_threshold=0.5):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()
    boxes = []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)
            boxes.append((startX, startY, endX, endY, float(confidence)))
    return boxes


def estimate_age(age_net, face_img_bgr):
    blob = cv2.dnn.blobFromImage(face_img_bgr, 1.0, (227, 227),
                                 MODEL_MEAN_VALUES, swapRB=False)
    age_net.setInput(blob)
    preds = age_net.forward()
    i = preds[0].argmax()
    age_bucket = AGE_BUCKETS[i]
    confidence = float(preds[0, i])
    return age_bucket, confidence


def estimate_gender(gender_net, face_img_bgr):
    blob = cv2.dnn.blobFromImage(face_img_bgr, 1.0, (227, 227),
                                 MODEL_MEAN_VALUES, swapRB=False)
    gender_net.setInput(blob)
    preds = gender_net.forward()
    i = preds[0].argmax()
    gender = GENDER_LIST[i]
    confidence = float(preds[0, i])
    return gender, confidence


# ==============================
# Drawing utility
# ==============================
def draw_label(img, text, x, y):
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    margin = 4
    (text_w, text_h), baseline = cv2.getTextSize(text, font_face, scale, thickness)
    cv2.rectangle(img, (x, y - text_h - baseline - 2 * margin),
                  (x + text_w + 2 * margin, y), (0, 0, 0), -1)
    cv2.putText(img, text, (x + margin, y - margin), font_face, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)


# ==============================
# Frame processor
# ==============================
def process_frame(frame, face_net, age_net, gender_net,
                  conf_threshold=0.5, pad=0.1):
    orig = frame.copy()
    boxes = detect_faces(face_net, frame, conf_threshold=conf_threshold)

    for (startX, startY, endX, endY, conf) in boxes:
        w = endX - startX
        h = endY - startY
        x1 = max(0, int(startX - pad * w))
        y1 = max(0, int(startY - pad * h))
        x2 = min(frame.shape[1] - 1, int(endX + pad * w))
        y2 = min(frame.shape[0] - 1, int(endY + pad * h))

        face_roi = frame[y1:y2, x1:x2]
        if face_roi.size == 0:
            continue

        age_bucket, age_conf = estimate_age(age_net, face_roi)
        gender, gender_conf = estimate_gender(gender_net, face_roi)

        label = f"{gender} ({gender_conf*100:.1f}%), {age_bucket} ({age_conf*100:.1f}%)"
        cv2.rectangle(orig, (startX, startY), (endX, endY), (0, 255, 0), 2)
        draw_label(orig, label, startX, startY)

    return orig, boxes


# ==============================
# Runners
# ==============================
def run_on_image(path, face_net, age_net, gender_net, conf_threshold):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    out, boxes = process_frame(img, face_net, age_net, gender_net,
                               conf_threshold=conf_threshold)
    win = "Age & Gender Estimation - Image"
    cv2.imshow(win, out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_video(source, face_net, age_net, gender_net, conf_threshold):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out, boxes = process_frame(frame, face_net, age_net, gender_net,
                                   conf_threshold=conf_threshold)
        cv2.imshow("Age & Gender Estimation", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q") or key == 27:  # ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()


# ==============================
# CLI
# ==============================
def parse_args():
    p = argparse.ArgumentParser(description="Face Detection + Age & Gender Estimation (OpenCV DNN)")
    p.add_argument("--source", type=str, required=True,
                   help="Path to image/video, or 'webcam' for the default camera, or camera index (e.g., 0)")
    p.add_argument("--conf", type=float, default=0.5,
                   help="Face detection confidence threshold (default: 0.5)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    face_net, age_net, gender_net = load_nets()

    src = args.source
    conf = float(args.conf)

    if src.lower() == "webcam" or (src.isdigit() and len(src) < 4):
        cam_index = 0 if src.lower() == "webcam" else int(src)
        run_on_video(cam_index, face_net, age_net, gender_net, conf_threshold=conf)
    else:
        ext = Path(src).suffix.lower()
        if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}:
            run_on_image(src, face_net, age_net, gender_net, conf_threshold=conf)
        else:
            run_on_video(src, face_net, age_net, gender_net, conf_threshold=conf)
