import os
import requests

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Publicly hosted, widely used reference models.
FILES = {
    # Face detector (OpenCV DNN / SSD)
    "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    # Age estimation (Caffe) from LearnOpenCV
    "age_deploy.prototxt": "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
    "age_net.caffemodel": "https://github.com/spmallick/learnopencv/raw/master/AgeGender/age_net.caffemodel",
    "gender_deploy.prototxt": "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt?utm_source=chatgpt.com",
}

def download(url, dest_path, min_bytes=1024):
    print(f"Downloading: {url}")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    size = os.path.getsize(dest_path)
    if size < min_bytes:
        raise RuntimeError(f"Downloaded file is too small: {dest_path} ({size} bytes)")
    print(f"Saved to: {dest_path} ({size/1024:.1f} KB)")

if __name__ == "__main__":
    for fname, url in FILES.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[OK] Already exists: {path}")
            continue
        try:
            download(url, path)
        except Exception as e:
            print(f"[ERROR] Failed to download {fname}: {e}")
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
    print("Done.")