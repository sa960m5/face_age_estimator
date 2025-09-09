# Face & Age Estimation (OpenCV DNN, Caffe models)

This is a minimal, production-ready Python project that:
- Detects faces in images/videos/webcam using OpenCV's DNN face detector.
- Estimates age bucket for each detected face using a pretrained Caffe model.

## 1) Create & activate a virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

## 2) Install dependencies
```bash
pip install -r requirements.txt
```

## 3) Download pretrained models (one-time)
This will fetch the face detector and age estimation Caffe models.
```bash
python download_models.py
```

## 4) Run on a webcam
```bash
python main.py --source webcam
```

## 5) Run on an image
```bash
python main.py --source path/to/image.jpg
```

## 6) Run on a video file
```bash
python main.py --source path/to/video.mp4
```

## Notes
- Age buckets predicted by the model: (0-2), (4-6), (8-12), (15-20), (25-32), (38-43), (48-53), (60-100)
- This is an **estimate**; the model is trained on limited data and can be off by a wide margin.
- Press **Q** to quit the video/webcam window.
- If you see any model-load errors, make sure `models/` contains the downloaded files (or re-run `download_models.py`).

## Folder structure
```text
face_age_estimator/
├── README.md
├── requirements.txt
├── download_models.py
├── main.py
└── models/
    ├── age_deploy.prototxt
    ├── age_net.caffemodel
    ├── deploy.prototxt
    └── res10_300x300_ssd_iter_140000.caffemodel
```