# Indian Sign Language (ISL) Recognition & Live Captioning System

Real-time Indian Sign Language (ISL) recognition and live captioning powered by **Google MediaPipe Holistic** skeletal landmarks, **PyTorch** (`ISLSequenceClassifier` — 2-layer Bidirectional LSTM + Temporal Attention), **OpenCV**, and a **Flask** web interface with human-in-the-loop model reinforcement.

Trained on all **262 ISL word classes** from the AI4Bharat **INCLUDE** dataset (`3,387` train / `872` test clips), achieving **82.91% Top-1** and **96.33% Top-5** test accuracy across 262 classes.

---

## Architecture

1. **Keypoint Extraction**: MediaPipe Holistic extracts 33 body pose landmarks `(x, y, z, visibility)` + 21 left-hand `(x, y, z)` + 21 right-hand `(x, y, z)` into a fixed **258-D** vector per frame (face mesh excluded for low latency).
2. **Spatial & Temporal Normalization**: Coordinates are centered on the shoulder midpoint and scaled by shoulder width; sequences are uniformly resampled or zero-padded to `[30, 258]`.
3. **Sequence Model (`models/sequence_model.py`)**: `Linear(258 → 256)` + `LayerNorm` + `ReLU` → 2-layer Bidirectional LSTM (`hidden_size=256`, `dropout=0.3`) → Temporal Attention Pooling → `LayerNorm` + `Dropout(0.4)` → `Linear(512 → num_classes)`.
4. **Live Interfaces**:
   - **Flask Web Studio (`web_app/app.py`)**: Live webcam MJPEG feed, video upload analysis, and **Reinforce / Correct Model** feedback loop (saves corrected `.npy` samples and performs replay-regularized fine-tuning).
   - **OpenCV Desktop Interpreter (`inference/realtime_interpreter.py`)**: Real-time webcam HUD with temporal stability debouncing.

---

## Project Structure

```text
├── .agents/rules/sign-language-rules.md   # Project architecture & engineering rules
├── data/
│   ├── raw/                               # Raw dataset directory (git-ignored)
│   └── processed/
│       └── class_mapping.json             # 262-class index-to-label mapping
├── data_collection/
│   ├── prepare_include50.py               # Parallel MediaPipe landmark extractor & custom recorder
│   └── fix_include50_splits.py            # Deterministic stratified 80/20 split builder
├── models/
│   └── sequence_model.py                  # PyTorch BiLSTM + Temporal Attention classifier
├── training/
│   └── train.py                           # AdamW, CosineAnnealingLR, class-weighted CrossEntropy
├── inference/
│   └── realtime_interpreter.py            # OpenCV real-time webcam captioning HUD
├── web_app/
│   ├── app.py                             # Flask server (live camera, upload, /api/reinforce)
│   └── templates/index.html               # Web UI
├── PROJECT_REPORT.md / PROJECT_REPORT.pdf # Technical report & references
└── requirements.txt
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: Requires `mediapipe<=0.10.14` for `mp.solutions.holistic` support.)*

### 2. Prepare Dataset & Extract Landmarks
Download the [INCLUDE](https://huggingface.co/datasets/ai4bharat/INCLUDE) dataset videos from [Zenodo](https://zenodo.org/records/4010759) into `INCLUDE_50/` (or `data/raw/INCLUDE`), then run:
```bash
python data_collection/fix_include50_splits.py --all_classes
python -m data_collection.prepare_include50 --dataset_dir INCLUDE_50 --workers 6
```

### 3. Train Model
```bash
python training/train.py --data_dir data/processed --epochs 60 --batch_size 32
```

### 4. Run Live Inference
- **Web App** (`http://127.0.0.1:5000`):
  ```bash
  python web_app/app.py
  ```
- **Desktop OpenCV Window** (`c` = clear, `q` = quit):
  ```bash
  python inference/realtime_interpreter.py
  ```
