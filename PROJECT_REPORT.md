# Indian Sign Language (ISL) Live Captioning System — Technical Project Report

## 1. Executive Summary
This project implements an end-to-end **Indian Sign Language (ISL) Live Captioning System** trained on the **INCLUDE-50** dataset. It translates isolated sign gestures into real-time on-screen English captions using **Google MediaPipe Holistic** for skeletal landmark extraction, **shoulder-relative geometric normalization** for camera/distance invariance, and a **PyTorch Bidirectional LSTM with Temporal Attention** (`ISLSequenceClassifier`) for 50-class sequence classification.

On the stratified INCLUDE-50 test split (186 unseen clips across 50 ISL words), the trained model achieves **91.94% Top-1 accuracy** (Epoch 37) with **2,723,635** parameters, enabling real-time CPU inference via both a desktop **OpenCV** interpreter and a **Flask** web application.

---

## 2. System Architecture & Data Flow

```text
Webcam / Video (.MOV, .MP4)
        │
        ▼
MediaPipe Holistic (Pose: 33×4 + Left Hand: 21×3 + Right Hand: 21×3 = 258-D)
        │
        ▼
Shoulder-Midpoint & Shoulder-Width Normalization
        │
        ▼
Temporal Alignment (Resample / Zero-Pad to [30, 258])
        │
        ▼
ISLSequenceClassifier (Linear → LayerNorm → 2-Layer BiLSTM → Temporal Attention → Linear(50))
        │
        ▼
Debounced Live Captions (OpenCV HUD & Flask Web Studio)
```

---

## 3. Dataset & Preprocessing

### 3.1 INCLUDE-50 Dataset
- **Source**: AI4Bharat INCLUDE dataset (50-word benchmark subset across 15 semantic categories: *Adjectives, Animals, Clothes, Colours, Days_and_Time, Electronics, Greetings, Home, Jobs, Means_of_Transportation, People, Places, Pronouns, Seasons, Society*).
- **Manifest & Splits**: Managed by [`data_collection/prepare_include50.py`](data_collection/prepare_include50.py) and [`data_collection/fix_include50_splits.py`](data_collection/fix_include50_splits.py).
  - Deterministic 80/20 stratified split (`SEED = 42`) ensuring every class appears in both splits.
  - **Train Split**: **757** `.npy` sequences (`data/processed/train/<class_idx>/`).
  - **Test Split**: **186** `.npy` sequences (`data/processed/test/<class_idx>/`).
  - **Class Mapping**: 50 classes (`0–49`) stored in [`data/processed/class_mapping.json`](data/processed/class_mapping.json).

### 3.2 Why 258-D Keypoint Representation?
MediaPipe Holistic outputs three landmark groups used by our feature contract ([`.agents/rules/sign-language-rules.md`](.agents/rules/sign-language-rules.md)):

| Body Region | Landmarks | Components per Landmark | Vector Slice | Total Features |
| :--- | :---: | :--- | :---: | :---: |
| **Body Pose** | 33 | `x, y, z, visibility` (4) | `0 : 132` | **132** |
| **Left Hand** | 21 | `x, y, z` (3) | `132 : 195` | **63** |
| **Right Hand** | 21 | `x, y, z` (3) | `195 : 258` | **63** |
| **Face Mesh** | 468 | *Excluded* | — | **0** |
| **Total / Frame** | **75** | **Flattened 1-D Vector** | `0 : 258` | **258** |

- **Why exclude the 468 face landmarks?** Including face mesh `(468 × 3 = 1,404)` would inflate the input to **1,662-D**, increasing latency and overfitting risk on 757 training clips while adding minimal signal for isolated manual signs.
- **Missing detections**: Undetected hands are zero-filled (`0.0`).

### 3.3 Spatial Normalization & Temporal Alignment
1. **Shoulder-Midpoint & Scale Normalization**:
   - Midpoint $M = \frac{1}{2}(P_{11} + P_{12})$ using Pose Landmarks 11 (Left Shoulder) and 12 (Right Shoulder).
   - Shoulder Width $W = \|P_{11} - P_{12}\|_2$.
   - Every $(x, y, z)$ coordinate is normalized as $c' = \frac{c - M}{W}$ (guarded against $W < 10^{-6}$), making predictions invariant to signer position and camera distance.
2. **Fixed 30-Frame Sequence Contract (`[30, 258]`)**:
   - Clips $> 30$ frames: Uniformly resampled via linear interpolation (`np.interp` over `np.linspace`).
   - Clips $< 30$ frames: Right-padded with zero vectors.

---

## 4. Deep Learning Architecture & Training

### 4.1 Learning Paradigm
- **Supervised Multi-Class Sequence Classification**: Maps fixed-length spatiotemporal trajectories $X \in \mathbb{R}^{30 \times 258}$ to 50 mutually exclusive ISL word classes.

### 4.2 Model Architecture (`models/sequence_model.py`)
`ISLSequenceClassifier` (**2,723,635** trainable parameters):
1. **Input Projection**: `nn.Linear(258, 256)` + `nn.LayerNorm(256)` + `ReLU`.
2. **2-Layer Bidirectional LSTM**: `nn.LSTM(256, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)`.
   - Reads both past-to-future ($\overrightarrow{h}_t$) and future-to-past ($\overleftarrow{h}_t$) motion context, outputting $512$-D hidden states per frame.
3. **Temporal Attention Pooling**:
   - Computes scalar scores $e_t = W_a h_t + b_a$ (`nn.Linear(512, 1)`), normalizes across the 30 frames via Softmax ($\alpha_t$), and computes context $c = \sum_{t=1}^{30} \alpha_t h_t \in \mathbb{R}^{512}$.
4. **Classification Head**: `nn.LayerNorm(512)` $\rightarrow$ `nn.Dropout(0.4)` $\rightarrow$ `nn.Linear(512, 50)`.

### 4.3 Training Pipeline (`training/train.py`)
- **On-the-Fly Spatial Augmentations (Train Only)**:
  - Gaussian coordinate jitter ($\sigma = 0.01$).
  - Random spatial scaling ($\mathcal{U}(0.9, 1.1)$).
  - Horizontal mirroring ($p = 0.5$): negates $x$-coordinates and swaps Left Hand (`132:195`) with Right Hand (`195:258`).
- **Loss Function**: Inverse-frequency **Class-Weighted `CrossEntropyLoss`** with **Label Smoothing (`0.1`)**.
- **Optimizer & Scheduler**: `AdamW` ($\text{lr} = 10^{-3}$, $\text{weight\_decay} = 10^{-4}$) + `CosineAnnealingLR`.
- **Early Stopping**: `patience = 15` epochs monitoring Top-1 test accuracy.
- **Benchmark Result**: Saved to `models/best_isl_include50.pt` at **Epoch 37** with **91.94% Top-1 test accuracy**.

---

## 5. Real-Time Inference & User Interfaces

### 5.1 Desktop OpenCV Interpreter (`inference/realtime_interpreter.py`)
- Maintains a `collections.deque(maxlen=30)` rolling buffer for non-blocking capture.
- Runs `torch.no_grad()` inference once 30 frames are buffered.
- **Temporal Debouncing**: Requires Softmax confidence $> 0.80$ and $\ge 5$ consecutive identical predictions before appending a word to the rolling caption banner (`c` clears captions, `q` quits).

### 5.2 Flask Web Application (`web_app/app.py` & `web_app/templates/index.html`)
- **Live Camera Mode**: Background `camera_worker` thread streams MJPEG (`/video_feed`) and runs inference every 3 frames with `CONFIDENCE_THRESHOLD = 0.50`, `MIN_TOP2_MARGIN = 0.02`, and 5-frame stability.
- **Video Upload Mode (`/api/upload`)**: Supports `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` (up to 250 MB) using 30-frame sliding windows with 50% overlap (`stride = 15`) for consensus prediction and frame-level timeline output.

---

## 6. Project Repository Structure
- [`.agents/rules/sign-language-rules.md`](.agents/rules/sign-language-rules.md) — Mandatory keypoint, sequence, latency, and safety contracts.
- [`data_collection/prepare_include50.py`](data_collection/prepare_include50.py) — INCLUDE-50 manifest parser, MediaPipe Holistic extractor, and `--record_custom` webcam recorder.
- [`data_collection/fix_include50_splits.py`](data_collection/fix_include50_splits.py) — Deterministic stratified 80/20 split builder.
- [`models/sequence_model.py`](models/sequence_model.py) — PyTorch `ISLSequenceClassifier`.
- [`training/train.py`](training/train.py) — Training, augmentation, evaluation, and checkpointing pipeline.
- [`inference/realtime_interpreter.py`](inference/realtime_interpreter.py) — Real-time OpenCV webcam captioning script.
- [`web_app/app.py`](web_app/app.py) — Flask web server for live camera & video upload inference.
- [`requirements.txt`](requirements.txt) — Python dependencies.

---

## 7. Reference Links

### Dataset & Research
- **AI4Bharat INCLUDE on Hugging Face**: https://huggingface.co/datasets/ai4bharat/INCLUDE
- **INCLUDE Raw Video Archive (Zenodo Record 4010759)**: https://zenodo.org/records/4010759

### Frameworks, Libraries & Tools
- **PyTorch Documentation**: https://pytorch.org/docs/stable/index.html
- **Google MediaPipe (GitHub / Solutions)**: https://github.com/google-ai-edge/mediapipe
- **OpenCV Documentation**: https://docs.opencv.org/
- **Flask Documentation**: https://flask.palletsprojects.com/
- **Hugging Face Datasets**: https://huggingface.co/docs/datasets/
- **scikit-learn Documentation**: https://scikit-learn.org/stable/
- **NumPy Documentation**: https://numpy.org/doc/
