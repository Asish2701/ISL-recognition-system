# ISL Sign Language Captioning — Workspace Rules

> These rules are **mandatory constraints** for every module in this project.
> Agents and contributors must follow them in all code they write or review.

---

## 1. Keypoint Dimension Contract

| Body Part | Landmarks | Components | Features |
|-----------|-----------|------------|----------|
| Pose (body) | 33 | x, y, z, visibility | 33 × 4 = **132** |
| Left Hand | 21 | x, y, z | 21 × 3 = 63 |
| Right Hand | 21 | x, y, z | 21 × 3 = 63 |
| **Total** | | | **258 features / frame** |

- Use **MediaPipe Holistic** for extraction. **No face mesh** — ignore all face landmarks entirely.
- Flatten each frame into a **1-D vector of exactly 258 floats** in the order: `[pose_132, left_hand_63, right_hand_63]`.
- **Normalization** (applied per-frame before flattening):
  1. Compute the **shoulder midpoint** = mean of pose landmarks 11 (left shoulder) and 12 (right shoulder).
  2. Translate all landmarks so the shoulder midpoint is the origin.
  3. Compute **shoulder width** = Euclidean distance between landmarks 11 and 12.
  4. Divide all (x, y, z) coordinates by shoulder width (guard against zero division).
- If a hand is not detected in a frame, fill its 63 values with **zeros**.

## 2. Sequence Shape Contract

- Every input sequence must be **exactly 30 frames** (`shape = (30, 258)`).
- **Longer sequences**: temporally resample to 30 frames using uniform index selection (`np.linspace` or equivalent).
- **Shorter sequences**: right-pad with **zero vectors** (`np.zeros(258)`) until 30 frames.
- **No variable-length batching** — all tensors entering the model are `(B, 30, 258)`.

## 3. Non-Blocking Video Loop

- The webcam capture loop must sustain **> 30 FPS**; never block on model inference.
- Use a **rolling buffer**: `collections.deque(maxlen=30)` to store the most recent 30 extracted keypoint vectors.
- **Decouple inference from capture**: run model prediction in a separate thread or use a producer/consumer pattern so frame extraction never stalls waiting for the model.

## 4. Debouncing & Caption Output

- A word is **appended to the caption** only when:
  1. The top-class prediction confidence is **> 0.80**, AND
  2. The same top prediction has been stable for **≥ 5 consecutive inference cycles**.
- On detecting a **neutral / rest pose** (all-zero or below-threshold keypoints), reset the consecutive-frame counter and do **not** emit any word.
- This prevents flickering output and duplicate word insertion.

## 5. Environment & Safety

| Rule | Detail |
|------|--------|
| **Deep-learning framework** | PyTorch (`torch`) only — no TensorFlow / Keras / ONNX unless explicitly approved. |
| **Path handling** | `pathlib.Path` for every file path. No string concatenation, no hardcoded absolute paths. |
| **Git hygiene** | `.gitignore` must exclude: `data/raw/`, `data/processed/**/*.npy`, `models/*.pt`, and other large binary artifacts. |
| **Device selection** | Always use `torch.cuda.is_available()` at runtime to pick `"cuda"` or `"cpu"`. Never hardcode a device string. |
| **Virtual environment** | All dependencies listed in `requirements.txt`. Use `venv` or `conda`; never install globally. |
| **Secrets** | Store API keys / credentials in `.env` (git-ignored). Never commit secrets. |
