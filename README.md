# Facial Color Correction (CPU-Only)

Lightweight, CPU-only Python tool that takes an input face photo (or folder of photos) and outputs a color- and lighting-corrected version using **OpenCV**, **NumPy**, and **MediaPipe Face Landmarker**.

Works offline out of the box (`models/face_landmarker.task` is included, ~3.6 MB) and runs on Windows, macOS, and Linux with no GPU required.

---

## What It Does

1. **Dampened Shades of Gray White Balance** (`p=6`, clamped to `[0.65, 1.5]`, blended at `60%` strength): removes warm/cool ambient lighting casts without stripping away natural skin warmth or turning faces greenish.
2. **Facial ROI Detection** (MediaPipe Face Mesh / FaceLandmarker): locates the forehead and both cheeks (compatible with both legacy `mp.solutions` and MediaPipe `1.x` `mp.tasks`).
3. **Dead-Zone Lightness Normalization** (CIELAB → linear CIE `Y`): gently scales exposure *only* when the face's median `L*` falls outside `[135, 195]` (OpenCV `0–255` scale), with smooth highlight roll-off above `Y = 0.88`. Well-exposed faces pass through without unnecessary brightness shifts.
4. **Uneven Lighting Check**: flags `uneven_lighting=True` when `|mean_L_left_cheek - mean_L_right_cheek| > 15`.

If no face is detected in an image, white balance is still applied and the output reports `no_face(wb_only)`.

---

## Project Structure

```text
color-correction-final/
├── color_corrector.py          # Core ColorCorrector class & helper function
├── correct.py                  # Simple CLI for single image or batch folder
├── models/
│   └── face_landmarker.task    # Bundled MediaPipe CPU model (~3.6 MB)
├── requirements.txt            # Minimal CPU dependencies
├── .gitignore
└── README.md
```

---

## Setup

```bash
git clone <your-repo-url>
cd color-correction-final
pip install -r requirements.txt
```

*(Recommended: Python 3.10–3.14 inside a virtual environment.)*

---

## Usage

### 1. Command Line (`correct.py`)

**Single image:**
```bash
python correct.py --input path/to/photo.jpg --output path/to/corrected.jpg
```

**Entire folder of images:**
```bash
python correct.py --input ./photos --output ./outputs
```

**Include side-by-side `[Original | Color-Corrected]` comparisons:**
```bash
python correct.py --input ./photos --output ./outputs --compare
```

**Optional tuning flags:**
| Flag | Default | Description |
|---|---:|---|
| `--wb_strength` | `0.6` | White-balance strength in `[0, 1]` (`0` = none, `1` = full) |
| `--min_L` | `135.0` | Lower bound of median facial `L*` dead-zone (`0–255`) |
| `--max_L` | `195.0` | Upper bound of median facial `L*` dead-zone (`0–255`) |
| `--uneven_threshold` | `15.0` | Left/right cheek `L*` difference threshold for `uneven_lighting` |
| `--model_path` | bundled | Custom path to `face_landmarker.task` |

---

### 2. Python API (`color_corrector.py`)

**One-liner (RGB `uint8` NumPy array in → RGB `uint8` out):**
```python
import cv2
from color_corrector import correct_image

bgr = cv2.imread("photo.jpg")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

corrected_rgb = correct_image(rgb)
cv2.imwrite("corrected.jpg", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2BGR))
```

**Reusable instance (recommended for batches / APIs):**
```python
from color_corrector import ColorCorrector

with ColorCorrector() as corrector:
    result = corrector.correct_file("photo.jpg", "corrected.jpg", save_comparison=True)
    print("WB gains:", result.wb_gains)
    print("Median L*:", result.median_L_before, "->", result.median_L_after)
    print("Uneven lighting:", result.uneven_lighting, f"(dL={result.cheek_L_diff:.1f})")
```

---

## Notes for Medical / Symptom-Screening Workflows

- **Localized features** (under-eye dark circles, localized eye redness, lip paleness) are well preserved because illumination scaling is uniform and white balance uses the whole frame.
- **Global color features** (e.g., jaundice yellowing the entire face + eyes, or strong full-face pallor/flush) can be partially muted by blind white balance if no neutral white reference is present in the frame. For clinical jaundice screening, include a neutral white/gray card near the face and inspect `result.wb_gains` as a confidence check.
