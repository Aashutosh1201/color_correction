"""CPU-only facial lighting and color correction model.

Takes an input RGB image and outputs a color-corrected RGB image using a
lightweight, deterministic 3-step pipeline:

    1. Dampened Shades of Gray white balance (Minkowski norm p=6, gains clamped
       to [0.65, 1.5], then blended at 60% strength to preserve natural warmth).
    2. MediaPipe Face Mesh / FaceLandmarker ROI extraction (forehead & cheeks).
    3. Dead-zone CIELAB lightness normalization (linear CIE Y exposure scaling
       with soft-knee highlight roll-off, applied only when median facial L*
       falls outside [135, 195] on OpenCV's 0-255 scale) + left/right symmetry
       lighting check (|mean_L_left_cheek - mean_L_right_cheek| > 15).

Compatible with both legacy ``mediapipe.solutions.face_mesh`` (< 0.10.x) and
the modern ``mediapipe.tasks.vision.FaceLandmarker`` API (0.10.14+ / 1.x).
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Official MediaPipe Face Landmarker float16 model (fallback auto-download URL).
_FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_DEFAULT_MODEL_FILENAME = "face_landmarker.task"

# Landmark polygon loops verified against MediaPipe FACE_LANDMARKS_TESSELATION.
# MediaPipe uses anatomical left/right (subject's left/right).
_ROI_POLYGONS: Dict[str, List[int]] = {
    "forehead": [
        103, 67, 109, 10, 338, 297, 332,
        333, 299, 337, 151, 108, 69, 104,
    ],
    "left_cheek": [352, 280, 330, 266, 425, 411],
    "right_cheek": [123, 50, 101, 36, 205, 187],
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class CorrectionResult:
    """Output returned by ``ColorCorrector.correct_image``."""

    corrected_rgb: np.ndarray
    wb_gains: np.ndarray
    median_L_before: float
    median_L_after: float
    cheek_L_diff: float
    uneven_lighting: bool
    exposure_gain: float
    face_detected: bool


def _ensure_rgb_uint8(image_rgb: np.ndarray) -> np.ndarray:
    """Validate an HxWx3 RGB uint8 image."""
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        shape = None if image_rgb is None else image_rgb.shape
        raise ValueError(f"Expected an HxWx3 RGB image, got shape {shape}.")
    if image_rgb.dtype != np.uint8:
        return np.clip(image_rgb, 0, 255).astype(np.uint8)
    return image_rgb


def _resolve_model_path(
    model_path: Optional[str | os.PathLike[str]] = None,
    auto_download: bool = True,
) -> Path:
    """Find (or auto-download) ``face_landmarker.task`` for the MediaPipe Tasks API."""
    if model_path is not None:
        p = Path(model_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"FaceLandmarker model not found: {p}")
        return p

    module_model = Path(__file__).resolve().parent / "models" / _DEFAULT_MODEL_FILENAME
    candidates = [
        module_model,
        Path.cwd() / "models" / _DEFAULT_MODEL_FILENAME,
        Path.cwd() / _DEFAULT_MODEL_FILENAME,
        Path.home() / ".cache" / "mediapipe" / _DEFAULT_MODEL_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if not auto_download:
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"'{_DEFAULT_MODEL_FILENAME}' not found (searched: {searched}). "
            f"Download from {_FACE_LANDMARKER_MODEL_URL} and pass model_path=..."
        )

    module_model.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = module_model.with_suffix(".task.part")
    try:
        urllib.request.urlretrieve(_FACE_LANDMARKER_MODEL_URL, str(tmp_path))
        tmp_path.replace(module_model)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download '{_DEFAULT_MODEL_FILENAME}'. "
            f"Download manually from {_FACE_LANDMARKER_MODEL_URL} to {module_model}. "
            f"Original error: {exc}"
        ) from exc
    return module_model


def _save_bgr_image(output_path: Path, image_bgr: np.ndarray) -> None:
    """Save a BGR image, creating parent folders and using high JPEG quality."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    params = (
        [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        if output_path.suffix.lower() in {".jpg", ".jpeg"}
        else []
    )
    if not cv2.imwrite(str(output_path), image_bgr, params):
        raise RuntimeError(f"Failed to write image: {output_path}")


class ColorCorrector:
    """Final CPU-only facial color and lighting correction model.

    Args:
        minkowski_p: Minkowski norm exponent for Shades of Gray (default: 6.0).
        gain_bounds: Per-channel gain clamp before dampening (default: ``(0.65, 1.5)``).
        wb_strength: Dampening factor applied to clamped gains via
            ``1.0 + wb_strength * (gain - 1.0)`` (default: 0.6).
        L_bounds: Dead-zone ``(min_L, max_L)`` in OpenCV's ``0-255`` LAB scale
            (default: ``(135.0, 195.0)``). Faces already inside this range are
            left unscaled; faces outside are gently clamped to the nearest bound.
        uneven_lighting_threshold: Threshold on ``|mean_L_left - mean_L_right|``
            for flagging uneven side lighting (default: 15.0).
        exposure_bounds: Safety clamp for linear-``Y`` exposure multiplier
            (default: ``(0.25, 4.0)``).
        min_detection_confidence: Minimum MediaPipe face detection confidence.
        model_path: Optional path to ``face_landmarker.task`` (MediaPipe Tasks API).
        auto_download_model: Download ``face_landmarker.task`` automatically if missing.
    """

    def __init__(
        self,
        minkowski_p: float = 6.0,
        gain_bounds: Tuple[float, float] = (0.65, 1.5),
        wb_strength: float = 0.6,
        L_bounds: Tuple[float, float] = (135.0, 195.0),
        uneven_lighting_threshold: float = 15.0,
        exposure_bounds: Tuple[float, float] = (0.25, 4.0),
        min_detection_confidence: float = 0.5,
        model_path: Optional[str | os.PathLike[str]] = None,
        auto_download_model: bool = True,
    ) -> None:
        if minkowski_p <= 0:
            raise ValueError("minkowski_p must be positive.")
        if gain_bounds[0] <= 0 or gain_bounds[0] > gain_bounds[1]:
            raise ValueError(f"Invalid gain_bounds: {gain_bounds}")
        if not (0.0 <= wb_strength <= 1.0):
            raise ValueError("wb_strength must lie in [0, 1].")
        if not (0.0 < L_bounds[0] <= L_bounds[1] < 255.0):
            raise ValueError(f"Invalid L_bounds: {L_bounds}")

        self.minkowski_p = float(minkowski_p)
        self.gain_min = float(gain_bounds[0])
        self.gain_max = float(gain_bounds[1])
        self.wb_strength = float(wb_strength)
        self.L_min = float(L_bounds[0])
        self.L_max = float(L_bounds[1])
        self.uneven_lighting_threshold = float(uneven_lighting_threshold)
        self.exposure_min = float(exposure_bounds[0])
        self.exposure_max = float(exposure_bounds[1])
        self.min_detection_confidence = float(min_detection_confidence)
        self.model_path = model_path
        self.auto_download_model = auto_download_model

        self._backend: str
        self._face_mesh = None
        self._face_landmarker = None
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=self.min_detection_confidence,
            )
            return

        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        resolved = _resolve_model_path(self.model_path, auto_download=self.auto_download_model)
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(resolved),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_detection_confidence,
        )
        self._backend = "tasks"
        self._face_landmarker = FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
        if self._face_landmarker is not None:
            self._face_landmarker.close()
            self._face_landmarker = None

    def __enter__(self) -> "ColorCorrector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _apply_white_balance(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        img_f = rgb.astype(np.float64) / 255.0
        p = self.minkowski_p
        powered = np.power(np.maximum(img_f, 0.0), p)
        illuminant = np.power(np.mean(powered, axis=(0, 1)), 1.0 / p)

        mean_illum = float(np.mean(illuminant))
        if mean_illum < 1e-6:
            return rgb.copy(), np.ones(3, dtype=np.float64)

        gains = mean_illum / np.maximum(illuminant, 1e-6)
        gains = np.clip(gains, self.gain_min, self.gain_max)
        # Dampen gains toward 1.0 so natural skin warmth is preserved.
        gains = 1.0 + self.wb_strength * (gains - 1.0)

        balanced = np.clip(rgb.astype(np.float64) * gains.reshape(1, 1, 3), 0.0, 255.0)
        return np.round(balanced).astype(np.uint8), gains

    def _detect_roi_masks(self, rgb: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        h, w = rgb.shape[:2]
        if self._backend == "solutions":
            result = self._face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return None
            raw_lms = result.multi_face_landmarks[0].landmark
        else:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            result = self._face_landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None
            raw_lms = result.face_landmarks[0]

        coords = np.empty((len(raw_lms), 2), dtype=np.int32)
        for idx, lm in enumerate(raw_lms):
            coords[idx, 0] = int(np.clip(round(lm.x * (w - 1)), 0, w - 1))
            coords[idx, 1] = int(np.clip(round(lm.y * (h - 1)), 0, h - 1))

        masks: Dict[str, np.ndarray] = {}
        for name, indices in _ROI_POLYGONS.items():
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [coords[indices]], 255)
            masks[name] = mask
        return masks

    @staticmethod
    def _lab_L_to_Y(L_cv: np.ndarray) -> np.ndarray:
        L_star = np.clip(L_cv, 0.0, 255.0) * (100.0 / 255.0)
        f = (L_star + 16.0) / 116.0
        return np.where(L_star > 8.0, np.power(f, 3.0), L_star / 903.296296)

    @staticmethod
    def _Y_to_lab_L(Y: np.ndarray) -> np.ndarray:
        Y_c = np.clip(Y, 0.0, 1.0)
        L_star = np.where(
            Y_c > 0.00885645,
            116.0 * np.cbrt(Y_c) - 16.0,
            903.296296 * Y_c,
        )
        return L_star * (255.0 / 100.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def correct_image(self, image_rgb: np.ndarray) -> CorrectionResult:
        """Color-correct an RGB ``uint8`` image and return a ``CorrectionResult``.

        If no face is detected, the white-balanced image is still returned with
        ``face_detected=False`` and no lightness scaling applied.
        """
        rgb = _ensure_rgb_uint8(image_rgb)

        # Step 1: Dampened Shades of Gray white balance
        wb_rgb, gains = self._apply_white_balance(rgb)

        # Step 2: Detect face ROIs for brightness & symmetry checks
        masks = self._detect_roi_masks(wb_rgb)
        lab = cv2.cvtColor(wb_rgb, cv2.COLOR_RGB2LAB)
        L_channel = lab[:, :, 0].astype(np.float64)

        if masks is None:
            med_L = float(np.median(L_channel))
            return CorrectionResult(
                corrected_rgb=wb_rgb,
                wb_gains=gains,
                median_L_before=med_L,
                median_L_after=med_L,
                cheek_L_diff=0.0,
                uneven_lighting=False,
                exposure_gain=1.0,
                face_detected=False,
            )

        left_px = L_channel[masks["left_cheek"] > 0]
        right_px = L_channel[masks["right_cheek"] > 0]
        forehead_px = L_channel[masks["forehead"] > 0]

        mean_L_left = float(np.mean(left_px)) if left_px.size else 0.0
        mean_L_right = float(np.mean(right_px)) if right_px.size else 0.0
        cheek_L_diff = abs(mean_L_left - mean_L_right)
        uneven_lighting = cheek_L_diff > self.uneven_lighting_threshold

        ref_chunks = [p for p in (forehead_px, left_px, right_px) if p.size]
        median_L_before = (
            float(np.median(np.concatenate(ref_chunks)))
            if ref_chunks
            else float(np.median(L_channel))
        )

        # Step 3: Scale only if median L* falls outside [L_min, L_max]
        if median_L_before < self.L_min:
            target_L: Optional[float] = self.L_min
        elif median_L_before > self.L_max:
            target_L = self.L_max
        else:
            target_L = None

        if target_L is None:
            return CorrectionResult(
                corrected_rgb=wb_rgb,
                wb_gains=gains,
                median_L_before=median_L_before,
                median_L_after=median_L_before,
                cheek_L_diff=cheek_L_diff,
                uneven_lighting=uneven_lighting,
                exposure_gain=1.0,
                face_detected=True,
            )

        median_Y = float(self._lab_L_to_Y(np.array([median_L_before]))[0])
        target_Y = float(self._lab_L_to_Y(np.array([target_L]))[0])
        exposure_gain = float(
            np.clip(target_Y / max(median_Y, 1e-4), self.exposure_min, self.exposure_max)
        )

        Y_scaled = self._lab_L_to_Y(L_channel) * exposure_gain
        knee = 0.88
        headroom = 1.0 - knee
        Y_norm = np.where(
            Y_scaled <= knee,
            Y_scaled,
            knee + headroom * (1.0 - np.exp(-(Y_scaled - knee) / headroom)),
        )
        lab_norm = lab.copy()
        lab_norm[:, :, 0] = np.clip(np.round(self._Y_to_lab_L(Y_norm)), 0, 255).astype(np.uint8)

        if ref_chunks:
            L_after = lab_norm[:, :, 0].astype(np.float64)
            median_L_after = float(
                np.median(
                    np.concatenate(
                        [
                            L_after[masks[name] > 0]
                            for name in ("forehead", "left_cheek", "right_cheek")
                            if np.any(masks[name] > 0)
                        ]
                    )
                )
            )
        else:
            median_L_after = float(np.median(lab_norm[:, :, 0]))

        corrected_rgb = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB)
        return CorrectionResult(
            corrected_rgb=corrected_rgb,
            wb_gains=gains,
            median_L_before=median_L_before,
            median_L_after=median_L_after,
            cheek_L_diff=cheek_L_diff,
            uneven_lighting=uneven_lighting,
            exposure_gain=exposure_gain,
            face_detected=True,
        )

    def correct_file(
        self,
        input_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
        save_comparison: bool = False,
    ) -> CorrectionResult:
        """Read an image from disk, color-correct it, and save to ``output_path``."""
        in_p = Path(input_path)
        out_p = Path(output_path)

        bgr = cv2.imread(str(in_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read image: {in_p}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.correct_image(rgb)
        corr_bgr = cv2.cvtColor(result.corrected_rgb, cv2.COLOR_RGB2BGR)
        _save_bgr_image(out_p, corr_bgr)

        if save_comparison:
            comp_bgr = _make_side_by_side(bgr, corr_bgr, result)
            comp_path = out_p.with_name(f"{out_p.stem}_compare{out_p.suffix or '.jpg'}")
            _save_bgr_image(comp_path, comp_bgr)

        return result


def _make_side_by_side(
    orig_bgr: np.ndarray,
    corr_bgr: np.ndarray,
    result: CorrectionResult,
) -> np.ndarray:
    """Create a clean side-by-side [Original | Corrected] comparison image."""
    h, w = orig_bgr.shape[:2]
    target_h = min(h, 720)
    scale = target_h / max(h, 1)
    target_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    left = cv2.resize(orig_bgr, (target_w, target_h), interpolation=interp)
    right = cv2.resize(corr_bgr, (target_w, target_h), interpolation=interp)

    for panel, label in ((left, "Original"), (right, "Color-Corrected")):
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(panel, (8, 8), (tw + 20, th + 20), (20, 20, 20), -1)
        cv2.putText(
            panel,
            label,
            (14, th + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )

    divider = np.full((target_h, 4, 3), 220, dtype=np.uint8)
    pair = np.hstack([left, divider, right])

    header = np.full((42, pair.shape[1], 3), 30, dtype=np.uint8)
    status = (
        f"WB=({result.wb_gains[0]:.2f}, {result.wb_gains[1]:.2f}, {result.wb_gains[2]:.2f})  |  "
        f"L*: {result.median_L_before:.1f} -> {result.median_L_after:.1f}  |  "
        f"uneven_lighting={result.uneven_lighting} (dL={result.cheek_L_diff:.1f})"
    )
    color = (70, 95, 245) if result.uneven_lighting else (90, 210, 120)
    cv2.putText(
        header, status, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
    )
    return np.vstack([header, pair])


def correct_image(
    image_rgb: np.ndarray,
    wb_strength: float = 0.6,
    L_bounds: Tuple[float, float] = (135.0, 195.0),
    model_path: Optional[str | os.PathLike[str]] = None,
) -> np.ndarray:
    """One-line convenience helper returning only the corrected RGB ``uint8`` image."""
    with ColorCorrector(
        wb_strength=wb_strength,
        L_bounds=L_bounds,
        model_path=model_path,
    ) as corrector:
        return corrector.correct_image(image_rgb).corrected_rgb
