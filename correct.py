"""Simple CLI to color-correct a single image or an entire folder of images.

Examples:
    # Single image
    python correct.py --input photo.jpg --output corrected.jpg

    # Folder of images
    python correct.py --input ./photos --output ./corrected_photos

    # Also save side-by-side [Original | Corrected] comparison images
    python correct.py --input ./photos --output ./corrected_photos --compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from color_corrector import SUPPORTED_EXTENSIONS, ColorCorrector


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply CPU-only facial lighting and color correction to an image or folder."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to an input image file OR a folder containing images.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Path to the output image file (for single image) OR output folder (for batch).",
    )
    parser.add_argument(
        "--wb_strength",
        type=float,
        default=0.6,
        help="White-balance dampening strength in [0, 1] (default: 0.6).",
    )
    parser.add_argument(
        "--min_L",
        type=float,
        default=135.0,
        help="Lower dead-zone bound for median facial L* on 0-255 scale (default: 135.0).",
    )
    parser.add_argument(
        "--max_L",
        type=float,
        default=195.0,
        help="Upper dead-zone bound for median facial L* on 0-255 scale (default: 195.0).",
    )
    parser.add_argument(
        "--uneven_threshold",
        type=float,
        default=15.0,
        help="Threshold on |L_left_cheek - L_right_cheek| for uneven_lighting flag (default: 15.0).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also save a side-by-side [Original | Corrected] image alongside each output.",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=None,
        help="Optional custom path to MediaPipe face_landmarker.task.",
    )
    return parser.parse_args()


def _print_status(name: str, res, out_path: Path) -> None:
    gains = f"({res.wb_gains[0]:.2f}, {res.wb_gains[1]:.2f}, {res.wb_gains[2]:.2f})"
    face_note = "face_ok" if res.face_detected else "no_face(wb_only)"
    print(
        f"[{face_note}] {name} -> {out_path} | "
        f"WB={gains} | L*: {res.median_L_before:.1f}->{res.median_L_after:.1f} | "
        f"uneven_lighting={res.uneven_lighting} (dL={res.cheek_L_diff:.1f})"
    )


def main() -> int:
    args = _parse_args()
    in_path: Path = args.input
    out_path: Path = args.output

    if not in_path.exists():
        print(f"Error: input path does not exist: {in_path}", file=sys.stderr)
        return 1

    with ColorCorrector(
        wb_strength=args.wb_strength,
        L_bounds=(args.min_L, args.max_L),
        uneven_lighting_threshold=args.uneven_threshold,
        model_path=args.model_path,
    ) as corrector:
        if in_path.is_file():
            # If user passes an output directory for a single file, keep original filename.
            target = (
                out_path / in_path.name
                if out_path.is_dir() or out_path.suffix == ""
                else out_path
            )
            res = corrector.correct_file(
                in_path, target, save_comparison=args.compare
            )
            _print_status(in_path.name, res, target)
            return 0

        if not in_path.is_dir():
            print(f"Error: unsupported input path: {in_path}", file=sys.stderr)
            return 1

        images = sorted(
            p for p in in_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not images:
            print(
                f"Error: no supported images found in {in_path} "
                f"(supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})",
                file=sys.stderr,
            )
            return 1

        out_path.mkdir(parents=True, exist_ok=True)
        for img_path in images:
            target = out_path / img_path.name
            res = corrector.correct_file(
                img_path, target, save_comparison=args.compare
            )
            _print_status(img_path.name, res, target)

        print(f"\nDone. Saved {len(images)} color-corrected images to: {out_path.resolve()}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
