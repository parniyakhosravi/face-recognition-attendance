"""
encode_faces.py

Scans the `dataset/` directory for person subdirectories,
encodes each face image found, and persists the encodings
to `encodings.pkl` for use by the recognition pipeline.

Expected dataset layout:
    dataset/
        John_Doe/
            img1.jpg
            img2.png
        Jane_Smith/
            photo.jpg
"""

import os
import pickle
import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import face_recognition
import numpy as np


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
DATASET_DIR = Path("dataset")
ENCODINGS_FILE = Path("encodings.pkl")


class FaceDatabase(NamedTuple):
    encodings: list[np.ndarray]
    names: list[str]


def _load_image_rgb(image_path: Path) -> np.ndarray | None:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_dataset(dataset_dir: Path, model: str = "hog") -> FaceDatabase:
    known_encodings: list[np.ndarray] = []
    known_names: list[str] = []

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    person_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if not person_dirs:
        raise ValueError("No person subdirectories found in dataset/")

    for person_dir in person_dirs:
        name = person_dir.name.replace("_", " ")
        image_paths = [
            p for p in person_dir.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if not image_paths:
            print(f"[WARN] No images found for: {name}")
            continue

        print(f"[INFO] Encoding {len(image_paths)} image(s) for: {name}")

        for image_path in image_paths:
            rgb = _load_image_rgb(image_path)
            if rgb is None:
                print(f"[WARN] Could not read: {image_path}")
                continue

            boxes = face_recognition.face_locations(rgb, model=model)
            encodings = face_recognition.face_encodings(rgb, boxes)

            if not encodings:
                print(f"[WARN] No face detected in: {image_path.name}")
                continue

            if len(encodings) > 1:
                print(f"[WARN] Multiple faces in {image_path.name}; using first")

            known_encodings.append(encodings[0])
            known_names.append(name)

    return FaceDatabase(encodings=known_encodings, names=known_names)


def save_encodings(db: FaceDatabase, output_path: Path) -> None:
    with open(output_path, "wb") as f:
        pickle.dump({"encodings": db.encodings, "names": db.names}, f)
    print(f"[INFO] Saved {len(db.names)} encoding(s) → {output_path}")


def load_encodings(path: Path) -> FaceDatabase:
    if not path.exists():
        raise FileNotFoundError(f"Encodings file not found: {path}")
    with open(path, "rb") as f:
        data = pickle.load(f)
    return FaceDatabase(encodings=data["encodings"], names=data["names"])


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Encode faces from dataset/")
    parser.add_argument(
        "--dataset", type=Path, default=DATASET_DIR,
        help="Path to dataset directory (default: dataset/)"
    )
    parser.add_argument(
        "--output", type=Path, default=ENCODINGS_FILE,
        help="Output path for encodings pickle (default: encodings.pkl)"
    )
    parser.add_argument(
        "--model", choices=["hog", "cnn"], default="hog",
        help="Face detection model: hog (CPU-fast) or cnn (GPU-accurate)"
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    db = encode_dataset(args.dataset, model=args.model)
    if not db.encodings:
        print("[ERROR] No valid face encodings produced. Check your dataset.")
        return
    save_encodings(db, args.output)


if __name__ == "__main__":
    main()
