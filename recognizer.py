"""
recognizer.py

Real-time face recognition engine.
Loads encodings from disk, captures webcam frames, and yields
recognition results to callers via an iterator interface.
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator

import cv2
import face_recognition
import numpy as np


ENCODINGS_FILE = Path("encodings.pkl")
TOLERANCE = 0.50        # lower → stricter matching
SCALE_FACTOR = 0.25     # downscale for detection speed; 1/4 res
PROCESS_EVERY_N = 2     # process every N-th frame to reduce CPU load


@dataclass
class RecognitionFrame:
    frame: np.ndarray
    detections: list[tuple[str, tuple[int, int, int, int]]]  # (name, (top,right,bottom,left))
    newly_marked: list[str] = field(default_factory=list)


def _load_database(path: Path) -> tuple[list[np.ndarray], list[str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Encodings not found at '{path}'. Run encode_faces.py first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]


def _draw_annotations(
    frame: np.ndarray,
    detections: list[tuple[str, tuple[int, int, int, int]]],
    newly_marked: list[str],
) -> np.ndarray:
    for name, (top, right, bottom, left) in detections:
        color = (0, 200, 0) if name in newly_marked else (200, 200, 200)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        label_bg_top = bottom - 35 if bottom - 35 > bottom else bottom
        cv2.rectangle(frame, (left, label_bg_top - 2), (right, bottom + 2), color, cv2.FILLED)
        cv2.putText(
            frame, name,
            (left + 6, bottom - 6),
            cv2.FONT_HERSHEY_DUPLEX, 0.7,
            (10, 10, 10), 1,
        )
    return frame


class FaceRecognizer:
    def __init__(
        self,
        encodings_path: Path = ENCODINGS_FILE,
        tolerance: float = TOLERANCE,
        scale_factor: float = SCALE_FACTOR,
        model: str = "hog",
    ) -> None:
        self._known_encodings, self._known_names = _load_database(encodings_path)
        self._tolerance = tolerance
        self._scale = scale_factor
        self._model = model

    def _identify(self, rgb_small: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        locations = face_recognition.face_locations(rgb_small, model=self._model)
        encodings = face_recognition.face_encodings(rgb_small, locations)

        results: list[tuple[str, tuple[int, int, int, int]]] = []
        inv = int(1 / self._scale)

        for encoding, location in zip(encodings, locations):
            distances = face_recognition.face_distance(self._known_encodings, encoding)
            best_idx = int(np.argmin(distances)) if len(distances) > 0 else -1

            if best_idx >= 0 and distances[best_idx] <= self._tolerance:
                name = self._known_names[best_idx]
            else:
                name = "Unknown"

            top, right, bottom, left = location
            scaled_loc = (top * inv, right * inv, bottom * inv, left * inv)
            results.append((name, scaled_loc))

        return results

    def stream(
        self,
        camera_index: int = 0,
        mark_callback: "Callable[[str], bool] | None" = None,
    ) -> Generator[RecognitionFrame, None, None]:
        """
        Yields RecognitionFrame for each processed webcam frame.
        `mark_callback(name)` is called per recognized (non-Unknown) face;
        should return True if attendance was newly recorded.
        """
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}")

        frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % PROCESS_EVERY_N != 0:
                    yield RecognitionFrame(frame=frame, detections=[], newly_marked=[])
                    continue

                small = cv2.resize(frame, (0, 0), fx=self._scale, fy=self._scale)
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                detections = self._identify(rgb_small)
                newly_marked: list[str] = []

                if mark_callback is not None:
                    for name, _ in detections:
                        if name != "Unknown":
                            if mark_callback(name):
                                newly_marked.append(name)

                yield RecognitionFrame(
                    frame=frame,
                    detections=detections,
                    newly_marked=newly_marked,
                )
        finally:
            cap.release()
