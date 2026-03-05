"""
main.py

CLI entry point for the Face Recognition Attendance System.

Commands:
  run        Start real-time webcam attendance marking
  report     Generate daily attendance report
  charts     Generate visualization charts
  encode     Re-encode faces from dataset/
  add        Add a new person to the dataset via webcam capture
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2

from attendance_logger import AttendanceLogger
from encode_faces import encode_dataset, save_encodings, ENCODINGS_FILE
from recognizer import FaceRecognizer
from reporter import (
    generate_daily_report,
    plot_attendance_trend,
    plot_per_person_stats,
)


DATASET_DIR = Path("dataset")
CAPTURE_FRAMES = 5  # images captured per new person


def cmd_run(args: argparse.Namespace) -> None:
    logger = AttendanceLogger()

    try:
        recognizer = FaceRecognizer(
            encodings_path=ENCODINGS_FILE,
            tolerance=args.tolerance,
            model=args.model,
        )
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print("[INFO] Starting webcam. Press 'q' to quit.")

    for result in recognizer.stream(
        camera_index=args.camera,
        mark_callback=logger.mark,
    ):
        annotated = result.frame.copy()

        for name, (top, right, bottom, left) in result.detections:
            color = (0, 200, 0) if name in result.newly_marked else (180, 180, 180)
            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            cv2.rectangle(annotated, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(
                annotated, name,
                (left + 6, bottom - 8),
                cv2.FONT_HERSHEY_DUPLEX, 0.65,
                (10, 10, 10), 1,
            )

        for name in result.newly_marked:
            print(f"[ATTENDANCE] Marked: {name}")

        cv2.putText(
            annotated,
            "Press 'q' to quit",
            (10, annotated.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (200, 200, 200), 1,
        )
        cv2.imshow("Attendance System", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


def cmd_report(args: argparse.Namespace) -> None:
    logger = AttendanceLogger()
    generate_daily_report(logger, target_date=args.date)


def cmd_charts(args: argparse.Namespace) -> None:
    logger = AttendanceLogger()
    plot_attendance_trend(logger, days=args.days)
    plot_per_person_stats(logger, days=args.days)
    print(f"[INFO] Charts saved to reports/")


def cmd_encode(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset)
    try:
        db = encode_dataset(dataset_dir, model=args.model)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    if not db.encodings:
        print("[ERROR] No valid encodings produced.")
        sys.exit(1)

    save_encodings(db, ENCODINGS_FILE)


def cmd_add(args: argparse.Namespace) -> None:
    name = args.name.strip().replace(" ", "_")
    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}")
        sys.exit(1)

    print(f"[INFO] Capturing {CAPTURE_FRAMES} images for '{args.name}'.")
    print("[INFO] Press SPACE to capture a frame, 'q' to abort.")

    captured = 0
    while captured < CAPTURE_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        preview = frame.copy()
        cv2.putText(
            preview,
            f"Captured {captured}/{CAPTURE_FRAMES} — SPACE to capture, Q to quit",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2,
        )
        cv2.imshow(f"Add: {args.name}", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            save_path = person_dir / f"{captured:03d}.jpg"
            cv2.imwrite(str(save_path), frame)
            captured += 1
            print(f"[INFO] Saved: {save_path}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured == 0:
        print("[WARN] No images captured. Aborting.")
        shutil.rmtree(person_dir, ignore_errors=True)
        return

    print(f"[INFO] Captured {captured} image(s). Re-encoding dataset…")
    try:
        db = encode_dataset(DATASET_DIR)
        save_encodings(db, ENCODINGS_FILE)
        print(f"[INFO] '{args.name}' added successfully.")
    except Exception as e:
        print(f"[ERROR] Encoding failed: {e}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attendance",
        description="Face Recognition Attendance System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="Start real-time attendance marking")
    p_run.add_argument("--camera", type=int, default=0, help="Camera device index")
    p_run.add_argument("--tolerance", type=float, default=0.50,
                       help="Recognition tolerance (lower = stricter)")
    p_run.add_argument("--model", choices=["hog", "cnn"], default="hog",
                       help="Detection model")

    # --- report ---
    p_report = sub.add_parser("report", help="Generate daily attendance report")
    p_report.add_argument("--date", type=lambda s: __import__("datetime").date.fromisoformat(s),
                          default=None, help="Target date (YYYY-MM-DD), default: today")

    # --- charts ---
    p_charts = sub.add_parser("charts", help="Generate attendance charts")
    p_charts.add_argument("--days", type=int, default=30,
                           help="Number of past days to include")

    # --- encode ---
    p_encode = sub.add_parser("encode", help="Re-encode faces from dataset/")
    p_encode.add_argument("--dataset", default="dataset",
                           help="Dataset directory (default: dataset/)")
    p_encode.add_argument("--model", choices=["hog", "cnn"], default="hog")

    # --- add ---
    p_add = sub.add_parser("add", help="Add a new person via webcam")
    p_add.add_argument("name", help="Full name of the person")
    p_add.add_argument("--camera", type=int, default=0, help="Camera device index")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    dispatch = {
        "run": cmd_run,
        "report": cmd_report,
        "charts": cmd_charts,
        "encode": cmd_encode,
        "add": cmd_add,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
