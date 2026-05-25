#!/usr/bin/env python3
"""
DroneWatch — Real-time on-device drone detection for law enforcement.
Fine-tuned YOLO26 MLX running entirely on Apple Silicon. No cloud required.

Usage:
    python detect_drones.py                          # webcam (index 0)
    python detect_drones.py --source 1               # iPhone via Continuity Camera
    python detect_drones.py --source video.mp4       # video file
    python detect_drones.py --source 0 --save        # save annotated video to results/
    python detect_drones.py --source 0 --conf 0.4    # stricter confidence threshold
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from yolo26mlx import YOLO

DRONE_CLASS_ID = 1      # Bird=0, Drone=1, Plane=2
ALERT_COOLDOWN = 3.0    # seconds between audio alerts to avoid spam


def play_alert():
    subprocess.Popen(["afplay", "/System/Library/Sounds/Ping.aiff"])


CLASS_NAMES = {0: "Bird", 1: "Drone", 2: "Plane"}
# Frames a non-drone track must show "Drone" before being promoted to drone.
DRONE_CONFIRM_FRAMES = 4
# Once a track is confirmed as a drone it NEVER downgrades, even if the
# detector briefly predicts a different class during a bird overlap.
DRONE_TRACKER = "configs/dronewatch.yaml"


def run(model, source, conf: float, save: bool, tracker: str = DRONE_TRACKER):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: cannot open source '{source}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save:
        out_path = Path("results/drone_detection.mp4")
        out_path.parent.mkdir(exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        print(f"Saving annotated video to {out_path}")

    last_alert_time = 0.0
    last_drone_seen = -999
    frame_idx = 0
    confirmed_drones: set[int] = set()       # track IDs permanently confirmed as drone
    drone_candidate: dict[int, int] = {}     # track_id → consecutive drone-detection count

    print("DroneWatch active — press q to quit\n")

    SKIP = 2  # run inference every Nth frame to reduce lag on slower hardware
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % SKIP != 0:
            frame_idx += 1
            continue

        results = model.track(frame, tracker=tracker, conf=conf, persist=True)
        tracked = results[0]

        cls_ids      = []
        locked_cls_ids = []
        confs        = []
        track_ids    = []
        xyxys        = []

        if tracked.boxes is not None and len(tracked.boxes) > 0:
            cls_ids   = np.array(tracked.boxes.cls).flatten().astype(int)
            confs     = np.array(tracked.boxes.conf).flatten()
            xyxys     = np.array(tracked.boxes.xyxy).reshape(-1, 4)
            track_ids = (
                np.array(tracked.boxes.id).flatten().astype(int)
                if tracked.boxes.is_track else list(range(len(cls_ids)))
            )

            # Resolve class per track with permanent drone lock:
            # - A track confirmed as drone stays drone forever (no downgrade).
            # - A non-drone track needs DRONE_CONFIRM_FRAMES consecutive drone
            #   detections before being promoted, preventing bird→drone false positives.
            locked_cls_ids = []
            for cls_id, track_id in zip(cls_ids, track_ids, strict=False):
                if track_id in confirmed_drones:
                    locked_cls_ids.append(DRONE_CLASS_ID)
                elif cls_id == DRONE_CLASS_ID:
                    count = drone_candidate.get(track_id, 0) + 1
                    drone_candidate[track_id] = count
                    if count >= DRONE_CONFIRM_FRAMES:
                        confirmed_drones.add(track_id)
                        drone_candidate.pop(track_id, None)
                        locked_cls_ids.append(DRONE_CLASS_ID)
                    else:
                        locked_cls_ids.append(cls_id)
                else:
                    drone_candidate.pop(track_id, None)
                    locked_cls_ids.append(cls_id)

            for locked_cls, conf_score, track_id in zip(locked_cls_ids, confs, track_ids, strict=False):
                if locked_cls == DRONE_CLASS_ID:
                    print(f"  [DRONE DETECTED]  Track #{track_id}  conf={conf_score:.2f}  frame={frame_idx}")
                    now = time.time()
                    if now - last_alert_time >= ALERT_COOLDOWN:
                        play_alert()
                        last_alert_time = now

        annotated = frame.copy()
        h, w = annotated.shape[:2]
        drone_active = any(c == DRONE_CLASS_ID for c in locked_cls_ids)
        if drone_active:
            last_drone_seen = frame_idx

        for locked_cls, conf_score, track_id, box in zip(locked_cls_ids, confs, track_ids, xyxys, strict=False):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Stable hue keyed on track ID — color never changes even if label flips
            hue = (track_id * 47) % 180
            bgr_color = cv2.cvtColor(
                np.uint8([[[hue, 220, 210]]]), cv2.COLOR_HSV2BGR
            )[0][0].tolist()

            if locked_cls == DRONE_CLASS_ID:
                # Drone: thick red box overrides track color for maximum visibility
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"DRONE #{track_id}  {conf_score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 0, 255), -1)
                cv2.putText(annotated, label, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            else:
                # Bird / Plane: track-colored diamond + small label, no box
                name = CLASS_NAMES.get(locked_cls, str(locked_cls))
                cv2.drawMarker(annotated, (cx, cy), bgr_color,
                               cv2.MARKER_DIAMOND, markerSize=18, thickness=2)
                cv2.putText(annotated, f"{name} #{track_id}", (cx + 12, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr_color, 1)

        # Persistent status banner — stays visible for 2s after last drone frame
        banner_hold_frames = int(fps * 2)
        if frame_idx - last_drone_seen <= banner_hold_frames:
            cv2.rectangle(annotated, (0, 0), (w, 44), (0, 140, 0), -1)
            cv2.putText(annotated, "  !! DRONE DETECTED !!", (8, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        if writer is not None:
            writer.write(annotated)

        cv2.imshow("DroneWatch", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
        print(f"\nSaved to {out_path}")
    cv2.destroyAllWindows()
    print(f"Processed {frame_idx} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="DroneWatch — On-device drone detection running on Apple Silicon"
    )
    parser.add_argument(
        "--model", default="models/yolo26n-drone.safetensors",
        help="Path to fine-tuned model weights (default: models/yolo26n-drone.safetensors)"
    )
    parser.add_argument(
        "--source", default="0",
        help="Camera index (0=built-in, 1=iPhone) or path to video file (default: 0)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.20,
        help="Detection confidence threshold (default: 0.20)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save annotated video to results/drone_detection.mp4"
    )
    parser.add_argument(
        "--tracker", default=DRONE_TRACKER,
        help="Tracker config path (default: configs/dronewatch.yaml). Use 'bytetrack' for faster tracking."
    )
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    tracker = "bytetrack.yaml" if args.tracker == "bytetrack" else args.tracker
    model = YOLO(args.model)
    model.names = {0: "Bird", 1: "Drone", 2: "Plane"}
    run(model, source, conf=args.conf, save=args.save, tracker=tracker)


if __name__ == "__main__":
    main()
