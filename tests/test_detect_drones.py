"""Tests for detect_drones.py — DroneWatch application.

Covers: alert cooldown, class filtering, CLI argument parsing,
source type conversion, and the detection loop with mocked camera/model.

Run:
    python -m pytest tests/test_detect_drones.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="OpenCV required for DroneWatch tests")
pytest.importorskip("mlx.core", reason="MLX requires Apple Silicon")

# Add repo root to path so detect_drones.py is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from detect_drones import ALERT_COOLDOWN, DRONE_CLASS_ID, play_alert, run

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_drone_class_id_is_1(self):
        # Bird=0, Drone=1, Plane=2 — must match configs/drone.yaml
        assert DRONE_CLASS_ID == 1

    def test_alert_cooldown_positive(self):
        assert ALERT_COOLDOWN > 0


# ---------------------------------------------------------------------------
# play_alert
# ---------------------------------------------------------------------------


class TestPlayAlert:
    def test_calls_afplay(self):
        with patch("detect_drones.subprocess.Popen") as mock_popen:
            play_alert()
            mock_popen.assert_called_once_with(["afplay", "/System/Library/Sounds/Ping.aiff"])


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


class TestArgParsing:
    def _parse(self, args):
        """Parse args via argparse without executing main()."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--model", default="models/yolo26n-drone.npz")
        parser.add_argument("--source", default="0")
        parser.add_argument("--conf", type=float, default=0.35)
        parser.add_argument("--save", action="store_true")
        return parser.parse_args(args)

    def test_defaults(self):
        args = self._parse([])
        assert args.model == "models/yolo26n-drone.npz"
        assert args.source == "0"
        assert args.conf == 0.35
        assert args.save is False

    def test_source_override(self):
        args = self._parse(["--source", "1"])
        assert args.source == "1"

    def test_save_flag(self):
        args = self._parse(["--save"])
        assert args.save is True

    def test_conf_override(self):
        args = self._parse(["--conf", "0.5"])
        assert args.conf == 0.5

    def test_model_override(self):
        args = self._parse(["--model", "models/custom.npz"])
        assert args.model == "models/custom.npz"


# ---------------------------------------------------------------------------
# Source type conversion
# ---------------------------------------------------------------------------


class TestSourceConversion:
    def test_digit_string_becomes_int(self):
        source = "0"
        result = int(source) if source.isdigit() else source
        assert result == 0
        assert isinstance(result, int)

    def test_camera_index_1(self):
        source = "1"
        result = int(source) if source.isdigit() else source
        assert result == 1

    def test_video_path_stays_string(self):
        source = "video.mp4"
        result = int(source) if source.isdigit() else source
        assert result == "video.mp4"
        assert isinstance(result, str)

    def test_absolute_path_stays_string(self):
        source = "/Users/tinkerbell/drone_footage.mp4"
        result = int(source) if source.isdigit() else source
        assert result == source


# ---------------------------------------------------------------------------
# Detection loop — mocked camera and model
# ---------------------------------------------------------------------------


def _make_mock_boxes(cls_ids, conf_scores, track_ids=None):
    """Build a mock Boxes object matching the detect_drones.py API."""
    boxes = MagicMock()
    boxes.__len__ = MagicMock(return_value=len(cls_ids))
    boxes.cls = np.array(cls_ids, dtype=float)
    boxes.conf = np.array(conf_scores, dtype=float)
    boxes.is_track = track_ids is not None
    boxes.id = np.array(track_ids, dtype=float) if track_ids is not None else None
    return boxes


def _make_mock_result(cls_ids, conf_scores, track_ids=None):
    result = MagicMock()
    result.boxes = _make_mock_boxes(cls_ids, conf_scores, track_ids)
    result.orig_img = np.zeros((480, 640, 3), dtype=np.uint8)
    result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    return result


def _make_mock_cap(frames=3, open_=True):
    """VideoCapture mock that yields `frames` blank frames then stops."""
    cap = MagicMock()
    cap.isOpened.return_value = open_
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    read_returns = [(True, blank)] * frames + [(False, None)]
    cap.read.side_effect = read_returns
    cap.get.side_effect = lambda prop: {3: 640, 4: 480, 5: 30}.get(prop, 30)
    return cap


class TestDetectionLoop:
    def _run_with_mocks(self, model, cap, save=False, waitkey_returns=None):
        """Run detect_drones.run() with cv2 and subprocess fully mocked."""
        waitkey_seq = waitkey_returns or [0, 0, ord("q")]
        with (
            patch("detect_drones.cv2.VideoCapture", return_value=cap),
            patch("detect_drones.cv2.imshow"),
            patch("detect_drones.cv2.waitKey", side_effect=waitkey_seq),
            patch("detect_drones.cv2.destroyAllWindows"),
            patch("detect_drones.cv2.VideoWriter") as mock_writer_cls,
            patch("detect_drones.play_alert") as mock_alert,
        ):
            run(model, source=0, conf=0.35, save=save)
        return mock_alert, mock_writer_cls

    def test_no_alert_when_no_detections(self):
        result = _make_mock_result([], [])
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=2)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[0, ord("q")])
        mock_alert.assert_not_called()

    def test_alert_fires_on_drone_detection(self):
        result = _make_mock_result(cls_ids=[DRONE_CLASS_ID], conf_scores=[0.9], track_ids=[1])
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[ord("q")])
        mock_alert.assert_called_once()

    def test_no_alert_on_bird_detection(self):
        result = _make_mock_result(
            cls_ids=[0],
            conf_scores=[0.9],
            track_ids=[2],  # Bird
        )
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[ord("q")])
        mock_alert.assert_not_called()

    def test_no_alert_on_plane_detection(self):
        result = _make_mock_result(
            cls_ids=[2],
            conf_scores=[0.9],
            track_ids=[3],  # Plane
        )
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[ord("q")])
        mock_alert.assert_not_called()

    def test_alert_respects_cooldown(self):
        """Two drone detections in quick succession should only fire one alert."""
        result = _make_mock_result(cls_ids=[DRONE_CLASS_ID], conf_scores=[0.9], track_ids=[1])
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=2)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[0, ord("q")])
        assert mock_alert.call_count == 1

    def test_mixed_detections_only_alerts_on_drone(self):
        """Frame with bird + drone + plane should alert exactly once."""
        result = _make_mock_result(
            cls_ids=[0, DRONE_CLASS_ID, 2],
            conf_scores=[0.8, 0.9, 0.7],
            track_ids=[1, 2, 3],
        )
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        mock_alert, _ = self._run_with_mocks(model, cap, waitkey_returns=[ord("q")])
        mock_alert.assert_called_once()

    def test_writer_not_created_without_save(self):
        result = _make_mock_result([], [])
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        _, mock_writer_cls = self._run_with_mocks(
            model, cap, save=False, waitkey_returns=[ord("q")]
        )
        mock_writer_cls.assert_not_called()

    def test_writer_created_with_save(self):
        result = _make_mock_result([], [])
        result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=1)

        _, mock_writer_cls = self._run_with_mocks(model, cap, save=True, waitkey_returns=[ord("q")])
        mock_writer_cls.assert_called_once()

    def test_exits_on_q_keypress(self):
        """Loop should stop immediately when q is pressed."""
        result = _make_mock_result([], [])
        model = MagicMock()
        model.track.return_value = [result]
        cap = _make_mock_cap(frames=10)  # 10 frames available but q pressed on frame 1

        with (
            patch("detect_drones.cv2.VideoCapture", return_value=cap),
            patch("detect_drones.cv2.imshow"),
            patch("detect_drones.cv2.waitKey", return_value=ord("q")),
            patch("detect_drones.cv2.destroyAllWindows"),
            patch("detect_drones.cv2.VideoWriter"),
            patch("detect_drones.play_alert"),
        ):
            run(model, source=0, conf=0.35, save=False)

        # Only 1 frame should have been processed (q on first waitKey)
        assert model.track.call_count == 1
