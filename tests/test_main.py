"""The standalone entry point that doubles as the extraction-seam test."""

# cv2 is a C extension; pylint cannot introspect its members.
# pylint: disable=no-member

import json

import cv2
import numpy as np
import pytest

from pyvidaesthetics.__main__ import _jsonable, main
from tests import drifting, texture


def stub_capture(monkeypatch, n_frames=24):
    """Serve a drifting synthetic clip in place of a decoded file."""
    frames = drifting(texture(np.random.default_rng(0)), n_frames, shift=8)
    bgr = [np.ascontiguousarray((f[..., ::-1] * 255).astype(np.uint8)) for f in frames]

    class Capture:
        """Stub capture over the synthetic frames."""

        def __init__(self):
            self.pending = list(bgr)

        def isOpened(self):  # pylint: disable=invalid-name
            """Always open."""
            return True

        def get(self, prop):
            """Report the frame rate."""
            return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def read(self):
            """Pop the next frame."""
            return (True, self.pending.pop(0)) if self.pending else (False, None)

        def release(self):
            """No resources to free."""

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())


def test_score_command_prints_json(monkeypatch, capsys):
    """`score` emits the descriptor plus the aggregate as JSON."""
    stub_capture(monkeypatch)
    assert main(["score", "clip.mp4", "--seed", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_frames"] == 24 and payload["fps"] == 30.0
    assert payload["dynamics"]["stability"] == "periodic"
    assert len(payload["channel_energy"]) == 5
    assert -1.0 <= payload["score"] <= 1.0
    assert isinstance(payload["analyzer_version"], str)


def test_argv_is_used_when_no_arguments_are_passed(monkeypatch, capsys):
    """Omitting argv reads sys.argv, as the module entry point does."""
    stub_capture(monkeypatch, n_frames=4)
    monkeypatch.setattr("sys.argv", ["prog", "score", "clip.mp4", "--stride", "1"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["n_frames"] == 4


def test_unknown_command_exits():
    """An unrecognized subcommand fails the argument parser."""
    with pytest.raises(SystemExit):
        main(["bogus"])


def test_json_encoder_rejects_unknown_types():
    """The encoder converts numpy and enums only."""
    assert _jsonable(np.float32(0.5)) == pytest.approx(0.5)
    assert _jsonable(np.arange(2)) == [0, 1]
    with pytest.raises(TypeError):
        _jsonable(object())


def test_flash_json(monkeypatch, capsys):
    """Transitions across chunk boundaries count towards the same clip."""
    from unittest.mock import MagicMock
    from pyvidaesthetics import flash_risk

    capture = MagicMock()
    frames = np.zeros((64, 8, 8, 3), dtype=np.uint8)
    frames[24:46:2] = 255
    capture.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    capture.get.return_value = 30
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    assert main(["flash", "clip.mkv"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_frames"] == len(frames) and not payload["safe"]
    expected = flash_risk(frames.astype(np.float32) / 255, fps=30)
    assert payload["flashes"] == list(expected.flashes)
    capture.release.assert_called_once()


@pytest.mark.parametrize("fps", [0, 30])
def test_flash_rejects_incomplete_input(monkeypatch, fps):
    """Missing timing and empty clips must not look like passes."""
    from unittest.mock import MagicMock

    capture = MagicMock()
    capture.get.return_value = fps
    capture.read.return_value = False, None
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(ValueError):
        main(["flash", "empty"])
    capture.release.assert_called_once()
