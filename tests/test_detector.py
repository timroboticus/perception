from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from perception import Detector, FindObject

# Two candidates on one ball, one on a cat and one too faint. Centre and size in pixels, then
# a score per class.
RAW = [
    [32, 16, 16, 16, 0.9, 0.0],
    [33, 16, 16, 16, 0.8, 0.0],
    [32, 16, 16, 16, 0.0, 0.7],
    [8, 8, 4, 4, 0.1, 0.0],
]
CLEAN = [[24, 8, 40, 24, 0.9, 0], [24, 8, 40, 24, 0.7, 1]]


def model(path: Path, answer: np.ndarray) -> Path:
    """Gives the same answer to every 64 × 32 picture."""
    value = numpy_helper.from_array(answer.astype(np.float32)[None], "answer")
    graph = helper.make_graph(
        [helper.make_node("Identity", ["answer"], ["output"])],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, *answer.shape])],
        [value],
    )
    file = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(file, {"names": "{0: 'ball', 1: 'cat'}"})
    onnx.save(file, path)
    return path


@pytest.mark.parametrize("answer", [np.array(RAW).T, np.array(CLEAN)], ids=["raw", "clean"])
def test_boxes_are_shares_of_the_picture(tmp_path: Path, answer: np.ndarray) -> None:
    detector = Detector(model(tmp_path / "tiny.onnx", answer))
    # Twice as wide as the model's input, with grey bars of 8 pixels above and below.
    seen = detector.detect(np.zeros((32, 128, 3), np.uint8))
    assert seen.model_input.shape == (32, 64, 3)
    assert (seen.model_input[:8] == 114).all() and (seen.model_input[8:24] == 0).all()
    assert [d.name for d in seen.detections] == ["ball", "cat"]
    ball = seen.best("ball")
    assert ball is not None and seen.best("dog") is None
    assert ball.score == pytest.approx(0.9)
    assert ball.box == pytest.approx((0.375, 0.0, 0.625, 1.0))


def test_a_batch_of_robots_is_refused(tmp_path: Path) -> None:
    driver = FindObject(Detector(model(tmp_path / "tiny.onnx", np.array(CLEAN))), "ball")
    widths = {"time_s": 1, "odometry": 3, "seen": 1, "ranges_m": 3}
    with pytest.raises(ValueError, match="one robot"):
        driver({name: np.zeros((2, width)) for name, width in widths.items()}, True)
