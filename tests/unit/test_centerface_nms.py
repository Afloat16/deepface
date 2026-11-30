"""Suppression should match the ordered scalar algorithm, including score ties."""

import numpy as np
import pytest

from deepface.models.face_detection.onnx.CenterFace import CenterFace


def scalar_nms(boxes, scores, threshold):
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    order = np.argsort(scores)[::-1]
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for position, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(i)
        for j in order[position + 1 :]:
            if suppressed[j]:
                continue
            left = max(boxes[i, 0], boxes[j, 0])
            top = max(boxes[i, 1], boxes[j, 1])
            right = min(boxes[i, 2], boxes[j, 2])
            bottom = min(boxes[i, 3], boxes[j, 3])
            intersection = max(0, right - left + 1) * max(0, bottom - top + 1)
            overlap = intersection / (areas[i] + areas[j] - intersection)
            if overlap >= threshold:
                suppressed[j] = True
    return keep


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("threshold", [0.0, 0.1, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("count", [0, 1, 17, 257])
def test_nms_matches_scalar_selection(dtype, threshold, count):
    rng = np.random.default_rng(45)
    starts = rng.uniform(-20, 80, size=(count, 2))
    boxes = np.column_stack((starts, starts + rng.uniform(0, 40, size=(count, 2)))).astype(dtype)
    scores = rng.integers(1, 5, size=count).astype(dtype) / 4
    before = boxes.copy()
    detector = CenterFace(session=None)
    assert detector.nms(boxes, scores, threshold) == scalar_nms(boxes, scores, threshold)
    np.testing.assert_array_equal(boxes, before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nms_keeps_inclusive_threshold(dtype):
    boxes = np.array([[0, 0, 2, 2], [1, 0, 3, 2], [20, 20, 22, 22]], dtype=dtype)
    scores = np.array([0.9, 0.8, 0.7], dtype=dtype)
    detector = CenterFace(session=None)
    assert detector.nms(boxes, scores, 0.5) == [0, 2]
    assert detector.nms(boxes, scores, np.nextafter(dtype(0.5), dtype(1))) == [0, 1, 2]


def test_nms_nonfinite_coordinates_keep_scalar_behavior():
    boxes = np.array(
        [[0, 0, 2, 2], [np.nan, 0, 2, 2], [0, 0, np.inf, 2], [20, 20, 21, 21]],
        dtype=np.float32,
    )
    detector = CenterFace(session=None)
    with np.errstate(invalid="ignore", divide="ignore"):
        for scores in (np.arange(4), np.arange(4)[::-1]):
            assert detector.nms(boxes, scores, 0.3) == scalar_nms(boxes, scores, 0.3)


def test_decode_retains_matching_boxes_and_landmarks(monkeypatch):
    rng = np.random.default_rng(46)
    heatmap = rng.uniform(0, 1, size=(1, 1, 16, 24)).astype(np.float32)
    scale = rng.uniform(0, 3, size=(1, 2, 16, 24)).astype(np.float32)
    offset = rng.uniform(-0.5, 0.5, size=(1, 2, 16, 24)).astype(np.float32)
    landmarks = rng.uniform(0, 1, size=(1, 10, 16, 24)).astype(np.float32)
    detector = CenterFace(session=None)
    actual = detector.decode(heatmap, scale, offset, landmarks, (64, 96), threshold=0.2)
    monkeypatch.setattr(detector, "nms", scalar_nms)
    expected = detector.decode(heatmap, scale, offset, landmarks, (64, 96), threshold=0.2)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)
