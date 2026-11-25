import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docscan import find_document_corners, four_point_transform, order_points, remove_dark_background, scan  # noqa: E402
from docscan.synthetic import make_photo  # noqa: E402


def corner_error(found, true):
    return float(np.max(np.linalg.norm(found - true, axis=1)))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_detects_page_corners(seed):
    photo, true = make_photo(seed=seed)
    found = find_document_corners(photo)
    assert found is not None
    # within 1.5% of the image diagonal
    assert corner_error(found, true) < 0.015 * np.hypot(*photo.shape[:2])


def test_detects_strongly_rotated_page():
    # page turned about 40 degrees, where sorting corners by x alone fails
    c = np.array([600, 800], np.float32)
    angle = np.deg2rad(40)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    half = np.array([[-300, -390], [300, -390], [300, 390], [-300, 390]], np.float32)
    corners = half @ rot.T + c
    photo, true = make_photo(seed=5, corners=corners)
    found = find_document_corners(photo)
    assert found is not None
    assert corner_error(found, order_points(true)) < 25


def test_order_points_handles_rotation():
    # a diamond-like quad: x-sorting would put two top corners on the same side
    pts = np.array([[500, 100], [900, 450], [550, 900], [120, 520]], np.float32)
    tl, tr, br, bl = order_points(pts[[2, 0, 3, 1]])
    assert tuple(tl) == (120, 520) or tuple(tl) == (500, 100)
    assert np.allclose(order_points(order_points(pts)), order_points(pts))


def test_scan_matches_warp_from_true_corners():
    photo, true = make_photo(seed=1)
    result = scan(photo)
    assert result.detected
    expected = four_point_transform(photo, true)
    h, w = result.image.shape[:2]
    eh, ew = expected.shape[:2]
    assert abs(h - eh) / eh < 0.03 and abs(w - ew) / ew < 0.03
    assert h > w  # a portrait page stays portrait


def test_scan_output_is_clean_and_keeps_text():
    photo, _ = make_photo(seed=2)
    out = scan(photo, black_and_white=True).image
    assert set(np.unique(out)) <= {0, 255}
    border = np.concatenate([out[:5].ravel(), out[-5:].ravel(), out[:, :5].ravel(), out[:, -5:].ravel()])
    assert border.mean() > 230            # no dark desk left at the edges
    assert 0.02 < (out == 0).mean() < 0.4  # text is still there


def test_dark_text_inside_page_is_kept():
    img = np.full((200, 200), 240, np.uint8)
    img[:, :20] = 10                      # dark background strip on the border
    img[80:120, 80:120] = 10              # dark block inside the page
    out = remove_dark_background(img)
    assert out[:, :15].min() == 255
    assert out[100, 100] == 10


def test_no_page_falls_back_to_full_image():
    blank = np.full((400, 300, 3), 128, np.uint8)
    result = scan(blank)
    assert not result.detected
    assert result.image.shape[:2] == (400, 300)


def test_handles_grayscale_and_alpha_inputs():
    photo, _ = make_photo(seed=0)
    assert scan(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)).detected
    assert scan(cv2.cvtColor(photo, cv2.COLOR_BGR2BGRA)).detected
