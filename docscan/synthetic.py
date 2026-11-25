"""Generate a realistic test photo of a document: a printed page photographed
at an angle on a dark desk, with uneven lighting and sensor noise.

Used by the tests and to build the sample images in ``samples/``. Because the
true page corners are known, detection accuracy can be measured exactly.
"""

from __future__ import annotations

import cv2
import numpy as np

PAGE_W, PAGE_H = 850, 1100   # US Letter at 100 dpi


def make_page(seed: int = 0) -> np.ndarray:
    """A white page with a heading, paragraphs, a table and a bold block."""
    rng = np.random.default_rng(seed)
    page = np.full((PAGE_H, PAGE_W, 3), 250, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "QUARTERLY REPORT", (70, 120), font, 1.6, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.line(page, (70, 145), (780, 145), (40, 40, 40), 2)
    y = 200
    words = ["revenue", "growth", "region", "customer", "margin", "target", "forecast", "review"]
    for _ in range(9):
        line = " ".join(rng.choice(words, size=6))
        cv2.putText(page, line.capitalize(), (70, y), font, 0.8, (35, 35, 35), 2, cv2.LINE_AA)
        y += 42
    top = y + 20
    for r in range(5):
        for c in range(4):
            x0, y0 = 70 + c * 177, top + r * 50
            cv2.rectangle(page, (x0, y0), (x0 + 177, y0 + 50), (60, 60, 60), 2)
            cv2.putText(page, f"{rng.integers(10, 99)}.{rng.integers(0, 9)}", (x0 + 40, y0 + 34),
                        font, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.rectangle(page, (70, PAGE_H - 170), (420, PAGE_H - 80), (15, 15, 15), -1)
    cv2.putText(page, "APPROVED", (100, PAGE_H - 108), font, 1.4, (250, 250, 250), 4, cv2.LINE_AA)
    return page


def make_photo(
    seed: int = 0,
    size: tuple[int, int] = (1600, 1200),
    corners: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (photo, true_corners). Corners are ordered tl, tr, br, bl in photo pixels."""
    rng = np.random.default_rng(seed)
    h, w = size
    if corners is None:
        corners = np.array([[330, 180], [905, 260], [1010, 1390], [215, 1430]], np.float32)
    corners = np.asarray(corners, np.float32)

    # dark wooden desk: a brown base with soft horizontal grain
    desk = np.zeros((h, w, 3), np.float32)
    desk[:] = (30, 42, 58)
    grain = cv2.GaussianBlur(rng.normal(0, 18, (h, 1)).astype(np.float32), (1, 31), 0)
    desk += grain[:, :, None].repeat(w, axis=1)

    page = make_page(seed).astype(np.float32)
    src = np.array([[0, 0], [PAGE_W - 1, 0], [PAGE_W - 1, PAGE_H - 1], [0, PAGE_H - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(page, m, (w, h))
    mask = cv2.warpPerspective(np.ones((PAGE_H, PAGE_W), np.float32), m, (w, h))[:, :, None]
    photo = desk * (1 - mask) + warped * mask

    # uneven light from the top-left, then sensor noise
    yy, xx = np.mgrid[0:h, 0:w]
    light = 1.05 - 0.35 * ((xx / w) * 0.5 + (yy / h) * 0.5)
    photo = photo * light[:, :, None] + rng.normal(0, 4, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), corners
