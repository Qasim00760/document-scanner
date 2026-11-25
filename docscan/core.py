"""Document scanning pipeline built on OpenCV.

The steps mirror the browser app in ``web/index.html``:

1. Find the page outline (grayscale, blur, Canny, dilate, largest 4-point contour).
2. Warp the page to a flat, top-down rectangle (four-point perspective transform).
3. Replace the dark background that touches the image border with white.
4. Enhance contrast with CLAHE and remove noise with a bilateral filter,
   optionally converting to black and white with Otsu thresholding.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DETECT_HEIGHT = 500          # images are resized to this height for contour search
MIN_PAGE_FRACTION = 0.05     # a page must cover at least 5% of the image
EDGE_TRIM = 0.008           # fraction of the page cut from each edge after warping
DARK_THRESHOLD = 50          # gray level below which a border-connected pixel is background


@dataclass
class ScanResult:
    """Output of :func:`scan`."""

    image: np.ndarray                 # the cleaned, flattened page
    corners: np.ndarray | None        # 4x2 float32 (tl, tr, br, bl) in input pixels, or None
    detection: np.ndarray             # input image with the detected outline drawn on it

    @property
    def detected(self) -> bool:
        return self.corners is not None


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return the four points ordered top-left, top-right, bottom-right, bottom-left.

    Uses the sum and difference of the coordinates, which stays correct when the
    page is strongly rotated (sorting by x alone does not).
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()      # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def find_document_corners(image: np.ndarray) -> np.ndarray | None:
    """Locate the page outline. Returns ordered corners in input pixels, or None."""
    gray = _to_gray(image)
    h, w = gray.shape
    ratio = h / DETECT_HEIGHT if h > DETECT_HEIGHT else 1.0
    small = cv2.resize(gray, (round(w / ratio), round(h / ratio))) if ratio > 1 else gray

    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = small.shape[0] * small.shape[1] * MIN_PAGE_FRACTION
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(cnt) < min_area:
            break
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2) * ratio)
    return None


def four_point_transform(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp the quadrilateral ``corners`` to a flat rectangle."""
    tl, tr, br, bl = order_points(corners)
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)


def remove_dark_background(image: np.ndarray) -> np.ndarray:
    """Turn dark regions connected to the image border white.

    Only regions that touch the border count as background, so dark text and
    figures inside the page are kept.
    """
    gray = _to_gray(image)
    dark = (gray < DARK_THRESHOLD).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=8)
    if n <= 1:
        return image.copy()
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    mask = np.isin(labels, border)
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    out = image.copy()
    out[mask] = 255
    return out


def enhance(image: np.ndarray, black_and_white: bool = False) -> np.ndarray:
    """CLAHE contrast boost plus bilateral denoise; optional Otsu black and white."""
    gray = _to_gray(image)
    boosted = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    clean = cv2.bilateralFilter(boosted, 9, 75, 75)
    if black_and_white:
        _, clean = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return clean


def draw_detection(image: np.ndarray, corners: np.ndarray | None) -> np.ndarray:
    """Draw the detected outline and corner points on a copy of the image."""
    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if corners is not None:
        thickness = max(2, round(max(vis.shape[:2]) / 250))
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (80, 220, 0), thickness)
        for x, y in corners.astype(int):
            cv2.circle(vis, (int(x), int(y)), thickness * 3, (92, 72, 192), -1)
    return vis


def scan(image: np.ndarray, black_and_white: bool = False) -> ScanResult:
    """Run the full pipeline on a BGR (or grayscale) image."""
    corners = find_document_corners(image)
    if corners is not None:
        page = four_point_transform(image, corners)
        trim = max(1, round(EDGE_TRIM * min(page.shape[:2])))   # drop the thin strip of desk at the edges
        page = page[trim:-trim, trim:-trim]
    else:
        page = image.copy()
    page = remove_dark_background(page)
    return ScanResult(
        image=enhance(page, black_and_white),
        corners=corners,
        detection=draw_detection(image, corners),
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
