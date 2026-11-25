"""Build the sample input and outputs in samples/ and the README figure in docs/images/."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docscan import scan  # noqa: E402
from docscan.synthetic import make_photo  # noqa: E402


def fit(img: np.ndarray, height: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height), interpolation=cv2.INTER_AREA)


def main() -> None:
    photo, _ = make_photo(seed=3)
    color = scan(photo)
    bw = scan(photo, black_and_white=True)
    (ROOT / "samples").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "samples/input.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(ROOT / "samples/scanned.png"), color.image)
    cv2.imwrite(str(ROOT / "samples/scanned_bw.png"), bw.image)

    h, gap = 520, 16
    panels = [fit(color.detection, h), fit(color.image, h), fit(bw.image, h)]
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) + 1)
    canvas = np.full((h + 2 * gap, width, 3), 255, np.uint8)
    x = gap
    for p in panels:
        canvas[gap:gap + h, x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    (ROOT / "docs/images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ROOT / "docs/images/pipeline.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("samples written")


if __name__ == "__main__":
    main()
