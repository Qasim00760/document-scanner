"""Scan a photo of a document from the command line.

    python scripts/scan_image.py photo.jpg -o scanned.png [--bw] [--detection outline.png]
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docscan import scan  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("scanned.png"))
    parser.add_argument("--bw", action="store_true", help="black and white output")
    parser.add_argument("--detection", type=Path, help="also save the image with the detected outline")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read {args.image}", file=sys.stderr)
        return 1
    result = scan(image, black_and_white=args.bw)
    cv2.imwrite(str(args.output), result.image)
    if args.detection:
        cv2.imwrite(str(args.detection), result.detection)
    status = "page detected" if result.detected else "no page outline found, enhanced the full image"
    print(f"{status}; saved {args.output} ({result.image.shape[1]}x{result.image.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
