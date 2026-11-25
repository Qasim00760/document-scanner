"""OpenCV document scanner: page detection, perspective correction and cleanup."""

from .core import (
    ScanResult,
    draw_detection,
    enhance,
    find_document_corners,
    four_point_transform,
    order_points,
    remove_dark_background,
    scan,
)

__all__ = [
    "ScanResult",
    "draw_detection",
    "enhance",
    "find_document_corners",
    "four_point_transform",
    "order_points",
    "remove_dark_background",
    "scan",
]
