"""Pure geometry primitives: IoU, head-region extraction, and ROI polygon checks."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

Box = Tuple[float, float, float, float]
Point = Tuple[float, float]


def box_area(box: Box) -> float:
    """Return non-negative area of an (x1, y1, x2, y2) bounding box."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a: Box, b: Box) -> float:
    """Return intersection area of two bounding boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou(a: Box, b: Box) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def containment_ratio(inner: Box, outer: Box) -> float:
    """Fraction of `inner` box area that lies inside `outer`."""
    inner_area = box_area(inner)
    if inner_area <= 0.0:
        return 0.0
    return intersection_area(inner, outer) / inner_area


def head_region_box(person_box: Box, height_fraction: float = 0.35, horizontal_pad: float = 0.08) -> Box:
    """Derive the approximate upper head region from a person bounding box.

    Adds slight horizontal padding to tolerate tilted helmets or rider posture.
    """
    x1, y1, x2, y2 = person_box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    pad_x = width * horizontal_pad
    head_y2 = y1 + height * max(0.1, min(1.0, height_fraction))
    return (x1 - pad_x, y1 - height * 0.06, x2 + pad_x, head_y2)


def box_center(box: Box) -> Point:
    """Return center point (cx, cy) of a bounding box."""
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def box_anchor_bottom(box: Box) -> Point:
    """Return bottom-center ground anchor point of a bounding box."""
    return ((box[0] + box[2]) * 0.5, box[3])


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray-casting point-in-polygon check supporting concave safety zones."""
    n = len(polygon)
    if n < 3:
        return False
    px, py = point
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # Treat points lying strictly on a horizontal/vertical boundary consistently.
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def box_in_zone(
    box: Box,
    polygon_norm: Sequence[Point],
    image_width: int,
    image_height: int,
    anchor: str = "center",
) -> bool:
    """Check whether a pixel-space box lies inside a normalized [0, 1] polygon."""
    if not polygon_norm or len(polygon_norm) < 3:
        return True
    scaled = [(x * image_width, y * image_height) for x, y in polygon_norm]
    if anchor == "bottom":
        pt = box_anchor_bottom(box)
    else:
        pt = box_center(box)
    return point_in_polygon(pt, scaled)


def matching_zones(
    box: Box,
    zones: Iterable[Tuple[str, Sequence[Point], bool]],
    image_width: int,
    image_height: int,
) -> Tuple[bool, List[str]]:
    """Evaluate a box against enabled ROI zones.

    Returns (in_any_zone, matched_zone_names). When no enabled zones exist,
    the full frame is treated as monitored.
    """
    enabled = [(name, pts) for name, pts, is_enabled in zones if is_enabled and len(pts) >= 3]
    if not enabled:
        return True, ["full_frame"]
    matched = [name for name, pts in enabled if box_in_zone(box, pts, image_width, image_height)]
    return bool(matched), matched
