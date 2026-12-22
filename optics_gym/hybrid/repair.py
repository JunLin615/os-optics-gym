"""Propose a stock replacement from the remaining stack's first-order transfer."""

import math


def replacement(brief, selector, system):
    """Choose a symmetric N-BK7 lens for the fixed detector. Confirm by full trace."""
    obj = brief["object"]
    # Unit height at the first vertex. Air has unit reduced index on this bench.
    slope = 0.0
    if obj["conjugate"] == "finite":
        slope = 1 / (system["input_z_mm"] - obj["points_mm"]["axis"][2])
    (a, b), (c, d) = system["abcd"]
    angle = c + d * slope
    space = brief["image_z_mm"] - system["output_z_mm"]
    gap = min(6.0, space - 5.0)
    if gap < 2:
        return None
    height = a + b * slope + gap * angle
    if abs(height) < 1e-10:
        return None
    q = angle / height
    index, thickness = 1.52, 3.0
    reduced = thickness / index
    distance = space - gap - thickness
    # (1 - distance*p) * (1 + reduced*(q - p)) + distance*(q - p) = 0
    # Use the weak root, rationalized to avoid subtracting nearly equal numbers.
    linear = reduced + distance * (2 + reduced * q)
    constant = 1 + (reduced + distance) * q
    discriminant = linear**2 - 4 * distance * reduced * constant
    if linear <= 0 or discriminant < 0:
        return None
    power = 2 * constant / (linear + math.sqrt(discriminant))
    radius = (index - 1) / power if power else 500.0
    radius = round(math.copysign(min(500, max(15, abs(radius))), radius), 6)
    return selector | {"gap_mm": gap, "thickness_mm": thickness, "glass": "N-BK7",
                       "front_mm": radius, "back_mm": -radius}
