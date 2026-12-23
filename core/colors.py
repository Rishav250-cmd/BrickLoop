"""Class colours (RGB) shared by the dashboard and the live camera worker.

Every class has its own colour, at least MIN_DISTANCE apart (RGB) from every other listed class. Classes taught
later (not listed) get a stable colour from their name, chosen away from the listed ones.
"""

import colorsys
import zlib

COLORS = {
    "friction_pin_2L": (35, 35, 35),          # black
    "frictionless_pin_2L": (115, 120, 130),   # grey
    "long_friction_pin_3L": (35, 115, 235),   # blue
    "axle_pin_3L": (130, 50, 190),            # purple
    "L_beam_2x4_black": (0, 95, 95),          # dark teal (was black, same as friction_pin_2L)
    "L_beam_3x5_yellow": (245, 190, 20),      # gold
    "beam_1x7_yellow": (255, 115, 0),         # orange
    "beam_1x5_yellow": (250, 240, 110),       # light yellow
    # live classes (round live_gear1)
    "yellow_cap": (130, 220, 40),             # lime
    "black_gear": (230, 60, 160),             # magenta
    "red_cylinder": (215, 25, 35),            # red
    "yellow_pen": (0, 210, 230),              # cyan
    "brown_cylinder": (150, 90, 45),          # brown
}
DEFAULT_COLOR = (30, 170, 190)
MIN_DISTANCE = 60


def _distance(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _generated(name: str) -> tuple[int, int, int]:
    """Stable colour for a class not in COLORS: hue from a hash of the name, the first of 48 hues / 2 brightness
    levels (searched from there) that is MIN_DISTANCE away from every listed colour."""
    start = zlib.crc32(name.encode("utf-8"))
    candidates = []
    for k in range(96):
        i = (start + k * 29) % 96
        h, v = (i % 48) / 48, (0.95, 0.65)[i // 48]
        rgb = tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, 0.85, v))
        candidates.append(rgb)
        if all(_distance(rgb, c) >= MIN_DISTANCE for c in COLORS.values()):
            return rgb
    return candidates[0]


_CACHE: dict[str, tuple[int, int, int]] = {}


def color_for(name: str) -> tuple[int, int, int]:
    if name in COLORS:
        return COLORS[name]
    if not name:
        return DEFAULT_COLOR
    if name not in _CACHE:
        _CACHE[name] = _generated(str(name))
    return _CACHE[name]
