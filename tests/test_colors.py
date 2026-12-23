"""Every class gets its own, clearly different colour on the live view and in the dashboard."""
from itertools import combinations

from core.colors import COLORS, DEFAULT_COLOR, MIN_DISTANCE, color_for

CLASSES = ["friction_pin_2L", "frictionless_pin_2L", "long_friction_pin_3L", "axle_pin_3L",
           "L_beam_2x4_black", "L_beam_3x5_yellow", "beam_1x7_yellow", "beam_1x5_yellow",
           "yellow_cap", "black_gear", "red_cylinder", "yellow_pen", "brown_cylinder"]


def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def test_all_known_classes_have_distinct_colours():
    colours = [color_for(name) for name in CLASSES]
    assert all(c != DEFAULT_COLOR for c in colours)
    for (na, a), (nb, b) in combinations(zip(CLASSES, colours), 2):
        assert _dist(a, b) >= MIN_DISTANCE, (na, nb, a, b)


def test_unknown_classes_get_a_stable_distinct_colour():
    names = ["gear_16t", "blue_axle", "red_bush"]
    first = [color_for(n) for n in names]
    assert first == [color_for(n) for n in names]          # stable across calls
    assert len(set(first)) == len(first)
    for c in first:
        assert c != DEFAULT_COLOR
        assert min(_dist(c, k) for k in COLORS.values()) >= MIN_DISTANCE / 2
