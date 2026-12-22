"""Class colours (RGB) shared by the dashboard and the live camera worker."""

COLORS = {
    "friction_pin_2L": (35, 35, 35),
    "frictionless_pin_2L": (115, 120, 130),
    "long_friction_pin_3L": (35, 115, 235),
    "axle_pin_3L": (130, 50, 190),
    "L_beam_2x4_black": (20, 20, 20),
    "L_beam_3x5_yellow": (245, 190, 20),
    "beam_1x7_yellow": (245, 150, 25),
    "beam_1x5_yellow": (235, 215, 25),
}
DEFAULT_COLOR = (30, 170, 190)


def color_for(name: str) -> tuple[int, int, int]:
    return COLORS.get(name, DEFAULT_COLOR)
