"""Lighting / background augmentation and preprocessing for the LEGO-part dataset.

Everything here is photometric or background-only: part geometry is never moved,
so the YOLO polygon labels stay valid unchanged.

  lighting(img, rng)            random exposure, gamma, contrast, white balance,
                                uneven illumination, cast shadows, glare, noise,
                                blur and JPEG artefacts
  make_background(h, w, rng, family)
                                procedural backgrounds (TRAIN_FAMILIES are used for
                                training, TEST_FAMILIES are kept for testing only)
  swap_background(img, mask, bg, rng)
                                composite the labelled parts onto a new background
                                with a soft drop shadow
  tint_background(img, mask, rng)
                                recolour everything except the parts (box + floor)
  clahe_norm(img)               preprocessing: CLAHE on the L channel of LAB
"""
import cv2
import numpy as np

TRAIN_FAMILIES = ['wood', 'solid', 'gradient', 'fabric', 'paper', 'mat', 'blotch']
TEST_FAMILIES = ['marble', 'tiles', 'checker', 'speckle']


# ---------------------------------------------------------------- labels / masks
def load_polys(label_path, w, h):
    polys, clss = [], []
    with open(label_path) as f:
        for line in f:
            v = line.split()
            if len(v) < 7:
                continue
            clss.append(int(v[0]))
            p = np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]
            polys.append(p.astype(np.int32))
    return polys, clss


def part_mask(shape, polys, grow=2):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [p], 255)
    if grow:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    return m


# ---------------------------------------------------------------- helpers
def fractal_noise(h, w, rng, base=8, octaves=4, persistence=0.5):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = base * (2 ** o)
        small = rng.random((max(2, int(s * h / w)) + 1, s + 1)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= persistence
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-6)


def rand_color(rng, s=(0.1, 0.9), v=(0.2, 0.95)):
    hsv = np.uint8([[[rng.integers(0, 180), int(255 * rng.uniform(*s)), int(255 * rng.uniform(*v))]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


def lerp(c1, c2, t):
    c1, c2 = np.asarray(c1, np.float32), np.asarray(c2, np.float32)
    if c1.ndim == 1: c1 = c1[None, None, :]
    if c2.ndim == 1: c2 = c2[None, None, :]
    return (c1 * (1 - t[..., None]) + c2 * t[..., None]).astype(np.float32)


# ---------------------------------------------------------------- backgrounds
def make_background(h, w, rng, family):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if family == 'wood':
        a = rng.uniform(0, np.pi)
        u = xx * np.cos(a) + yy * np.sin(a)
        n = fractal_noise(h, w, rng, base=4)
        t = 0.5 + 0.5 * np.sin(u * rng.uniform(0.02, 0.06) + n * rng.uniform(6, 14))
        t = t ** 1.5
        c1 = np.float32([0.25, 0.45, 0.65]) * rng.uniform(0.6, 1.3)   # light brown (BGR)
        c2 = np.float32([0.10, 0.22, 0.38]) * rng.uniform(0.6, 1.3)   # dark brown
        bg = lerp(c1, c2, t)
    elif family == 'solid':
        bg = np.ones((h, w, 3), np.float32) * rand_color(rng)
        bg += (fractal_noise(h, w, rng, base=16)[..., None] - 0.5) * 0.08
    elif family == 'gradient':
        a = rng.uniform(0, 2 * np.pi)
        t = (xx * np.cos(a) + yy * np.sin(a))
        t = (t - t.min()) / (np.ptp(t) + 1e-6)
        bg = lerp(rand_color(rng), rand_color(rng), t)
    elif family == 'fabric':
        p = rng.uniform(4, 10)
        weave = 0.5 + 0.25 * np.sin(xx * 2 * np.pi / p) * np.sin(yy * 2 * np.pi / p)
        weave += 0.2 * fractal_noise(h, w, rng, base=64, octaves=2)
        bg = rand_color(rng)[None, None, :] * (0.7 + 0.5 * weave[..., None])
    elif family == 'paper':
        g = rng.uniform(0.8, 0.98)
        bg = np.ones((h, w, 3), np.float32) * g * np.float32([rng.uniform(0.9, 1), rng.uniform(0.95, 1), 1])
        bg += (rng.random((h, w, 1)).astype(np.float32) - 0.5) * 0.04
        bg *= (0.85 + 0.15 * fractal_noise(h, w, rng, base=2))[..., None]
    elif family == 'mat':
        bg = np.ones((h, w, 3), np.float32) * rand_color(rng, s=(0.3, 0.8), v=(0.25, 0.6))
        step = int(rng.integers(35, 90))
        lines = ((xx.astype(int) % step) < 2) | ((yy.astype(int) % step) < 2)
        bg[lines] = bg[lines] * 0.5 + 0.45
    elif family == 'blotch':
        t = fractal_noise(h, w, rng, base=int(rng.integers(3, 10)))
        t2 = fractal_noise(h, w, rng, base=int(rng.integers(3, 10)))
        bg = lerp(lerp(rand_color(rng), rand_color(rng), t), rand_color(rng), (t2 > 0.6).astype(np.float32) * 0.7)
    # ----- test-only families
    elif family == 'marble':
        n = fractal_noise(h, w, rng, base=3, octaves=5)
        a = rng.uniform(0, np.pi)
        u = xx * np.cos(a) + yy * np.sin(a)
        vein = np.abs(np.sin(u * 0.008 + n * 12)) ** 0.3
        base = np.float32([rng.uniform(0.75, 0.95)] * 3)
        bg = lerp(base * 0.55, base, vein)
    elif family == 'tiles':
        tw, th = int(rng.integers(80, 200)), int(rng.integers(50, 120))
        cols = [rand_color(rng, s=(0.2, 0.7), v=(0.3, 0.8)) for _ in range(4)]
        bg = np.zeros((h, w, 3), np.float32)
        for ty in range(0, h, th):
            off = (ty // th % 2) * tw // 2
            for tx in range(-tw, w, tw):
                bg[ty:ty + th, max(0, tx + off):max(0, tx + off + tw)] = cols[rng.integers(0, 4)]
        mortar = ((yy.astype(int) % th) < 4)
        bg[mortar] = 0.75
        bg += (fractal_noise(h, w, rng, base=32)[..., None] - 0.5) * 0.1
    elif family == 'checker':
        s = int(rng.integers(25, 90))
        c = ((xx // s + yy // s) % 2).astype(np.float32)
        bg = lerp(rand_color(rng), rand_color(rng), c)
    elif family == 'speckle':
        bg = np.ones((h, w, 3), np.float32) * rand_color(rng, v=(0.3, 0.7))
        for _ in range(3):
            dots = rng.random((h, w)) < 0.04
            bg[dots] = rand_color(rng)
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
    else:
        raise ValueError(family)
    return np.clip(bg, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- compositing
def swap_background(img, mask, bg, rng):
    f = img.astype(np.float32) / 255
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (5, 5), 0)[..., None]
    # soft drop shadow of the parts on the new background
    dx, dy = rng.integers(-25, 26, size=2)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    sh = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0])).astype(np.float32) / 255
    k = int(rng.integers(10, 25)) * 2 + 1
    sh = cv2.GaussianBlur(sh, (k, k), 0)[..., None]
    bg = bg * (1 - rng.uniform(0.3, 0.6) * sh)
    out = f * alpha + bg * (1 - alpha)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def tint_background(img, mask, rng):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    bgm = mask == 0
    hsv[..., 0][bgm] = (hsv[..., 0][bgm] + rng.integers(20, 160)) % 180
    hsv[..., 1][bgm] = np.clip(hsv[..., 1][bgm] * rng.uniform(1.5, 4) + rng.uniform(20, 80), 0, 255)
    hsv[..., 2][bgm] = np.clip(hsv[..., 2][bgm] * rng.uniform(0.7, 1.6) + rng.uniform(0, 60), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


# ---------------------------------------------------------------- lighting
def illumination_field(h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.5:                       # linear gradient (light from one side)
        a = rng.uniform(0, 2 * np.pi)
        t = xx * np.cos(a) + yy * np.sin(a)
        t = (t - t.min()) / (np.ptp(t) + 1e-6)
        lo, hi = rng.uniform(0.35, 0.8), rng.uniform(1.0, 1.4)
        return lo + (hi - lo) * t
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)  # spotlight / vignette
    r = rng.uniform(0.3, 0.9) * max(h, w)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    lo, hi = rng.uniform(0.3, 0.75), rng.uniform(1.0, 1.5)
    return lo + (hi - lo) * np.exp(-d ** 2)


def cast_shadows(h, w, rng):
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        n = int(rng.integers(3, 7))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.1, 0.45) * max(h, w)
        pts = np.stack([cx + rad * np.cos(ang) * rng.uniform(0.5, 1.5, n),
                        cy + rad * np.sin(ang) * rng.uniform(0.5, 1.5, n)], 1).astype(np.int32)
        cv2.fillPoly(m, [pts], 1.0)
    k = int(rng.integers(5, 40)) * 2 + 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    return 1 - rng.uniform(0.3, 0.65) * np.clip(m, 0, 1)


def motion_blur(img, rng):
    k = int(rng.integers(7, 21))
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1), (k, k))
    return cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))


def lighting(img, rng, ops=None):
    """Random realistic lighting change. `ops` forces a fixed set (used for test conditions)."""
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255
    if ops is None:
        ops = {k for k, p in [('exposure', .8), ('gamma', .5), ('contrast', .5), ('wb', .6),
                              ('field', .5), ('shadow', .35), ('glare', .2), ('noise', .4),
                              ('blur', .2), ('jpeg', .3), ('clahe', .15)] if rng.random() < p}
    gain = 1.0
    if 'wb' in ops:                                # colour temperature: warm tungsten <-> cool daylight/LED
        t = rng.uniform(-1, 1)
        g = np.float32([1 - 0.25 * t, 1 + rng.uniform(-0.06, 0.06), 1 + 0.25 * t])  # B,G,R
        f = f * g
    if 'exposure' in ops:
        gain = float(np.exp(rng.uniform(np.log(0.3), np.log(1.8))))
        f = f * gain
    if 'contrast' in ops:
        c = rng.uniform(0.55, 1.35)
        f = (f - f.mean()) * c + f.mean()
    if 'field' in ops:
        f = f * illumination_field(h, w, rng)[..., None]
    if 'shadow' in ops:
        f = f * cast_shadows(h, w, rng)[..., None]
    if 'glare' in ops:
        gl = np.zeros((h, w), np.float32)
        cv2.ellipse(gl, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                    (int(rng.uniform(60, 300)), int(rng.uniform(30, 150))), rng.uniform(0, 180), 0, 360, 1.0, -1)
        gl = cv2.GaussianBlur(gl, (151, 151), 0)
        f = f + rng.uniform(0.3, 0.8) * gl[..., None]
    f = np.clip(f, 0, 1)
    if 'gamma' in ops:
        f = f ** rng.uniform(0.6, 1.6)
    if 'noise' in ops:                             # darker images get more sensor noise
        sigma = rng.uniform(0.01, 0.04) / max(gain, 0.4) ** 0.5
        f = f + rng.normal(0, sigma, f.shape).astype(np.float32)
    out = np.clip(f * 255, 0, 255).astype(np.uint8)
    if 'blur' in ops:
        out = motion_blur(out, rng) if rng.random() < 0.5 else cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 2.0))
    if 'jpeg' in ops:
        ok, buf = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 85))])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if 'clahe' in ops:
        out = clahe_norm(out)
    return out


# ---------------------------------------------------------------- preprocessing
def clahe_norm(img, clip=2.0, tiles=8):
    """Lighting normalisation: CLAHE on the L channel of LAB (colours/hue untouched)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
