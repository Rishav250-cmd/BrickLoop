"""Propose black parts the model missed: dark blobs inside the (bright) box, with pin/L-beam
size and local contrast, not overlapping existing detections."""
import cv2, numpy as np

def dark_proposals(img, polys, min_area=700, max_area=7000):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    dark = (v < 50).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    covered = np.zeros(v.shape, np.uint8)
    for p in polys:
        cv2.fillPoly(covered, [p.astype(np.int32)], 1)
    covered = cv2.dilate(covered, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (min_area <= a <= max_area):
            continue
        m = (lab == i).astype(np.uint8)
        if (covered[m > 0]).mean() > 0.2:
            continue
        ring = cv2.dilate(m, np.ones((21, 21), np.uint8)) - cv2.dilate(m, np.ones((7, 7), np.uint8))
        rv = v[ring > 0]
        if len(rv) == 0 or np.median(rv) < 70 or (rv < 40).mean() > 0.15:
            continue                      # must be surrounded by the light box floor
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        if len(c) >= 3:
            out.append(c)
    return out


def stacked_L_fix(shape, polys, clss, gap=8):
    """A beam_1x5 (7) whose mask touches an L_beam_3x5 (5) is the hidden arm of a second L-beam."""
    h, w = shape[:2]
    Ls = [p for p, c in zip(polys, clss) if c == 5]
    if not Ls:
        return clss, 0
    mL = np.zeros((h, w), np.uint8)
    for p in Ls:
        cv2.fillPoly(mL, [p.astype(np.int32)], 1)
    mL = cv2.dilate(mL, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    out, n = list(clss), 0
    for i, (p, c) in enumerate(zip(polys, clss)):
        if c != 7:
            continue
        m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [p.astype(np.int32)], 1)
        if (mL[m > 0]).mean() > 0.05:
            out[i] = 5; n += 1
    return out, n


def yellow_proposals(img, polys, min_area=2500):
    """Yellow beams the detector missed: saturated yellow blobs not covered by existing detections."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yel = ((h >= 14) & (h <= 32) & (s > 100) & (v > 90)).astype(np.uint8)
    covered = np.zeros(v.shape, np.uint8)
    for p in polys:
        cv2.fillPoly(covered, [p.astype(np.int32)], 1)
    covered = cv2.dilate(covered, np.ones((7, 7), np.uint8))
    yel[covered > 0] = 0
    yel = cv2.morphologyEx(yel, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    yel = cv2.morphologyEx(yel, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # fill beam holes
    n, lab, st, _ = cv2.connectedComponentsWithStats(yel, 8)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_area:
            continue
        m = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
        if len(c) >= 3:
            out.append(c)
    return out


def isolated_pins(polys, clss, radius=250):
    """Indices of pin detections with no same-class pin within `radius` px (parts are sorted in groups)."""
    cen = [p.reshape(-1, 2).mean(0) for p in polys]
    bad = []
    for i, c in enumerate(clss):
        if c not in (0, 1, 2, 3):
            continue
        same = [j for j, cj in enumerate(clss) if j != i and (cj == c or (c in (0, 3) and cj in (0, 3)))]
        if not same or min(np.linalg.norm(cen[i] - cen[j]) for j in same) > radius:
            bad.append(i)
    return bad


def pin_length_class(img_shape, p, c):
    """Upgrade a black 2L pin to axle_pin_3L when its mask is clearly 3L long (never downgrade: occlusion)."""
    if c != 0:
        return c
    (_, _), (w, h), _ = cv2.minAreaRect(p.astype(np.float32))
    L, S = max(w, h), min(w, h)
    return 3 if (L >= 88 and S < 34) else c
