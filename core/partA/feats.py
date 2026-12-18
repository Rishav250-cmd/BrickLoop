import cv2, numpy as np

# median GT areas (px, at 1620x1080) per class, used for size sanity checks
EXP_AREA = [1600, 1800, 2600, 2280, 5470, 8700, 8285, 6476]


def feats(img_bgr, poly):
    """poly: Nx2 int pixel coords. Shape features are computed on a morphologically
    opened mask (removes thin spurs where a mask bleeds into a neighbour)."""
    m = np.zeros(img_bgr.shape[:2], np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    mo = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    cs, _ = cv2.findContours(mo if mo.any() else m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    L, S = max(w, h), max(min(w, h), 1e-3)
    hull = cv2.contourArea(cv2.convexHull(c))
    me = cv2.erode(m, np.ones((5, 5), np.uint8))
    if (me > 0).sum() < 10:
        me = m
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[me > 0].astype(float)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    colored = sat > 90
    return dict(L=L, S=S, ar=L / S, fill=area / (L * S), solid=area / max(hull, 1), area=area,
                sat=np.median(sat), val=np.median(val),
                hue=np.median(hue[colored]) if colored.mean() > 0.15 else -1,
                colfrac=colored.mean(), dark=(val < 70).mean())


def rule_class(f, mc=None, ms=0.0):
    """Return class id from colour+shape, -1 if undecided, -2 if it looks like a fragment."""
    hue, sat, val, ar, solid, area, L = f['hue'], f['sat'], f['val'], f['ar'], f['solid'], f['area'], f['L']
    if area < 600:
        return -2
    if 95 <= hue <= 125 and sat > 150 and val > 100:
        return 2                                    # blue long friction pin 3L
    if 12 <= hue <= 35 and sat > 85 and val > 110:   # yellow family
        if solid < 0.8:
            return 5 if area > 5000 else -1
        if ar > 5.4 or L > 210:
            return 6
        if ar > 3.3:
            return 7
        return -1
    if val < 110:                                    # black family
        if solid < 0.86:
            return 4 if area > 3800 else -1
        if area > 3800:
            return -1                                # too big for a pin: merged mask
        if mc in (0, 3) and ms > 0.6 and 3.1 < ar < 3.9:
            return mc                                # ambiguous length: trust a confident model
        if ar >= 3.7:
            return 3
        if mc == 3 and ms > 0.6:
            return 3                                 # short-looking but model says 3L: likely occluded
        if ar > 2.0:
            return 0
        return -1
    if sat < 60 and val > 105:                       # light grey
        return 1 if 1.6 < ar < 3.7 and area < 3500 else -1
    return -1
