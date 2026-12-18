"""Build work/ds6 = ds5 + lighting/background-augmented copies of every training frame,
and work/robust/<condition>/ = held-out frames (ds5 val + human test) under fixed
lighting/background conditions that use background families never seen in training.

usage: python build_aug_ds.py [n_variants]
"""
import os, sys, shutil, glob
from multiprocessing import Pool
import zlib
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from light_bg_aug import (load_polys, part_mask, lighting, make_background, swap_background,
                          tint_background, clahe_norm, TRAIN_FAMILIES, TEST_FAMILIES)

ROOT = r'D:/Downloads/Computer vision 2.0/work'
SRC, DST, ROB = f'{ROOT}/ds5', f'{ROOT}/ds6', f'{ROOT}/robust'
NAMES = ['friction_pin_2L', 'frictionless_pin_2L', 'long_friction_pin_3L', 'axle_pin_3L',
         'L_beam_2x4_black', 'L_beam_3x5_yellow', 'beam_1x7_yellow', 'beam_1x5_yellow']


def lbl_of(img_path):
    img_path = img_path.replace('\\', '/')
    return img_path.replace('/images/', '/labels/').replace('\\images\\', '\\labels\\').rsplit('.', 1)[0] + '.txt'


def train_variant(args):
    img_path, k = args
    stem = os.path.splitext(os.path.basename(img_path))[0]
    rng = np.random.default_rng(zlib.crc32(f'{stem}|{k}'.encode()))
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    polys, _ = load_polys(lbl_of(img_path), w, h)
    r = rng.random()
    if r < 0.40:
        mode, out = 'light', lighting(img, rng)
    elif r < 0.85:
        fam = TRAIN_FAMILIES[rng.integers(len(TRAIN_FAMILIES))]
        mode = 'bg-' + fam
        out = swap_background(img, part_mask(img.shape, polys), make_background(h, w, rng, fam), rng)
        if rng.random() < 0.6:
            out = lighting(out, rng)
    else:
        mode = 'tint'
        out = tint_background(img, part_mask(img.shape, polys, grow=4), rng)
        if rng.random() < 0.6:
            out = lighting(out, rng)
    name = f'{stem}_aug{k}'
    cv2.imwrite(f'{DST}/train/images/{name}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(lbl_of(img_path), f'{DST}/train/labels/{name}.txt')
    return mode


# fixed test conditions: (name, function(img, polys, rng))
def c_dark(img, P, rng):      return _gain(img, rng, 0.35, noise=0.03)
def c_bright(img, P, rng):    return _gain(img, rng, 1.9)
def c_warm(img, P, rng):      return _wb(img, [0.70, 0.98, 1.30])
def c_cool(img, P, rng):      return _wb(img, [1.30, 1.02, 0.72])
def c_shadow(img, P, rng):    return lighting(img, rng, ops={'shadow'})
def c_spot(img, P, rng):      return lighting(img, rng, ops={'field'})
def c_blur_noise(img, P, rng): return lighting(img, rng, ops={'blur', 'noise', 'jpeg'})
def c_bg_new(img, P, rng):
    h, w = img.shape[:2]
    fam = TEST_FAMILIES[rng.integers(len(TEST_FAMILIES))]
    return swap_background(img, part_mask(img.shape, P), make_background(h, w, rng, fam), rng)
def c_bg_new_dark(img, P, rng):
    return _gain(c_bg_new(img, P, rng), rng, 0.5, noise=0.02)


def _gain(img, rng, g, noise=0.0):
    f = img.astype(np.float32) / 255 * g
    if noise:
        f += rng.normal(0, noise, f.shape).astype(np.float32)
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def _wb(img, g):
    return np.clip(img.astype(np.float32) * np.float32(g), 0, 255).astype(np.uint8)


CONDS = {'original': lambda i, P, r: i, 'dark': c_dark, 'overexposed': c_bright, 'warm_light': c_warm,
         'cool_light': c_cool, 'hard_shadows': c_shadow, 'spotlight': c_spot, 'blur_noise': c_blur_noise,
         'new_background': c_bg_new, 'new_background_dark': c_bg_new_dark}


def robust_one(args):
    img_path, cond, clahe = args
    stem = os.path.splitext(os.path.basename(img_path))[0]
    rng = np.random.default_rng(zlib.crc32(f'{stem}|{cond}|test'.encode()))
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    P, _ = load_polys(lbl_of(img_path), w, h)
    out = CONDS[cond](img, P, rng)
    if clahe:
        out = clahe_norm(out)
    d = f'{ROB}/{cond}{"_clahe" if clahe else ""}'
    cv2.imwrite(f'{d}/images/{stem}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(lbl_of(img_path), f'{d}/labels/{stem}.txt')


def write_yaml(path, val_dir):
    with open(path, 'w') as f:
        f.write(f"path: {val_dir}\ntrain: images\nval: images\nnc: 8\nnames: {NAMES}\n")


if __name__ == '__main__':
    nvar = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    # ---- ds6
    if os.path.exists(DST):
        shutil.rmtree(DST)
    for s in ['train', 'val', 'test']:
        shutil.copytree(f'{SRC}/{s}', f'{DST}/{s}')
    with open(f'{SRC}/data.yaml') as f:
        y = f.read().replace('ds5', 'ds6')
    open(f'{DST}/data.yaml', 'w').write(y)
    trains = sorted(glob.glob(f'{SRC}/train/images/*.jpg'))
    jobs = [(p, k) for p in trains for k in range(nvar)]
    with Pool(8) as pool:
        modes = pool.map(train_variant, jobs, chunksize=8)
    from collections import Counter
    print('ds6 train variants:', len(jobs), Counter(m.split('-')[0] for m in modes))
    print(Counter(m for m in modes if m.startswith('bg')))
    # ---- robustness test sets
    if os.path.exists(ROB):
        shutil.rmtree(ROB)
    held = sorted(glob.glob(f'{SRC}/val/images/*.jpg')) + sorted(glob.glob(f'{SRC}/test/images/*.jpg'))
    rjobs = []
    for cond in CONDS:
        for clahe in (False, True):
            d = f'{ROB}/{cond}{"_clahe" if clahe else ""}'
            os.makedirs(f'{d}/images'); os.makedirs(f'{d}/labels')
            write_yaml(f'{d}/data.yaml', d)
            rjobs += [(p, cond, clahe) for p in held]
    with Pool(8) as pool:
        pool.map(robust_one, rjobs, chunksize=8)
    print('robust sets:', len(CONDS) * 2, 'conditions x', len(held), 'frames')
