"""Build a YOLO-seg dataset from pseudo-labels.
test  = the 12 human-annotated frames (ezyZip-4), never used for training
val   = last 10% of each video (temporal hold-out, pseudo-labels)
train = every Nth remaining frame (pseudo-labels); video-1 frames 0-39 excluded
        because they are near-duplicates of the human test frames."""
import argparse, glob, os, re, shutil

ROOT = r'D:/Downloads/Computer vision 2.0'
NAMES = ['friction_pin_2L', 'frictionless_pin_2L', 'long_friction_pin_3L', 'axle_pin_3L',
         'L_beam_2x4_black', 'L_beam_3x5_yellow', 'beam_1x7_yellow', 'beam_1x5_yellow']
VIDS = {'ezyZip': 'v1', 'ezyZip-2': 'v2', 'ezyZip-3': 'v3'}

ap = argparse.ArgumentParser()
ap.add_argument('--pseudo', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--every', type=int, default=3)
ap.add_argument('--human', default=None, help='folder with corrected YOLO labels (images/ + labels/, names like v2_0300*)')
ap.add_argument('--repeat', type=int, default=5, help='oversampling factor for human-corrected training frames')
ap.add_argument('--human-test', nargs='*', default=['v1_0600', 'v2_0590', 'v3_0690'])
a = ap.parse_args()

for sp in ['train', 'val', 'test']:
    for k in ['images', 'labels']:
        os.makedirs(f'{a.out}/{sp}/{k}', exist_ok=True)

n = {'train': 0, 'val': 0, 'test': 0}
for folder, tag in VIDS.items():
    files = sorted(glob.glob(f'{ROOT}/{folder}/train/*.jpg'))
    N = len(files)
    for f in files:
        idx = int(re.search(r'mov-(\d+)_jpg', f).group(1))
        if tag == 'v1' and idx < 40:
            continue
        if idx >= int(N * 0.9):
            sp = 'val'
        elif idx % a.every == 0:
            sp = 'train'
        else:
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        name = f'{tag}_{idx:04d}'
        shutil.copy(f, f'{a.out}/{sp}/images/{name}.jpg')
        shutil.copy(f'{a.pseudo}/labels/{stem}.txt', f'{a.out}/{sp}/labels/{name}.txt')
        n[sp] += 1

for f in sorted(glob.glob(f'{ROOT}/ezyZip-4/train/images/*.jpg')):
    idx = int(re.search(r'mov-(\d+)_jpg', f).group(1))
    shutil.copy(f, f'{a.out}/test/images/gt_v1_{idx:04d}.jpg')
    shutil.copy(f.replace('images', 'labels').replace('.jpg', '.txt'), f'{a.out}/test/labels/gt_v1_{idx:04d}.txt')
    n['test'] += 1

if a.human:
    for img in sorted(glob.glob(os.path.join(a.human, '**', '*.jpg'), recursive=True)):
        m = re.match(r'(v\d_\d{4})', os.path.basename(img))
        if not m:
            continue
        key = m.group(1)
        lab = glob.glob(os.path.join(a.human, '**', 'labels', os.path.splitext(os.path.basename(img))[0] + '.txt'), recursive=True)
        if not lab:
            print('no label for', img); continue
        if key in a.human_test:
            shutil.copy(img, f'{a.out}/test/images/human_{key}.jpg')
            shutil.copy(lab[0], f'{a.out}/test/labels/human_{key}.txt'); n['test'] += 1
        else:
            for r in range(a.repeat):
                shutil.copy(img, f'{a.out}/train/images/human_{key}_r{r}.jpg')
                shutil.copy(lab[0], f'{a.out}/train/labels/human_{key}_r{r}.txt'); n['train'] += 1

open(f'{a.out}/data.yaml', 'w').write(
    f"path: {a.out}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 8\nnames: {NAMES}\n")
print(n)
