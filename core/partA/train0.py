import sys
from ultralytics import YOLO
if __name__ == '__main__':
    root = r'D:/Downloads/Computer vision 2.0'
    yaml = f'{root}/work/ds0.yaml'
    open(yaml,'w').write(f"""path: {root}/ezyZip-4
train: train/images
val: train/images
nc: 8
names: ['friction_pin_2L', 'frictionless_pin_2L', 'long_friction_pin_3L', 'axle_pin_3L', 'L_beam_2x4_black', 'L_beam_3x5_yellow', 'beam_1x7_yellow', 'beam_1x5_yellow']
""")
    m = YOLO('yolo11m-seg.pt')
    m.train(data=yaml, imgsz=1280, epochs=200, batch=6, project=f'{root}/work/runs', name='round0', exist_ok=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.5, translate=0.2, mosaic=1.0, copy_paste=0.5,
            hsv_h=0.02, hsv_s=0.6, hsv_v=0.4, close_mosaic=20, patience=0, workers=4, plots=True, verbose=False)
