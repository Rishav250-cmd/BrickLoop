"""Round 4: fine-tune round3_clean on ds6 (original + lighting/background-augmented frames)
with stronger online photometric augmentation."""
from ultralytics import YOLO
if __name__ == '__main__':
    m = YOLO(r'D:/Downloads/Computer vision 2.0/work/runs/round3_clean/weights/best.pt')
    m.train(data=r'D:/Downloads/Computer vision 2.0/work/ds6/data.yaml', imgsz=1280, epochs=30, batch=8,
            project=r'D:/Downloads/Computer vision 2.0/work/runs', name='round4_robust', exist_ok=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.4, translate=0.15, mosaic=1.0, copy_paste=0.3,
            hsv_h=0.015, hsv_s=0.6, hsv_v=0.6, close_mosaic=5, patience=0, workers=6,
            plots=True, verbose=False, cos_lr=True)
