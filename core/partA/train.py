import sys
from ultralytics import YOLO
if __name__ == '__main__':
    data, init, name, epochs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    m = YOLO(init)
    m.train(data=data, imgsz=1280, epochs=epochs, batch=8, project=r'D:/Downloads/Computer vision 2.0/work/runs',
            name=name, exist_ok=True, degrees=180, flipud=0.5, fliplr=0.5, scale=0.4, translate=0.15,
            mosaic=1.0, copy_paste=0.3, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, close_mosaic=10,
            patience=0, workers=6, plots=True, verbose=False, cos_lr=True)
