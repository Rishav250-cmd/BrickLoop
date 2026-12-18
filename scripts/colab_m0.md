# Train M0 on Google Colab

1. Run `python3 scripts/make_holdout_dataset.py` locally.
2. From the BrickLoop project root, create the upload archive:

   ```bash
   zip -r m0_dataset.zip data/m0_dataset
   ```

3. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another CUDA GPU), then run:

   ```python
   from google.colab import files
   uploaded = files.upload()  # choose m0_dataset.zip
   ```

4. Unzip the dataset and install Ultralytics:

   ```bash
   !unzip -q m0_dataset.zip
   !pip install -q ultralytics
   ```

5. Upload `scripts/train_m0.py` from the project and run the training command (the pretrained weights are downloaded by Ultralytics):

   ```bash
   !python scripts/train_m0.py --model yolo11m-seg.pt --data data/m0_dataset/data.yaml --imgsz 1280 --epochs 20 --batch 8 --device 0
   ```

   If GPU memory is insufficient, reduce `--batch` (for example, to `4`). Training saves `best.pt` under `runs/m0/train/weights/`.

6. Download the trained model as `m0.pt`:

   ```python
   from google.colab import files
   files.download("runs/m0/train/weights/best.pt")
   ```

   Rename the downloaded file to `m0.pt` and place it at `data/weights/m0.pt` locally.
