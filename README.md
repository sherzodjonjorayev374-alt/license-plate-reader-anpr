<h1 align="center">🚘 License Plate Reader (ANPR)</h1>
<p align="center">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/EasyOCR-OCR-3C873A?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/YOLO-optional-111F68?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">Find and read vehicle number plates in photos and videos — parking, toll and security use cases.</p>

## 🔬 Pipeline
```
frame ─▶ plate localization ─▶ crop ─▶ upscale + denoise ─▶ EasyOCR (A-Z, 0-9) ─▶ text + confidence
            │
            ├─ classic CV: blackhat morphology + Sobel + contour aspect ratio (no training needed)
            └─ YOLO: pass your plate-detector weights with --yolo for higher recall
```

## 🚀 Usage
```bash
pip install -r requirements.txt
python anpr.py car.jpg
python anpr.py parking.mp4 --yolo plate_yolov8.pt
```
Video mode saves unique plates with best confidence to `output/plates.csv`.

> Tip: for Uzbek plates (e.g. `01 A 123 BC`) a YOLO detector fine-tuned on local images gives the best localization.

## 📄 License
MIT © Sherzodjon Jorayev
