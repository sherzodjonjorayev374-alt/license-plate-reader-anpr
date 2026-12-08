"""Automatic Number Plate Recognition.

Localization: classic OpenCV (blackhat + edges + contour geometry) or, optionally,
a YOLO model trained on license plates (--yolo weights.pt).
Recognition: EasyOCR restricted to A-Z / 0-9.
"""
import argparse, os, re

import cv2
import easyocr
import numpy as np

ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def find_plates_cv(img, max_n=3):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect)
    grad = cv2.convertScaleAbs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1))
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, rect)
    th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    th = cv2.dilate(cv2.erode(th, None, iterations=2), None, iterations=2)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:15]:
        x, y, w, h = cv2.boundingRect(c)
        if 2.0 <= w / float(h) <= 6.0 and w * h > 0.001 * img.shape[0] * img.shape[1]:
            boxes.append((x, y, x + w, y + h))
        if len(boxes) == max_n:
            break
    return boxes


def find_plates_yolo(model, img, conf=0.4):
    r = model.predict(img, conf=conf, verbose=False)[0]
    return [tuple(map(int, b)) for b in r.boxes.xyxy.tolist()]


def read_plate(reader, crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    res = reader.readtext(gray, allowlist=ALLOW, detail=1)
    if not res:
        return "", 0.0
    text = re.sub(r"[^A-Z0-9]", "", "".join(r[1] for r in res).upper())
    return text, float(np.mean([r[2] for r in res]))


def process(img, reader, yolo=None):
    boxes = find_plates_yolo(yolo, img) if yolo else find_plates_cv(img)
    results = []
    for x1, y1, x2, y2 in boxes:
        text, conf = read_plate(reader, img[y1:y2, x1:x2])
        if len(text) >= 4:
            results.append((text, conf, (x1, y1, x2, y2)))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, text, (x1, y1 - 8), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 0), 2)
    return img, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="image or video path")
    ap.add_argument("--yolo", help="optional YOLO plate-detector weights")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=False)
    yolo = None
    if a.yolo:
        from ultralytics import YOLO
        yolo = YOLO(a.yolo)

    if a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        img, res = process(cv2.imread(a.source), reader, yolo)
        cv2.imwrite(os.path.join(a.out, os.path.basename(a.source)), img)
        for t, c, _ in res:
            print(f"{t}  ({c:.2f})")
        return

    cap, seen, f = cv2.VideoCapture(a.source), {}, 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        if f % 5:  # OCR every 5th frame for speed
            continue
        frame, res = process(frame, reader, yolo)
        for t, c, _ in res:
            if c > seen.get(t, 0):
                seen[t] = c
        cv2.imshow("ANPR", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    with open(os.path.join(a.out, "plates.csv"), "w") as fh:
        fh.write("plate,confidence\n" + "".join(f"{t},{c:.3f}\n" for t, c in sorted(seen.items())))
    print(seen)


if __name__ == "__main__":
    main()
