"""YOLO detection. Run from terminal:  python detect.py photo.jpg"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from utils.image_processing import draw_boxes, read_image
from utils.visualization import category_counts, results_table


def load_model(use_custom: bool):
    if use_custom and not config.CUSTOM_MODEL.exists():
        raise FileNotFoundError("models/best.pt not found. Train the model first.")
    path = config.CUSTOM_MODEL if use_custom else config.PRETRAINED_MODEL
    return YOLO(str(path))


def run_detection(model, image, use_custom: bool, conf: float = 0.25):
    """Return (annotated image, list of detections)."""
    result = model.predict(image, conf=conf, verbose=False)[0]
    by_name = {c.lower(): c for c in config.CATEGORIES}
    by_name["biodegradable"] = "Trash"  # the downloaded model has this class
    mapping = by_name if use_custom else config.DEMO_MAPPING
    detections = []
    for box in result.boxes:
        label = result.names[int(box.cls[0])]
        category = mapping.get(label.lower())
        if category is None:  # not a waste object, so skip it
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        detections.append({
            "Category": category, "Model label": label,
            "Confidence (%)": round(float(box.conf[0]) * 100, 1),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return draw_boxes(image, detections), detections


def main():
    parser = argparse.ArgumentParser(description="Detect waste in one image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--demo", action="store_true", help="force the pre-trained model")
    args = parser.parse_args()
    try:
        image = read_image(args.image.read_bytes())
        use_custom = config.CUSTOM_MODEL.exists() and not args.demo
        annotated, detections = run_detection(
            load_model(use_custom), image, use_custom, args.conf)
    except Exception as error:
        raise SystemExit(f"Error: {error}")

    table = results_table(detections)
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    out = config.OUTPUTS_DIR / f"{args.image.stem}_detected.png"
    cv2.imwrite(str(out), annotated)
    table.to_csv(out.with_suffix(".csv"))
    print("Mode:", "custom waste model" if use_custom else "DEMO (approximate)")
    print(table if len(table) else "No waste objects detected.")
    print(f"Total: {len(table)}\n{category_counts(table).to_string()}\nSaved: {out}")


if __name__ == "__main__":
    main()
