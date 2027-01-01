"""Image reading, resizing, drawing and saving with OpenCV and NumPy."""
import cv2
import numpy as np

from config import COLORS


def read_image(data: bytes, max_side: int = 1280) -> np.ndarray:
    """Turn file bytes into a BGR image array and shrink very large photos."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError("This file is not a readable JPG or PNG image.")
    scale = max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def draw_boxes(image: np.ndarray, detections: list) -> np.ndarray:
    """Return a copy of the image with a labelled box for every detection."""
    output = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    font_scale = thickness / 4
    for d in detections:
        color = COLORS[d["Category"]]
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        text = f'{d["Category"]} {d["Confidence (%)"]:.0f}%'
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top = max(y1 - h - 8, 0)  # keep the label inside the picture
        cv2.rectangle(output, (x1, top), (x1 + w + 6, top + h + 8), color, -1)
        cv2.putText(output, text, (x1 + 3, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def to_png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not create the output image.")
    return encoded.tobytes()
