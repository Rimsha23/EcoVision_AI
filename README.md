# EcoVision AI: Smart Waste Detection & Classification System

## Group 8 Members (BSAI, 3rd Semester)

| Name | Roll No. |
|---|---|
| Alishba Malik (Group Leader) | F25BARIN1M01128 |
| Zainab Khalid | F25BARIN1M01030 |
| Syeda Khadija Khurram Bukhari | F25BARIN1M01447 |
| Areeba Arshad | F25BARIN1M01438 |

## About the Project
EcoVision AI is an object detection system that finds waste items in a photo, shows where
each one is and names its type. A photo with several items can give several detections.
The aim is to show how AI can support waste sorting and recycling.

## What It Does
- Accepts JPG, JPEG and PNG images through a web dashboard.
- Detects waste and draws a bounding box around each detected item.
- Shows the category and confidence score of every detection.
- Counts the total objects and the objects in each category.
- Presents the results in a table and a bar chart.
- Lets the user set the minimum confidence level.
- Lets the user download the annotated image.
- Shows friendly messages when a file cannot be read or nothing is found.

## Waste Categories
Plastic, Paper, Cardboard, Glass, Metal and Trash.

With the included model, **Trash means biodegradable waste only**, such as food scraps.

## Technologies Used
| Technology | Purpose |
|---|---|
| Python | Programming language |
| Ultralytics YOLO | Object detection, training and evaluation |
| OpenCV | Reading, resizing and drawing on images |
| NumPy | Handling image data as arrays |
| Pandas | Results table and category counts |
| Matplotlib | Category distribution chart |
| Streamlit | Web dashboard |

## How It Works
1. The user uploads an image.
2. OpenCV and NumPy prepare it for processing.
3. The YOLO model predicts boxes, categories and confidence scores.
4. Weak and duplicate detections are removed.
5. The dashboard shows the marked image, counts, table and chart.

## AI Model
The system uses a **pre-trained third-party YOLOv8s model**. Our group did not train it.

- **Model source:** [yolov8-based-garbage-classification-app](https://github.com/RunRiotComeOn/yolov8-based-garbage-classification-app) (MIT License)
- **Training dataset:** [GARBAGE CLASSIFICATION 3](https://universe.roboflow.com/material-identification/garbage-classification-3) (CC BY 4.0)
- **Model classes:** biodegradable, cardboard, glass, metal, paper, plastic

The project also has a demo mode using a general YOLO11n model, which makes rough guesses
from everyday objects, and a script for training a custom model.

## Performance
The model author reports these test results:

| Metric | Value |
|---|---|
| Precision | 0.57 |
| Recall | 0.47 |
| mAP50 | 0.48 |
| mAP50-95 | 0.35 |

## Limitations
- Cardboard and glass scored low in the author's test (mAP50 of 0.11 and 0.19).
- There is no general trash class, so items such as mixed wrappers may be missed or mislabelled.
- Cluttered backgrounds, poor lighting and unfamiliar objects can cause errors.

## Future Improvements
- Train our own model with more real-world images and a true Trash class.
- Improve cardboard and glass detection.
- Add live camera and video detection.
