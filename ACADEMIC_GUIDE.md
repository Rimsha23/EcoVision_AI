# Academic explanation

**Note on our model:** the included `models/best.pt` is a third-party YOLOv8s model already
fine-tuned on a waste dataset (see README). YOLO11n is used for demo mode and for training
your own. If asked, say clearly that we did not train the included model.

**Object detection** finds *what* objects are in an image and *where* they are, giving a box,
a class and a confidence for each. Classification gives only a label for the whole image.

**YOLO** ("You Only Look Once") is a family of detectors that predicts all boxes and classes
in one pass of a neural network, so it is fast. We use YOLO11n, the small "nano" version.

**Pre-trained model:** a model that already learned from a large dataset. Ours learned 80
everyday classes from COCO.

**Fine-tuning:** continuing training on our own data, so learned features (edges, shapes,
textures) are reused to recognise waste. It needs less data and time than starting from zero.

**Dataset:** images plus labels (boxes and classes). The model learns from the training set,
is tuned using the validation set and is finally judged on the unseen test set.

**Libraries**
- Ultralytics: loads, trains, evaluates and runs YOLO (it uses PyTorch underneath).
- OpenCV: decodes, resizes, draws on and encodes images.
- NumPy: stores image pixels and uploaded bytes as arrays.
- Pandas: results table and category counts.
- Matplotlib: distribution bar chart.
- Streamlit: web dashboard.

**How the system works**
1. The user uploads an image.
2. OpenCV and NumPy turn it into a pixel array (BGR order) and resize large photos.
3. YOLO resizes it for the network and predicts boxes, classes and confidences.
4. Low-confidence boxes are removed, and overlapping duplicates are filtered out.
5. Classes are matched to our six categories.
6. OpenCV draws boxes; Pandas builds the table and counts; Matplotlib draws the chart.
7. Streamlit shows everything and offers the download.

**Evaluating performance**
- IoU: overlap between predicted and true box, divided by their combined area.
- Precision: TP / (TP + FP), the share of detections that are right.
- Recall: TP / (TP + FN), the share of real objects found.
- mAP50: average precision over classes at IoU 0.5.
- mAP50-95: the same, averaged over IoU 0.5 to 0.95 (stricter).
- Confusion matrix: shows which classes get mixed up (saved by evaluate.py).

# 15 likely questions

1. **Why detection, not classification?** One photo can contain several items; we need each one's position and class.
2. **Why YOLO?** It is fast, accurate enough and easy to train.
3. **Which model sizes are used?** The included model is YOLOv8s (small); for our own training we use YOLO11n (nano), which is lighter.
4. **What is a confidence score?** The model's certainty in a detection; it is not a guarantee of correctness.
5. **What is a bounding box?** A rectangle around an object, given by its corner coordinates.
6. **What is the confidence threshold?** The minimum score needed to keep a detection.
7. **What is non-maximum suppression?** Removing duplicate overlapping boxes and keeping the strongest.
8. **What is an epoch?** One full pass through the training images.
9. **What is batch size?** The number of images processed before the weights are updated.
10. **What is overfitting?** Doing well on training images but poorly on new ones.
11. **How do you reduce overfitting?** More varied data, augmentation and early stopping (patience=15).
12. **What is transfer learning?** Reusing knowledge from one task for another; fine-tuning is one way.
13. **Why can demo mode be wrong?** COCO classes name objects, not materials.
14. **What are the limitations?** Glass and clear plastic look alike; clutter, poor light and unfamiliar items cause errors.
15. **How would you improve it?** More real-world labelled images, a larger model and video or camera support.

*Report your own measured precision, recall and mAP. Do not quote numbers you did not get.*
