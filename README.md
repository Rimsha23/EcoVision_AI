# EcoVision AI: Smart Waste Detection & Classification

Detects Plastic, Paper, Cardboard, Glass, Metal and Trash in photos using YOLO11n.

## Included trained model
`models/best.pt` is a **third-party** YOLOv8s model, not trained by us.
- Source: https://github.com/RunRiotComeOn/yolov8-based-garbage-classification-app
  (file `models/garbage_yolov8s_v2/weights/best.pt`, MIT license, see `models/MODEL_LICENSE.txt`)
- Trained on: GARBAGE CLASSIFICATION 3 (CC BY 4.0),
  https://universe.roboflow.com/material-identification/garbage-classification-3
- Classes: biodegradable, cardboard, glass, metal, paper, plastic. There is **no general
  trash class**: the app shows biodegradable as Trash.

Credit both sources in your report. Sections 4 and 5 are only needed to train your own model.
`evaluate.py` needs a dataset whose classes and order match the model, so use it after
training your own (or with the GARBAGE CLASSIFICATION 3 download, with its own data.yaml).

## 1. Software
- **Python 3.11 or 3.12** from https://www.python.org/downloads/ (tick **Add Python to PATH**).
- **VS Code** from https://code.visualstudio.com/ with the Python extension.
- Use **VS Code** to run the app. Use **Google Colab** (free GPU) to train if you have no GPU.

## 2. Setup (Windows)
Extract the ZIP, open the `EcoVision_AI` folder in VS Code (File > Open Folder),
then open Terminal > New Terminal and choose **Command Prompt**:

    python -m venv venv
    venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt

In PowerShell, activate with `venv\Scripts\Activate.ps1`. If it is blocked, first run
`Set-ExecutionPolicy -Scope Process RemoteSigned`.

To build the folder by hand instead: `mkdir EcoVision_AI` and copy the files in,
keeping the same subfolders.

## 3. Run the app
    streamlit run app.py

Open http://localhost:8501 and upload a waste photo.
**Trained waste model** is selected by default and works offline. Demo mode downloads
`yolo11n.pt` on first use. Stop with Ctrl+C.

Command line: `python detect.py C:\path\to\photo.jpg` (results go to `outputs/`).

## 4. Dataset
| Item | Details |
|---|---|
| Name | TrashNet: annotated images of trash for object detection (Roboflow Universe, Polygence Project) |
| Link | https://universe.roboflow.com/polygence-project/trashnet-a-set-of-annotated-images-of-trash-that-can-be-used-for-object-detection |
| Classes | cardboard, glass, metal, paper, plastic, trash |
| Size | about 2,965 images in version 5 |
| License | CC BY 4.0 (you must credit the authors in your report) |

Check the license and classes on the page before using it.
**Limitation:** TrashNet-style photos mostly show one item on a plain background,
so the model will be weaker on cluttered real scenes. Adding your own labelled photos helps.

### Download and place it
1. Open the link and sign in to Roboflow (free).
2. Open **Dataset**, pick the latest version, click **Download Dataset**.
3. Choose the **YOLOv11** (or YOLOv8) format and **download zip to computer**.
4. Extract into `dataset/`, replacing `data.yaml`. You should have:

       dataset/data.yaml
       dataset/train/images   dataset/train/labels
       dataset/valid/images   dataset/valid/labels
       dataset/test/images    dataset/test/labels   (if provided)

### data.yaml
`train`, `val`, `test` are image folders; `nc` is the class count; `names` lists classes
in label-number order. **Keep the order from your download.** If paths fail, set them to
`train/images`, `valid/images`, `test/images`. Class names must be the six above
(capital letters do not matter); other names are ignored by the app.
Each label line is: `class x_center y_center width height`, with values from 0 to 1.

## 5. Train
With an NVIDIA GPU, or on CPU (may take many hours):

    python train.py
    python train.py --epochs 15 --imgsz 416 --batch 4

The second command is the lighter CPU option (lower accuracy).
The best model is copied to `models/best.pt`.

### Google Colab (recommended without a GPU)
1. Put the dataset inside your `dataset/` folder, zip the whole project (without `venv`).
2. In https://colab.research.google.com choose Runtime > Change runtime type > **T4 GPU**.
3. Upload the zip in the Files panel as `project.zip`, then run:

       !unzip -q project.zip
       %cd EcoVision_AI
       !pip install -q ultralytics
       !python train.py

4. Download `models/best.pt` and put it in `models/` on your laptop.

## 6. Evaluate and test
    python evaluate.py
    python detect.py dataset\test\images\YOUR_IMAGE.jpg

Restart the app and select **Trained waste model**.

### Sample test procedure
| Test | Expected result |
|---|---|
| Upload a test-set image | Boxes, labels, table, counts and chart appear |
| Set confidence to 0.95 | Fewer or no detections |
| Upload a blank picture | "No waste objects found" message |
| Rename a text file to .jpg and upload | Friendly error message |
| Click the download button | PNG with boxes is saved |

Also record correct, wrong and missed items on 10 of your own photos.

## 7. Common errors
| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python with **Add to PATH**, or use `py` |
| `No module named ...` | Activate venv, then `pip install -r requirements.txt` |
| `streamlit` not recognized | `python -m streamlit run app.py` |
| torch DLL error | Install the latest Microsoft Visual C++ Redistributable (x64) |
| Model download fails | Check internet; download yolo11n.pt from Ultralytics GitHub releases into `models/` |
| Out of memory | `--batch 2 --imgsz 416` |
| Dataset images not found | Check folders and `data.yaml` paths |
| Port in use | `streamlit run app.py --server.port 8502` |

## Running without a GPU
Nothing to change: detection and the app work on CPU. Only training is slow, so use Colab.

## License note
Ultralytics YOLO is AGPL-3.0: fine for coursework, but check the terms for commercial use.
