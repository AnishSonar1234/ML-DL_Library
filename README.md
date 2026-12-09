# ML & DL Library

A unified repository for Machine Learning and Deep Learning projects, pretrained/custom model pipelines, training notebooks, and interactive web/desktop inference applications.

## Directory Structure

```text
ML/
├── README.md                  # Repository overview and model summary (this file)
├── .gitignore                 # Root Python, virtual environment, and OS ignore rules
├── ChurnPrediction-main/      # Telco Customer Churn prediction (SMOTEENN + DecisionTree/RandomForest)
│   ├── README.md              # Detailed preprocessing, resampling & model documentation
│   ├── churn.ipynb            # Data cleaning, EDA, tenure binning & one-hot encoding
│   └── model.ipynb            # Model training & evaluation with SMOTEENN
├── Face_Detection/            # Real-time 7-person face detection & recognition (YuNet + SFace)
│   ├── README.md              # Detailed model & pipeline documentation
│   ├── app.py                 # Desktop OpenCV webcam / image recognition app
│   ├── web_app.py             # Flask web application & REST API
│   ├── models/                # ONNX models (YuNet detector & SFace recognizer)
│   ├── faces/                 # Reference face folders (1 folder per person, up to 7)
│   ├── static/ & templates/   # Web frontend (HTML/CSS/JS)
│   ├── requirements.txt       # Python dependencies
│   └── render.yaml            # Render deployment configuration
├── HousePrice/                # Ames Housing tabular regression pipeline
│   ├── README.md              # Detailed cleaning, preprocessing & model documentation
│   └── housepriced.ipynb      # Kaggle notebook (HistGradientBoosting, ExtraTrees, RandomForest)
├── HumanDetection/            # Pedestrian detection & instance segmentation (PennFudanPed)
│   ├── README.md              # Detailed Mask R-CNN / Faster R-CNN fine-tuning documentation
│   └── humandetection.ipynb   # Kaggle notebook (training, evaluation, visualization)
├── ObjectDetection/           # Real-time object detection & instance segmentation (Mask R-CNN)
│   ├── README.md              # Detailed model & architecture documentation
│   ├── app.py                 # Flask web application & REST API
│   ├── live_detect.py         # Multi-threaded OpenCV webcam / video detector
│   ├── templates/             # Web frontend (HTML5 canvas overlay)
│   └── .gitignore             # Ignores venv/, __pycache__/, and *.pth weights
└── Titanic/                   # Titanic survival binary classification
    ├── README.md              # Detailed EDA, feature engineering & model documentation
    └── titanic.ipynb          # Kaggle notebook (LogisticRegression, DecisionTree, RandomForest)
```

## Model Summary

| Project | Task | Model / Architecture | Framework / Format | Entry Points | Details |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ChurnPrediction-main** | Customer Churn Classification (Telco dataset) | **Random Forest** & **Decision Tree** with **SMOTEENN** resampling | scikit-learn, imbalanced-learn (Jupyter) | `churn.ipynb`, `model.ipynb` | [ChurnPrediction-main/README.md](ChurnPrediction-main/README.md) |
| **Face_Detection** | Face Detection & Identity Recognition (up to 7 people) | **YuNet** (`face_detection_yunet_2023mar`) + **SFace** (`face_recognition_sface_2021dec`) with Cosine Similarity | OpenCV Zoo (ONNX) + Flask | `web_app.py`, `app.py` | [Face_Detection/README.md](Face_Detection/README.md) |
| **HousePrice** | Tabular Regression (`SalePrice` prediction) | **HistGradientBoostingRegressor**, **ExtraTreesRegressor**, **RandomForestRegressor** (`ColumnTransformer` pipeline) | scikit-learn (Jupyter) | `housepriced.ipynb` | [HousePrice/README.md](HousePrice/README.md) |
| **HumanDetection** | Pedestrian Detection & Instance Segmentation | **Mask R-CNN ResNet-50 FPN** (fine-tuned) + **Faster R-CNN** (ResNet-50 FPN / MobileNetV2) | PyTorch / TorchVision (Jupyter) | `humandetection.ipynb` | [HumanDetection/README.md](HumanDetection/README.md) |
| **ObjectDetection** | Object Detection & Instance Segmentation (COCO classes) | **Mask R-CNN ResNet-50 FPN v2** (`maskrcnn_resnet50_fpn_v2`) | PyTorch / TorchVision (`.pth`) + Flask | `app.py`, `live_detect.py` | [ObjectDetection/README.md](ObjectDetection/README.md) |
| **Titanic** | Binary Classification (`Survived` prediction) | **Logistic Regression**, **Decision Tree**, **Random Forest** (`StandardScaler` + one-hot encoding) | scikit-learn (Jupyter) | `titanic.ipynb` | [Titanic/README.md](Titanic/README.md) |

## Quick Start

1. Clone the repository:
   ```bash
   git clone https://github.com/AnishSonar1234/ML-DL_Library.git
   cd ML-DL_Library
   ```
2. Navigate to any project folder and follow the setup and run instructions in its `README.md`:
   - [Customer Churn Prediction](ChurnPrediction-main/README.md)
   - [Face Detection & Recognition](Face_Detection/README.md)
   - [Ames Housing Price Prediction](HousePrice/README.md)
   - [Pedestrian Detection & Segmentation](HumanDetection/README.md)
   - [Object Detection & Instance Segmentation](ObjectDetection/README.md)
   - [Titanic Survival Prediction](Titanic/README.md)
