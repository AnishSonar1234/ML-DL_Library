# Pedestrian Detection & Instance Segmentation (`HumanDetection`)

A PyTorch / TorchVision deep learning notebook for **pedestrian detection and instance segmentation** trained on the **Penn-Fudan Pedestrian Dataset** (`PennFudanPed`), fine-tuning **Mask R-CNN** (alongside explorations of **Faster R-CNN** with ResNet-50 FPN and MobileNetV2 backbones).

## Model Architecture & Details

1. **Primary Fine-Tuned Model — Mask R-CNN (`maskrcnn_resnet50_fpn`)**
   - **Pretrained Base:** `torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")` (COCO-pretrained).
   - **Custom Detection Head:** Replaces `roi_heads.box_predictor` with `FastRCNNPredictor(in_features, num_classes=2)` (`0` = background, `1` = pedestrian).
   - **Custom Segmentation Head:** Replaces `roi_heads.mask_predictor` with `MaskRCNNPredictor(in_features_mask, hidden_layer=256, num_classes=2)` to output pixel-level pedestrian masks.

2. **Additional Architectures Explored in Notebook**
   - **Faster R-CNN ResNet-50 FPN (`fasterrcnn_resnet50_fpn`):** Fine-tuned box predictor for 2 classes (`background`, `pedestrian`).
   - **Custom Backbone Faster R-CNN (`MobileNetV2`):** Uses `mobilenet_v2(weights="DEFAULT").features` (`out_channels = 1280`) paired with a custom `AnchorGenerator` (`sizes=(32, 64, 128, 256, 512)`, `aspect_ratios=(0.5, 1.0, 2.0)`) and `MultiScaleRoIAlign`.

3. **Dataset & Augmentation (`PennFudanDataset`)**
   - Parses `PNGImages/` and color-encoded instance masks from `PedMasks/`.
   - Splits unique mask IDs (excluding background `0`) into per-instance binary masks, derives `XYXY` bounding boxes via `masks_to_boxes`, and wraps targets using `torchvision.tv_tensors` (`Image`, `BoundingBoxes`, `Mask`).
   - **Transforms (`torchvision.transforms.v2`):** `RandomHorizontalFlip(0.5)` during training, `ToDtype(torch.float, scale=True)`, and `ToPureTensor()`.
   - **Split:** All samples except the last 50 indices for training; last 50 images held out for validation (`batch_size=2` train, `batch_size=1` test).

4. **Training & Inference Configuration**
   - **Optimizer:** `SGD(lr=0.005, momentum=0.9, weight_decay=0.0005)`
   - **LR Scheduler:** `StepLR(step_size=15, gamma=0.1)`
   - **Schedule:** `60` epochs using TorchVision's `engine.train_one_epoch` and `evaluate` (COCO evaluator), saving per-epoch checkpoints (`maskrcnn_epoch_<n>.pth`) and final weights (`maskrcnn_pedestrian.pth`).
   - **Inference Visualization:** Filters predictions with `CONFIDENCE_THRESHOLD = 0.5` and `MASK_THRESHOLD = 0.5`, rendering bounding boxes (`draw_bounding_boxes`) and semi-transparent masks (`draw_segmentation_masks`, `alpha=0.4`).

## Folder Structure

```text
HumanDetection/
├── README.md                 # Detailed model, dataset, and training documentation
└── humandetection.ipynb      # Kaggle notebook (dataset, model variants, training, inference)
```

## How to Run

Open [humandetection.ipynb](humandetection.ipynb) in Kaggle or a local PyTorch environment with GPU acceleration, ensure the `PennFudanPed` dataset path is mounted, and run the cells sequentially.
