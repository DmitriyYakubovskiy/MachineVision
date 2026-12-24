# KolobanovEye

## Статьи об используемых методах

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi (2016). [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640). [PDF](01_YOLO.pdf)
2. S. Ren, K. He, R. Girshick, J. Sun (2015). [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497). [PDF](02_Faster_RCNN.pdf)
3. T.-Y. Lin et al. (2017). [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144). [PDF](03_FPN.pdf)
4. A. Howard et al. (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). [PDF](04_MobileNetV3.pdf)
5. R. Khanam, M. Hussain (2024). [YOLOv11: An Overview of the Key Architectural Enhancements](https://arxiv.org/abs/2410.17725). [PDF](05_YOLO11_Review.pdf)
6. K. He, G. Gkioxari, P. Dollár, R. Girshick (2017). [Mask R-CNN](https://arxiv.org/abs/1703.06870). [PDF](06_Mask_RCNN_RoIAlign.pdf)

Статья 1 описывает исходный принцип YOLO. Статья 5 содержит независимый обзор YOLO11. В статье 6 описана операция RoIAlign, которую использует вторая модель. Маски объектов в этом проекте не строятся.

## Реализации

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [TorchVision Faster R-CNN MobileNetV3 Large 320 FPN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html)
