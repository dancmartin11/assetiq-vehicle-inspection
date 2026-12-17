# AssetIQ Evaluation Report

Every number here was observed on the MSI laptop and is produced by the code at the commit noted under each table. Settings are chosen on MOT17-09 only; the other six sequences are held out (D006).

Hardware and software: Intel Core i7-12700H, 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, Ultralytics 8.4.244.

## 1. Detection

Detector: `yolo11n.pt` (COCO-pretrained, class `person`), input size 640, FP32, score floor 0.1 (D007, D008). Run on 2026-12-16 with `python -m assetiq.detection`.

### 1.1 Precision and recall at IoU 0.5

Frame-level matching against scored pedestrians, with predictions on distractor classes ignored.

| Sequence | Camera | Precision at 0.1 | Recall at 0.1 | Precision at 0.3 | Recall at 0.3 | Precision at 0.5 | Recall at 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-09 (dev) | Static | 0.718 | 0.705 | 0.884 | 0.669 | 0.957 | 0.597 |
| MOT17-02 | Static | 0.638 | 0.333 | 0.915 | 0.226 | 0.975 | 0.178 |
| MOT17-04 | Static | 0.887 | 0.442 | 0.945 | 0.304 | 0.934 | 0.199 |
| MOT17-05 | Moving | 0.656 | 0.676 | 0.826 | 0.624 | 0.902 | 0.566 |
| MOT17-10 | Moving | 0.684 | 0.524 | 0.884 | 0.404 | 0.940 | 0.322 |
| MOT17-11 | Moving | 0.733 | 0.651 | 0.892 | 0.611 | 0.933 | 0.567 |
| MOT17-13 | Moving | 0.704 | 0.423 | 0.921 | 0.277 | 0.959 | 0.182 |

Recall follows the audit closely. The two lowest, MOT17-02 (0.33) and MOT17-13 (0.42), are the sequences with the most occluded people (median visibility 0.26) and the smallest people (median height 84 px), respectively. The two highest, MOT17-09 and MOT17-05, have large, mostly visible people.

### 1.2 Detector runtime

Per-frame wall time includes reading the JPEG, preprocessing, inference and non-maximum suppression, measured after 10 warm-up frames.

| Sequence | Resolution | Source FPS | Inference (ms, mean) | Wall time (ms, mean) | Wall time (ms, median) | Processed FPS (mean) |
| --- | --- | --- | --- | --- | --- | --- |
| MOT17-09 | 1920x1080 | 30 | 12.3 | 30.7 | 27.2 | 32.5 |
| MOT17-02 | 1920x1080 | 30 | 9.7 | 25.2 | 23.3 | 39.7 |
| MOT17-04 | 1920x1080 | 30 | 11.1 | 27.1 | 24.9 | 37.0 |
| MOT17-05 | 640x480 | 14 | 14.9 | 43.6 | 21.1 | 22.9 |
| MOT17-10 | 1920x1080 | 30 | 11.3 | 27.8 | 25.0 | 36.0 |
| MOT17-11 | 1920x1080 | 30 | 10.5 | 25.0 | 23.1 | 40.0 |
| MOT17-13 | 1920x1080 | 25 | 10.6 | 26.9 | 24.2 | 37.2 |

Inference is less than half of the per-frame time; the rest is mostly decoding 1080p JPEGs from disk. MOT17-05's mean is pulled up by a few slow frames (its median is 21 ms), so medians are reported alongside means. On every sequence the detector processes frames faster than they arrive. Whether that still holds with tracking added is measured in the optimization step.
