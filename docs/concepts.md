# Concepts behind AssetIQ

A study companion. The first part explains the ideas the code depends on, in the order the project meets them. The second part is a glossary of the technical terms used across the repository, each with a short definition, where it appears in AssetIQ and the primary source it comes from.

## 1. Reproducibility starts with a commit

A number in a report is only evidence if someone else can produce it again. That needs three things pinned down: the code (a Git commit), the environment (the dependencies in `pyproject.toml`) and the data (the archive checksum in `data/README.md`). If any of the three drifts, a result can change without anyone noticing why.

## 2. A proxy benchmark and its boundary

AssetIQ's real question is about scratches and dents seen from a moving camera. MOT17 is about pedestrians. The link between them is the failure mode: when a tracker loses an object and picks it up again under a new identity, a pedestrian becomes two people in the metrics, and a scratch would become two rows in an inspection report. MOT17 can measure that failure precisely because every person carries a ground-truth identity. What it cannot measure is whether a model can see damage at all. Keeping that boundary explicit (D003) is what makes the results honest.

## 3. How MOT17 labels a video

Each training sequence has a `seqinfo.ini` (frame rate, length, image size) and a `gt/gt.txt` with one row per labeled box:

```text
frame, track_id, x, y, width, height, consider, class, visibility
```

Three details cause most bugs:

- Frames are counted from 1, so frame 1 is `img1/000001.jpg`.
- `x` and `y` are the box's top-left corner with a 1-based pixel origin. Image arrays in Python start at 0, so drawing or matching needs a shift of one pixel (`to_xyxy_zero_based`).
- Not every row is scored. Standard evaluation keeps class 1 (pedestrian) with `consider = 1`. Static people, people on bicycles, reflections and occluders are labeled too, but a prediction that lands on them is ignored rather than counted as a mistake.

## 4. Why audit before modeling

Metrics trust the labels completely. A shift of one frame or one pixel would lower every score and look like a weak tracker. The audit checks what should be impossible (missing images, rows outside the sequence, empty frames) and describes what will matter (crowding, person size, visibility). The overlay is the final check: if boxes drawn by our own conversion sit on the people, the coordinate handling is right.

The audit also produced a lesson about occlusion. No scored track in MOT17 skips a frame. Annotators kept drawing boxes while people were hidden and recorded a visibility between 0 and 1 instead. In MOT17-02 the median scored box is 26% visible. A detector will miss most of those, so the data sets a ceiling on recall before any tracker runs. That is why trackers are compared against each other on identical detections, not judged on absolute scores.

## 5. Development and held-out data

Every time a setting is adjusted after looking at a result, the result becomes a little less trustworthy as an estimate of performance on new data. Keeping the held-out sequences untouched until the settings are frozen (D006) is the same discipline as keeping a test set out of model training.

## 6. Tracking by detection

A detector looks at one frame at a time and has no idea that the person in frame 41 is the same person as in frame 40. A tracker supplies that memory. Every frame it does the same three things: predict where each known track should be now, compare those predictions with the new boxes, and decide which box continues which track. Boxes left over start new tracks; tracks left over are kept for a while in case the person reappears.

The four trackers differ only in how they predict and compare. The IoU matcher predicts nothing and compares by overlap with the last box, so a person who moves quickly or is missed for one frame loses their ID. SORT predicts with a Kalman filter, which is why it holds IDs through short gaps. DeepSORT also compares what the crops look like, which should help after longer occlusions if the appearance model is good at telling people apart. ByteTrack keeps the comparison simple but lets weak boxes, the ones a detector half-sees during occlusion, extend an existing track. The deciding step in all four is the same Hungarian assignment used to score the detector.

## 7. Reading the tracking scores

MOTA counts three kinds of error, misses, false positives and identity switches, and divides by the number of true boxes. On MOT17 misses are usually by far the largest term, so MOTA mostly measures the detector. IDF1 instead finds the best one-to-one pairing between predicted and true identities over the whole video and asks how many detections carry the right ID. A tracker that keeps one ID per person for long stretches scores well even if it misses some frames.

For AssetIQ, IDF1 is the closer analogue. A report that lists one scratch twice is wrong in the way IDF1 punishes, while a frame where the scratch was not detected matters little as long as it is found elsewhere. That is why trackers are ranked by IDF1 (D011), and why the count of distinct IDs against real people is reported next to it.

## 8. Why the development winner lost on held-out data

SORT was the best tracker on MOT17-09 and the worst on the held-out mean. Nothing was wrong with the code; the development sequence simply did not contain the problem that decided the held-out ranking. MOT17-09 is filmed from a fixed camera, where people move smoothly across a still background and a constant-velocity Kalman filter predicts them well. Four of the six held-out sequences are filmed while the camera moves. Then every box shifts with the camera, the filter's predictions land in the wrong place, and a tracker that relies on motion alone breaks identities. DeepSORT's appearance cue does not care where the camera points, which is why it won every moving-camera sequence.

This is the reason for holding data out (section 5). Had all seven sequences been used for tuning, the moving-camera weakness would have been tuned around instead of discovered. It is also a direct lesson for AssetIQ: a walk-around video is all camera motion, so the tracker has to be judged on moving-camera footage.

## Glossary

Definitions are written for this project and kept short. Each one names the original paper or the official documentation it is based on; the full references are listed at the end.

| Term | Definition | Where it appears | Source |
| --- | --- | --- | --- |
| Appearance embedding | A fixed-length vector computed from an image crop so that crops of the same object land close together. DeepSORT compares embeddings with cosine distance to re-identify a person after occlusion. | `appearance.py`, DeepSORT | [Wojke et al. 2017] |
| ByteTrack | A tracker that associates confident detections first, then gives tracks that are still unmatched a second chance against low-score detections, instead of discarding those boxes. | Tracker comparison (D004) | [Zhang et al. 2022] |
| Camera motion compensation | Estimating how the whole image moved between two frames, usually from background feature points, and removing that motion before predicting where each track should be. It helps motion-based trackers on footage from a moving camera. | D013, Phase B | [Aharon et al. 2022] |
| CLEAR MOT metrics | The family of tracking scores that includes MOTA and MOTP, built on per-frame matching of predictions to ground truth. | Evaluation | [Bernardin and Stiefelhagen 2008] |
| COCO | A large image dataset with 80 object categories. The YOLO weights used here were trained on it, and class 0 is `person`. | `detection.py` | [Lin et al. 2014] |
| Chi-square gate | A threshold on the Mahalanobis distance taken from the chi-square distribution. With 4 measured values, 9.4877 is the 95% point, so a detection outside it is less than 5% likely under the track's motion prediction. | DeepSORT | [Wojke et al. 2017] |
| Confidence score | The detector's estimate, between 0 and 1, that a box contains an object of the predicted class. A score floor decides which boxes are kept. | Detection cache (D008) | [Redmon et al. 2016] |
| Cosine distance | One minus the cosine of the angle between two vectors. For unit-length appearance vectors it is 0 for identical directions and grows as crops look less alike. | DeepSORT | [Wojke et al. 2017] |
| Data leakage | Information from the evaluation data influencing training or tuning, which makes results look better than they will be on new data. Holding sequences out until settings are frozen prevents it. | Splits (D006) | [Kaufman et al. 2012] |
| DeepSORT | SORT extended with an appearance embedding, a matching cascade that favours recently seen tracks, and Mahalanobis gating on the motion prediction. | Tracker comparison (D004) | [Wojke et al. 2017] |
| Distractor class | A MOT17 label (static person, person on vehicle, reflection, distractor) for objects a detector may reasonably find but that are not scored. Predictions matched to them are ignored, not penalized. | `mot.py`, `detection.py` | [Milan et al. 2016] |
| Faster R-CNN | A two-stage detector: a region proposal network suggests candidate boxes, then a second network classifies and refines each one. Usually more accurate on small objects and slower than one-stage detectors. | Alternative in D007 | [Ren et al. 2015] |
| FP16 (half precision) | Storing weights and activations in 16-bit floating point instead of 32-bit. On modern GPUs it roughly halves memory traffic and speeds up inference, usually with a negligible loss in accuracy. | Optimization (A5) | [Micikevicius et al. 2018] |
| Fragmentation | The number of times a ground-truth trajectory is interrupted, meaning it switches from tracked to untracked and back. | Evaluation | [Li, Huang and Nevatia 2009] |
| Frame stride | Processing only every n-th frame. Stride 2 halves the work per second of video, at the cost of larger motion between processed frames. | Optimization (A5) | Project definition |
| HOTA | Higher Order Tracking Accuracy: a metric that balances detection, association and localization quality in one score, proposed because MOTA overweights detection and IDF1 overweights association. | Mentioned in evaluation | [Luiten et al. 2021] |
| Hungarian algorithm | A method that finds the one-to-one assignment between two sets with the lowest total cost, in polynomial time. Trackers use it to pair predicted track positions with new detections. SciPy's `linear_sum_assignment` solves the same problem with a faster modern variant. | `geometry.match_by_cost` | [Kuhn 1955], [Munkres 1957], [SciPy] |
| ID switch | A frame where the predicted identity assigned to a ground-truth object changes. In an inspection report, the equivalent is one scratch appearing as two findings. | Evaluation, research question | [Bernardin and Stiefelhagen 2008] |
| IDF1 | The F1 score of identity matching: the share of detections assigned to the correct identity over the whole sequence, after the best global mapping between predicted and true identities. It rewards keeping one ID per object for as long as possible. | Primary metric (D011) | [Ristani et al. 2016] |
| ImageNet | A large image classification dataset. The ResNet-18 used for DeepSORT's appearance cue was trained on it, not on person re-identification. | `appearance.py` | [Russakovsky et al. 2015] |
| Intersection over union (IoU) | The area where two boxes overlap divided by the area they cover together. 1 means identical boxes, 0 means no overlap. A detection counts as correct here when its IoU with a labeled box is at least 0.5. | `geometry.iou_matrix` | [Everingham et al. 2010] |
| Kalman filter | A recursive estimator that predicts the next state of a system from a motion model, then corrects the prediction with each new measurement, weighting both by their uncertainty. SORT uses a constant-velocity model of the box. | SORT, DeepSORT, ByteTrack | [Kalman 1960], [Bewley et al. 2016] |
| Letterboxing | Resizing an image to the network's input size while keeping its aspect ratio, and padding the leftover area. `imgsz` sets that size. | `detection.py` | [Ultralytics docs] |
| Mahalanobis distance | A distance that accounts for the uncertainty of an estimate, measured in standard deviations. DeepSORT uses it to reject detections that are implausibly far from a track's predicted position. | DeepSORT | [Wojke et al. 2017] |
| Matching cascade | DeepSORT's order of association: tracks seen most recently are matched first, so a long-lost track with a vague position cannot take a box from a track seen one frame ago. | DeepSORT | [Wojke et al. 2017] |
| MOTA | Multiple Object Tracking Accuracy: one minus the sum of misses, false positives and ID switches, divided by the number of ground-truth boxes. Dominated by detection quality. | Evaluation | [Bernardin and Stiefelhagen 2008] |
| MOTP | Multiple Object Tracking Precision: the average overlap (or distance) between matched predictions and ground truth, a measure of localization only. | Evaluation | [Bernardin and Stiefelhagen 2008] |
| Non-maximum suppression (NMS) | A post-processing step that keeps the highest-scoring box among heavily overlapping boxes and removes the rest, so one object yields one detection. | `detection.py` timing | [Neubeck and Van Gool 2006] |
| Precision and recall | Precision is the share of detections that are correct; recall is the share of labeled objects that were detected. Lowering the score floor raises recall and usually lowers precision. | `detection.detection_quality` | [Everingham et al. 2010] |
| Real-time factor | Processed frames per second divided by the source frame rate. A value of 1 or more means the pipeline keeps pace with live video. A project definition, not a standard metric. | Optimization (A5) | Project definition |
| Re-identification (re-ID) | Recognizing that an object seen now is the same one seen earlier, typically from appearance, after it left the view or was occluded. | DeepSORT, future defect tracking | [Zheng et al. 2016] |
| ResNet | A deep convolutional network built from residual blocks, whose skip connections make very deep networks trainable. ResNet-18 is its smallest standard version. | `appearance.py` | [He et al. 2016] |
| SORT | Simple Online and Realtime Tracking: a Kalman filter per track plus Hungarian matching on IoU, with no appearance model. Designed to be fast enough for real time. | Tracker comparison (D004) | [Bewley et al. 2016] |
| Track confirmation | A new track is held as tentative until it has been matched for a few frames (`min_hits` in SORT, `n_init` in DeepSORT), which keeps one-frame false detections out of the output. | SORT, DeepSORT | [Bewley et al. 2016], [Wojke et al. 2017] |
| Transfer learning | Reusing a model trained on one task as the starting point for another. AssetIQ uses COCO-trained YOLO weights without fine-tuning for the benchmark, and will fine-tune on damage data later. | D007, Phase B | [Yosinski et al. 2014] |
| Visibility | A MOT17 ground-truth value between 0 and 1 giving the fraction of a person that is not occluded. | `mot.py` audit | [Milan et al. 2016] |
| YOLO | You Only Look Once: a family of one-stage detectors that predict boxes and class scores for the whole image in a single network pass. `yolo11n` is the nano model of the Ultralytics YOLO11 release. | `detection.py` (D007) | [Redmon et al. 2016], [Ultralytics docs] |

## References

- [Aharon et al. 2022] N. Aharon, R. Orfaig and B.-Z. Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking," 2022. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
- [Bernardin and Stiefelhagen 2008] K. Bernardin and R. Stiefelhagen, "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics," EURASIP Journal on Image and Video Processing, 2008. [doi:10.1155/2008/246309](https://doi.org/10.1155/2008/246309)
- [Bewley et al. 2016] A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft, "Simple Online and Realtime Tracking," ICIP 2016. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- [Everingham et al. 2010] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn and A. Zisserman, "The PASCAL Visual Object Classes (VOC) Challenge," International Journal of Computer Vision, 88(2), 2010. [doi:10.1007/s11263-009-0275-4](https://doi.org/10.1007/s11263-009-0275-4)
- [He et al. 2016] K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- [Kalman 1960] R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," Journal of Basic Engineering, 82(1), 1960. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
- [Kaufman et al. 2012] S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," ACM Transactions on Knowledge Discovery from Data, 6(4), 2012. [doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
- [Kuhn 1955] H. W. Kuhn, "The Hungarian Method for the Assignment Problem," Naval Research Logistics Quarterly, 2(1-2), 1955. [doi:10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)
- [Li, Huang and Nevatia 2009] Y. Li, C. Huang and R. Nevatia, "Learning to Associate: HybridBoosted Multi-Target Tracker for Crowded Scene," CVPR 2009. [doi:10.1109/CVPR.2009.5206735](https://doi.org/10.1109/CVPR.2009.5206735)
- [Lin et al. 2014] T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
- [Luiten et al. 2021] J. Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking," International Journal of Computer Vision, 129, 2021. [arXiv:2009.07736](https://arxiv.org/abs/2009.07736)
- [Micikevicius et al. 2018] P. Micikevicius et al., "Mixed Precision Training," ICLR 2018. [arXiv:1710.03740](https://arxiv.org/abs/1710.03740)
- [Milan et al. 2016] A. Milan, L. Leal-Taixé, I. Reid, S. Roth and K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking," 2016. [arXiv:1603.00831](https://arxiv.org/abs/1603.00831)
- [Munkres 1957] J. Munkres, "Algorithms for the Assignment and Transportation Problems," Journal of the Society for Industrial and Applied Mathematics, 5(1), 1957. [doi:10.1137/0105003](https://doi.org/10.1137/0105003)
- [Neubeck and Van Gool 2006] A. Neubeck and L. Van Gool, "Efficient Non-Maximum Suppression," ICPR 2006. [doi:10.1109/ICPR.2006.479](https://doi.org/10.1109/ICPR.2006.479)
- [Redmon et al. 2016] J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
- [Ren et al. 2015] S. Ren, K. He, R. Girshick and J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497)
- [Ristani et al. 2016] E. Ristani, F. Solera, R. Zou, R. Cucchiara and C. Tomasi, "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking," ECCV Workshops 2016. [arXiv:1609.01775](https://arxiv.org/abs/1609.01775)
- [Russakovsky et al. 2015] O. Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge," International Journal of Computer Vision, 115, 2015. [arXiv:1409.0575](https://arxiv.org/abs/1409.0575)
- [SciPy] SciPy documentation, `scipy.optimize.linear_sum_assignment`. [docs.scipy.org](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
- [Ultralytics docs] Ultralytics YOLO11 documentation. [docs.ultralytics.com/models/yolo11](https://docs.ultralytics.com/models/yolo11/)
- [Wojke et al. 2017] N. Wojke, A. Bewley and D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric," ICIP 2017. [arXiv:1703.07402](https://arxiv.org/abs/1703.07402)
- [Yosinski et al. 2014] J. Yosinski, J. Clune, Y. Bengio and H. Lipson, "How Transferable Are Features in Deep Neural Networks?," NeurIPS 2014. [arXiv:1411.1792](https://arxiv.org/abs/1411.1792)
- [Zhang et al. 2022] Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," ECCV 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- [Zheng et al. 2016] L. Zheng, Y. Yang and A. G. Hauptmann, "Person Re-identification: Past, Present and Future," 2016. [arXiv:1610.02984](https://arxiv.org/abs/1610.02984)
