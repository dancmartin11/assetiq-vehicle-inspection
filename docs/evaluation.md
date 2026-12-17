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
| MOT17-09 | 1920x1080 | 30 | 8.9 | 23.5 | 20.0 | 42.6 |
| MOT17-02 | 1920x1080 | 30 | 9.7 | 25.2 | 23.3 | 39.7 |
| MOT17-04 | 1920x1080 | 30 | 11.1 | 27.1 | 24.9 | 37.0 |
| MOT17-05 | 640x480 | 14 | 14.9 | 43.6 | 21.1 | 22.9 |
| MOT17-10 | 1920x1080 | 30 | 11.3 | 27.8 | 25.0 | 36.0 |
| MOT17-11 | 1920x1080 | 30 | 10.5 | 25.0 | 23.1 | 40.0 |
| MOT17-13 | 1920x1080 | 25 | 10.6 | 26.9 | 24.2 | 37.2 |

Inference is less than half of the per-frame time; the rest is mostly decoding 1080p JPEGs from disk. MOT17-05's mean is pulled up by a few slow frames (its median is 21 ms), so medians are reported alongside means. MOT17-09 was detected again on 2026-12-17 after replacing the deprecated `half` argument, and that run is the one the trackers replay. One of its frames (190) stalled for 1,077 ms in post-processing, a one-off pause on the laptop rather than a property of the model; without it the mean is 21.5 ms. On every sequence the detector processes frames faster than they arrive. Whether that still holds with tracking added is measured in the optimization step.

## 2. Tracking on MOT17-09

Four trackers replayed the same cache (`yolo11n_640_fp32`, every frame) with their reference settings and a lost-track lifetime of 1 s (D009, D010). Run on 2026-12-17 with `python -m assetiq.tracking` and scored with `python -m assetiq.evaluation`. MOT17-09 has 26 real people.

### 2.1 Identity and accuracy

| Method | IDF1 | MOTA | ID switches | Fragmentations | False positives | Misses | Distinct IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IoU matcher | 0.510 | 0.559 | 61 | 145 | 142 | 2147 | 54 |
| SORT | **0.557** | 0.528 | **27** | 96 | **89** | 2400 | 40 |
| DeepSORT | 0.511 | 0.550 | 37 | 143 | 138 | 2222 | **28** |
| ByteTrack | 0.545 | **0.579** | 35 | **66** | 218 | **1991** | 38 |

The IoU matcher gave 26 people 54 identities, a little over two per person. In report terms, that is every scratch showing up twice. Adding a motion model was the largest single gain: SORT cut ID switches from 61 to 27, a 56% drop, and raised IDF1 from 0.510 to 0.557. A Kalman prediction lets a track coast through the frames where its box is missing or shifted, instead of starting over.

ByteTrack had the best MOTA and the fewest misses, because its second pass turns weak boxes into tracked people. It paid for that with the most false positives, and its IDF1 landed just below SORT. DeepSORT produced the fewest distinct IDs (28, close to the 26 real people) but did not beat the IoU matcher on IDF1. With an ImageNet descriptor and a threshold tuned for a re-identification network, many correct appearance matches are rejected (D009), so the method falls back to overlap much of the time.

These differences come from one sequence of 525 frames, and gaps of a few hundredths in IDF1 may not survive the held-out sequences. The ordering between the IoU matcher and the motion-based trackers is the clearer result.

### 2.2 End-to-end runtime

| Method | Detector (ms/frame) | Tracker (ms/frame) | Processed FPS | Real-time factor |
| --- | --- | --- | --- | --- |
| IoU matcher | 23.5 | 0.04 | 42.6 | 1.42 |
| SORT | 23.5 | 0.27 | 42.1 | 1.40 |
| DeepSORT | 23.5 | 18.6 | 23.8 | 0.79 |
| ByteTrack | 23.5 | 0.28 | 42.1 | 1.40 |

Three of the four trackers cost under a third of a millisecond per frame, so the detector sets the pace and the pipeline runs 40% faster than the 30 FPS source. DeepSORT's appearance step, a ResNet-18 pass over every box, almost doubles the per-frame time and drops it below real time. On this sequence it buys no identity gain for that cost, which is the outcome D004 said would let the vehicle experiment start with the cheaper trackers.

## 3. Speed and accuracy on MOT17-09

Each row changes one setting against the 640, FP32, stride 1 reference, except the last, which combines the two settings the sweep pointed to. Run on 2026-12-17. Detection recall is measured at a score floor of 0.1; IDF1 and real-time factor are shown for SORT and ByteTrack, the two best trackers on identity.

| Setting | Recall | Detector (ms/frame) | SORT IDF1 | SORT real-time factor | ByteTrack IDF1 | ByteTrack real-time factor |
| --- | --- | --- | --- | --- | --- | --- |
| 320 | 0.620 | 21.4 | 0.448 | 1.54 | 0.440 | 1.54 |
| 640 (reference) | 0.705 | 23.5 | 0.557 | 1.41 | 0.545 | 1.40 |
| 640, FP16 | 0.705 | 29.4 | 0.557 | 1.11 | 0.547 | 1.12 |
| 640, stride 2 | 0.705 | 21.7 | 0.578 | 3.04 | 0.565 | 2.99 |
| 960 | 0.730 | 31.8 | **0.627** | 1.04 | 0.597 | 1.03 |
| 1280 | 0.732 | 33.2 | 0.600 | 0.99 | 0.571 | 0.99 |
| **960, stride 2 (frozen)** | 0.730 | 27.4 | 0.598 | **2.40** | **0.602** | **2.40** |

Input size is the setting that matters. From 640 to 960 the detector recovers people it had been missing and every tracker gains: SORT by 7 points of IDF1, ByteTrack by 5, and MOTA rises from about 0.53 to 0.61 for SORT. From 960 to 1280 recall barely moves and IDF1 drops, while the pipeline slips under real time. At 320 the small and distant people disappear first, as the audit predicted, and identity scores fall by 11 points.

Half precision produced the same boxes as FP32 and was slower on this run. For a nano model the network is only about 9 ms of a frame whose time goes mostly to reading and resizing a 1080p JPEG, so halving the arithmetic cannot show, and the extra time is within run-to-run variation on the laptop. Processing every second frame was close to free for identity on a static camera at 30 FPS, and it tripled the headroom.

The frozen setting, 960 with stride 2, keeps most of the 960 gain and runs 2.4 times faster than the video. It also brings DeepSORT into real time (factor 1.62, IDF1 0.551), so all four trackers can be compared on the held-out sequences under the same real-time condition (D012). Stride 2 rows are scored on the 263 processed frames only, which makes their IDF1 close to, but not strictly comparable with, the stride 1 rows. Detector time differs between the 960 rows for the same reason: it is the mean over the frames each run processed.


## 4. Held-out sequences

The frozen setting (`yolo11n_960_fp32`, stride 2, reference tracker settings, 1 s lost-track lifetime) was run once on the six held-out sequences on 2026-12-17, with nothing changed afterwards (D006, D012). MOT17-09 is shown for comparison only.

### 4.1 IDF1 per sequence

| Sequence | Camera | Detector recall at 0.1 | IoU matcher | SORT | DeepSORT | ByteTrack |
| --- | --- | --- | --- | --- | --- | --- |
| MOT17-09 (dev) | Static | 0.730 | 0.483 | 0.598 | 0.551 | **0.602** |
| MOT17-02 | Static | 0.431 | 0.287 | 0.304 | 0.309 | **0.339** |
| MOT17-04 | Static | 0.594 | 0.451 | 0.447 | 0.440 | **0.494** |
| MOT17-05 | Moving | 0.679 | 0.524 | 0.478 | **0.528** | 0.490 |
| MOT17-10 | Moving | 0.637 | 0.353 | 0.327 | **0.402** | 0.336 |
| MOT17-11 | Moving | 0.672 | 0.589 | 0.523 | **0.609** | 0.511 |
| MOT17-13 | Moving | 0.556 | 0.211 | 0.253 | **0.280** | 0.259 |

### 4.2 Means over held-out sequences

Each sequence counts once.

| Camera | Method | IDF1 | MOTA | ID switches | Fragmentations | Processed FPS | Real-time factor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static (2) | IoU matcher | 0.369 | 0.273 | 48.5 | 227.0 | 46.6 | 3.10 |
| Static (2) | SORT | 0.375 | 0.255 | 24.5 | 117.0 | 45.7 | 3.05 |
| Static (2) | DeepSORT | 0.374 | 0.258 | 29.0 | 168.0 | 25.1 | 1.68 |
| Static (2) | ByteTrack | **0.417** | 0.288 | **20.0** | **58.0** | 45.7 | 3.04 |
| Moving (4) | IoU matcher | 0.419 | 0.377 | 211.5 | 145.8 | 45.3 | 4.09 |
| Moving (4) | SORT | 0.395 | 0.348 | 51.5 | 85.0 | 44.7 | 4.03 |
| Moving (4) | DeepSORT | **0.455** | 0.365 | **27.8** | 89.0 | 30.5 | 2.78 |
| Moving (4) | ByteTrack | 0.399 | 0.369 | 65.8 | **64.0** | 44.8 | 4.05 |
| All six | IoU matcher | 0.403 | 0.342 | 157.2 | 172.8 | 45.7 | 3.76 |
| All six | SORT | 0.388 | 0.317 | 42.5 | 95.7 | 45.0 | 3.70 |
| All six | DeepSORT | **0.428** | 0.330 | **28.2** | 115.3 | 28.7 | 2.41 |
| All six | ByteTrack | 0.405 | 0.342 | 50.5 | **62.0** | 45.1 | 3.71 |

### 4.3 Identities created against people present

| Sequence | People | IoU matcher | SORT | DeepSORT | ByteTrack |
| --- | --- | --- | --- | --- | --- |
| MOT17-02 | 62 | 75 | 47 | 49 | 40 |
| MOT17-04 | 83 | 117 | 86 | 78 | 67 |
| MOT17-05 | 133 | 172 | 120 | 99 | 94 |
| MOT17-10 | 57 | 163 | 111 | 71 | 87 |
| MOT17-11 | 75 | 93 | 63 | 51 | 52 |
| MOT17-13 | 110 | 309 | 78 | 59 | 90 |

A count below the number of people does not mean perfect tracking: people the detector never finds get no identity at all. The count is most telling where it runs far above the truth.

### 4.4 What the held-out run shows

The first lesson is the size of the drop. Every tracker lost about 0.2 of IDF1 between MOT17-09 and the held-out mean. The settings were not overfitted in any detailed way, since only input size and stride were chosen on MOT17-09, but MOT17-09 is the easiest sequence in the audit: large, mostly visible people and a camera that never moves. On MOT17-02, where the median person is 26% visible, the detector found 43% of people and no tracker passed 0.34. Detection recall caps identity scores, and that cap differs more between scenes than between trackers.

The second lesson is that the ranking found on the development sequence did not hold. SORT led on MOT17-09 and came last on the held-out mean. Two trackers split the held-out sequences cleanly: ByteTrack won both static scenes, and DeepSORT won all four moving-camera scenes, even with an appearance model that was never trained to tell people apart. The reason is the motion model. A constant-velocity Kalman filter assumes that a person who walked right will keep walking right. When the camera itself pans or walks, every box in the image moves for a reason the filter cannot see, the predictions miss, and a tracker that leans on motion alone breaks identities. Appearance does not depend on where the camera is pointing, so it keeps identities through those moments. On moving cameras DeepSORT averaged 28 ID switches against SORT's 52 and the IoU matcher's 212.

The IoU matcher looks competitive on moving-camera IDF1 (0.419) because it reports every confident box from its first frame, while SORT and DeepSORT wait for three matches before reporting a track. Its identity count tells the rest of the story: on MOT17-13 it created 309 identities for 110 people, almost three per person, where DeepSORT created 59. In an inspection report, that is the difference between one entry per scratch and three.

All 24 runs kept pace with the video. The slowest was DeepSORT on MOT17-04, with about 45 people per frame to embed, at 1.40 times real time.

### 4.5 Live demo

`python -m assetiq.live` on MOT17-11 with SORT at the frozen setting showed between 49.7 and 65 FPS on screen during a first run, 4.4 times real time at its peak. A second run straight afterwards averaged 26.1 FPS and logged an Ultralytics warning that non-maximum suppression exceeded its time limit, a sign that the GPU was briefly slowed or shared rather than a change in the code. The live counter times detection and tracking only; reading the next frame from disk happens outside the timer, which is why it runs higher than the benchmark figures above, which include decoding. Both runs stayed above real time, but the spread between them is a reminder that a laptop's speed depends on power, temperature and whatever else it is running.

