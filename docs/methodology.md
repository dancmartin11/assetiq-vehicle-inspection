# AssetIQ Methodology

This file describes what was actually done and how. Work that is designed but not yet run sits under a "Planned" heading, so a reader can always tell the two apart.

## 1. Reference inspection (planned)

Choose one continuous exterior walk-around of one vehicle, with permission to use the footage for development. A clip with two distinct defects on the same panel and one defect that comes back into view will help us check both missed matches and incorrect merges.

Watch the whole clip once. On the second pass, add one row to `data/local/pilot_findings.csv` for each defect you can verify. Give each finding a local ID and describe its panel and position. Use the clearest view as the representative timestamp, measured in seconds from the start of the clip.

Record later views of the same defect on the original row. Separate multiple timestamps with `|`. If you cannot tell whether a mark is the same defect, record the timestamp and what made the match uncertain in `identity_notes`.

In `data/local/pilot_notes.md`, record the footage source, permission, capture conditions, and any parts of the vehicle you could not assess. Record poor visibility as unknown coverage.

Reopen each representative timestamp to check that it leads back to the right defect. Where two marks are close together, check that the description and footage let you tell them apart.

## 2. Vehicle inspection evaluation (planned)

Run every tracker on the same saved detector predictions. Compare the resulting draft reports by counting duplicate entries, missed defects, false findings, and rows that combine distinct defects. A correct total can hide a duplicate and a miss that cancel out, so each count is reported on its own. Define how each row matches a reference finding before evaluating held-out clips.

Time manual reporting and assisted review on comparable clips. Check the finished reports against the same reference standard. Record the corrections reviewers make so we can see where the draft saves time and where it creates extra work.

## 3. Tracking benchmark on MOT17

### 3.1 Data

MOT17 ships each of its seven training sequences three times, with folder suffixes `-DPM`, `-FRCNN` and `-SDP`. The images and ground truth are identical across the three; only the bundled public detections differ. AssetIQ runs its own detector, so the variant does not affect any result here. We use the `-FRCNN` folders throughout. When sequences are split between development and evaluation, the split is made by base sequence ID, so the same footage can never appear on both sides.

All seven training sequences were extracted and audited on 2026-12-16 with `python -m assetiq.mot`. The audit table and the archive checksum are in the data card ([data/README.md](../data/README.md)). Three findings shape the experiments that follow.

First, occlusion lives in the visibility column, not in missing frames. Every scored track is continuous from its first to its last frame, because MOT17 annotators kept drawing a box while a person was hidden and recorded how much of them was visible. In MOT17-02 the median scored box is only 26% visible. A detector cannot find most of those people, so part of every tracker's misses is set by the data before association starts, and the comparison between trackers is what carries the signal.

Second, frame rates differ: MOT17-05 runs at 14 FPS and MOT17-13 at 25 FPS, the rest at 30. Any setting expressed in frames (how long a lost track survives, for example) must be converted from seconds per sequence, and real-time performance must be judged against each sequence's own frame rate.

Third, scale varies by a factor of four. Median person height ranges from 84 px in MOT17-13 to 359 px in MOT17-11. Small people are where a reduced input size will hurt first, which is the trade-off the optimization step has to measure.

### 3.2 Splits

MOT17-09 is the development sequence: every threshold and setting is chosen on it alone. The other six are held out and are run once, with frozen settings, after development ends (D006). Results are reported per sequence and grouped by static versus moving camera, since a walk-around is filmed by a moving camera.

### 3.3 Detection

`python -m assetiq.detection` runs `yolo11n.pt` (COCO-pretrained, class `person`) on every frame at an input size of 640 and keeps boxes scoring 0.1 or more (D007, D008). YOLO returns 0-based corners; the code adds one pixel to x and y before saving, so cached detections use the same MOT convention as the ground truth. Each run folder holds the boxes, a per-frame timing file, a precision and recall table at score floors 0.1, 0.3 and 0.5, and a `meta.json` with the model, settings and library versions.

Detection quality is measured frame by frame at IoU 0.5 with one-to-one Hungarian matching. Predictions that match a distractor class are removed first, following the MOTChallenge protocol, so a detector is not penalized for finding a static person or a reflection. Timing starts after 10 warm-up frames and covers decoding, preprocessing, inference and non-maximum suppression. Results are in [evaluation.md](evaluation.md).

### 3.4 Tracking

`python -m assetiq.tracking` replays one detection cache through the IoU matcher, SORT, DeepSORT and ByteTrack (D004). Each tracker receives the same boxes, frame by frame, and applies its own score threshold, so the cache's 0.1 floor serves ByteTrack's second pass without changing what the other three see. All four start from their published settings (D009). The lifetime of a lost track is given in seconds and converted to frames from each sequence's frame rate and the processing stride (D010).

DeepSORT also reads the frame, crops every box to 128 x 256 pixels and passes the crops through an ImageNet ResNet-18 to get a 512-value appearance vector per person. That model has never been trained to tell people apart, so DeepSORT's results here are a lower bound on the method.

Each run writes three files under `results/mot17/<sequence>/tracks/<detection run>_s<stride>/<method>/`: `tracks.txt` in the MOTChallenge submission format, `timing.csv` with the time spent in the tracker for every frame, and `run.json` with the settings, frames processed and the detection run used. Tracker time covers the `update()` call only; for DeepSORT that includes cropping and the ResNet forward pass, but not decoding the JPEG, which a live pipeline has already done for the detector.

### 3.5 Evaluation

`python -m assetiq.evaluation` scores every tracker run of a sequence and writes one `metrics.csv`. Matching follows the MOTChallenge protocol: predictions overlapping a distractor are removed, the rest are matched to scored pedestrians at IoU 0.5, and `motmetrics` accumulates the result over all processed frames (D011). IDF1 is the primary metric; MOTA, ID switches, fragmentations, false positives and misses are reported next to it.

Runtime is reported end to end. Detector time per frame comes from the cache, tracker time from the run, and their sum gives the processed frame rate. Multiplying by the stride and dividing by the source frame rate gives the real-time factor; at 1 or more the pipeline keeps pace with live video. Results are in [evaluation.md](evaluation.md).

### 3.6 Optimization

On MOT17-09 only, one setting at a time was changed against the 640, FP32, stride 1 reference: input size (320, 960, 1280), half precision at 640, and processing every second frame. Each detector setting got its own cache, and all four trackers replayed every cache, so each speed setting is reported with its IDF1. The rule fixed in advance was to keep the best IDF1 among settings with a real-time factor of at least 1. Input size 960 met it only narrowly, so the combination of 960 and stride 2 was also run. That combination was frozen (D012). Results are in [evaluation.md](evaluation.md), section 3.

### 3.7 Held-out run

The six held-out sequences were detected once at the frozen setting, replayed through all four trackers with stride 2, and scored with the same evaluation command. `python -m assetiq.summary` stacks the per-sequence metrics of one configuration and averages them over static and over moving cameras, with each sequence counted once. No setting was changed after this run. Results are in [evaluation.md](evaluation.md), section 4.

### 3.8 Video and live demo

`python -m assetiq.visualization` turns a tracker run into an MP4: every processed frame with its track boxes and IDs, plus a status line with the method, frame time and the frame rate measured on that frame. Playback runs at the source frame rate divided by the stride, so the video moves at real speed and shows exactly what the tracker saw.

`python -m assetiq.live` runs the detector and a tracker together on each new frame, from a MOT17 folder or any video file, and shows the result in a window with a smoothed frame rate and real-time factor. Unlike the benchmark, it does not replay cached detections, so the number on screen is the speed of detection plus tracking as a live system would run them. Reading the frame from disk is outside the timer, since a camera delivers frames already decoded.
