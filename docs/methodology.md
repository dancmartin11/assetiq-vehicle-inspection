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

The first sequence extracted is `MOT17-09-FRCNN`, stored under `data/raw/mot17/MOT17/train/`. Its audit is the next step.

### 3.2 Planned comparison

Detect once per detector configuration and cache the boxes. Run the IoU matcher, SORT, DeepSORT and ByteTrack on that cache (D004). Record IDF1, ID switches and MOTA alongside the sequence IDs and tracker settings.

### 3.3 Planned runtime measurement

Measure decode, detection and tracking time separately, after a warm-up, on the MSI laptop (Intel i7-12700H, 16 GB RAM, NVIDIA RTX 3060 Laptop GPU with 6 GB). Report the processing rate in frames per second next to the source frame rate, so it is clear whether the pipeline keeps pace with live video. Each speed setting is reported together with its effect on IDF1.
