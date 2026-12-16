# AssetIQ Methodology

## 1. Reference inspection

Choose one continuous exterior walk-around of one vehicle, with permission to use the footage for development. A clip with two distinct defects on the same panel and one defect that comes back into view will help us check both missed matches and incorrect merges.

Watch the whole clip once. On the second pass, add one row to `data/local/pilot_findings.csv` for each defect you can verify. Give each finding a local ID and describe its panel and position. Use the clearest view as the representative timestamp, measured in seconds from the start of the clip.

Record later views of the same defect on the original row. Separate multiple timestamps with `|`. If you cannot tell whether a mark is the same defect, record the timestamp and what made the match uncertain in `identity_notes`.

In `data/local/pilot_notes.md`, record the footage source, permission, capture conditions, and any parts of the vehicle you could not assess. Record poor visibility as unknown coverage.

Reopen each representative timestamp to check that it leads back to the right defect. Where two marks are close together, check that the description and footage let you tell them apart.

## 2. Planned evaluation

We will count duplicate entries, missed defects, false findings, and cases where one report row combines two distinct defects. We will define how to match report entries to reference findings before evaluating held-out clips.

For the workflow comparison, we will time manual reporting and assisted review on comparable clips and check the finished reports against the same reference standard. The first development clip is for checking the annotation rules.

## 2. Vehicle inspection evaluation

Run SORT and ByteTrack on the same saved detector predictions. Compare the resulting draft reports by counting duplicate entries, missed defects, false findings, and rows that combine distinct defects. Define how each row matches a reference finding before evaluating held-out clips.

Time manual reporting and assisted review on comparable clips. Check the finished reports against the same reference standard. Record the corrections reviewers make so we can see where the draft saves time and where it creates extra work.

## 3. Tracking benchmark and runtime

Use the labeled MOT17 sequence `MOT17-09-DPM` to check frame loading, annotation alignment, and track visualization. When adding sequences for evaluation, group variants by base sequence ID so the same footage cannot appear in two splits.

Compare the trackers on the same detector predictions. Record IDF1 and identity switches alongside the sequence IDs and tracker settings.

Measure runtime with detection, tracking, and video rendering active. Record the hardware, source frame rate, inference resolution, and processing rate in frames per second.