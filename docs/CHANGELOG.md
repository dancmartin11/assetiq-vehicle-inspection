# Changelog

Notable changes to AssetIQ are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `assetiq.visualization`: annotated MP4 per tracker run, with track IDs
  and the measured frame rate.
- `assetiq.live`: detection and tracking on each new frame with an on-screen
  frame rate, for a live demo on a sequence or video file.
- `assetiq.summary`: one configuration's metrics across sequences, averaged
  by static and moving camera.
- Held-out results on six MOT17 sequences in `docs/evaluation.md`, section 4,
  and decision D013 on which trackers carry into the vehicle phase.

- Speed and accuracy sweep on MOT17-09 (input size 320 to 1280, FP16,
  stride 2) in `docs/evaluation.md`, section 3, and decision D012, which
  freezes input size 960 with stride 2 for the held-out run.

- `assetiq.tracking`: IoU matcher, SORT, DeepSORT and ByteTrack written in
  the package, replayed on cached detections
  (`python -m assetiq.tracking`), with tracks saved in the MOTChallenge format.
- `assetiq.appearance`: ImageNet ResNet-18 appearance vectors for DeepSORT.
- `assetiq.evaluation`: IDF1, MOTA, ID switches and end-to-end runtime per
  tracker run (`python -m assetiq.evaluation`).
- Tracking results on MOT17-09 in `docs/evaluation.md`, section 2.
- Decisions D009 (reference settings first), D010 (lost-track lifetime in
  seconds) and D011 (IDF1 as the primary metric).
- Methodology sections for tracking and evaluation, and two concept notes on
  tracking by detection and reading the scores.
- `assetiq.detection`: cached YOLO person detections with timing and
  precision and recall per score floor (`python -m assetiq.detection`).
- `assetiq.geometry`: IoU and Hungarian assignment shared by detection,
  tracking and evaluation.
- `docs/evaluation.md` with detection quality and runtime for all seven
  MOT17 training sequences.
- Decisions D007 (YOLO11 nano, no fine-tuning) and D008 (score floor 0.1).
- A referenced glossary in `docs/concepts.md`.
- `assetiq.mot`: MOT17 reader, sequence audit and ground-truth overlay, with
  tests (`python -m assetiq.mot --sequence <path>`).
- Runtime dependencies in `pyproject.toml`, a `dev` extra with pytest, and the
  MIT licence.
- MOT17 data card with the archive checksum and an audit of all seven training
  sequences.
- Decisions D005 (one MOT reader) and D006 (develop on MOT17-09, hold out the
  other six sequences).
- `docs/concepts.md`, a study companion for the fundamentals behind each step.
- Package metadata in `pyproject.toml` and the `assetiq` package skeleton.
- Decision D003, which limits the first release to a MOT17 tracking benchmark
  and a clearly labeled synthetic report check.
- Decision D004, which compares an IoU matcher, SORT, DeepSORT and ByteTrack on
  the same cached detections.
- This changelog.

### Changed

- The changelog moved to `docs/CHANGELOG.md`.
- `results/` is ignored and its audit images are no longer tracked, since
  benchmark outputs are regenerated from code.
- D002 is partly superseded by D004: the IoU matcher stays as the floor and
  DeepSORT joins the comparison.
- The methodology now separates executed work from planned work and explains
  why the MOT17 detector variant does not matter for this project.

## [0.1.0] - 2026-12-16

### Added

- Project scope, data sources and the reference inspection protocol.
