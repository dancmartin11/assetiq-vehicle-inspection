# Changelog

Notable changes to AssetIQ are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `assetiq.engine`: one detect-and-track loop shared by the live demo and the dashboard, reading a MOT17 sequence, a video file or a webcam, plus detect-once replays for comparing trackers.
- Webcam input for `assetiq.live` (`--source 0`), with `--mirror` and `--max-frames`.
- Local Streamlit dashboard (`streamlit run app/dashboard.py`): live runs scored against the stored benchmark on MOT17, all four trackers compared on one detection pass, and the experiment results as interactive charts.
- `assetiq.dashboard_data`: sequence discovery, metric loading, ground-truth scoring and browser-playable H.264 video for the dashboard.
- `CLAUDE.md` with the repository layout, commands, working rules, house style and a summary of decisions D001 to D016.
- `docs/dashboard.md`, the dashboard guide, and a repository layout table in the README.
- `dashboard` extra in `pyproject.toml`, and decisions D014 (shared engine with webcam input), D015 (Streamlit, with H.264 through imageio-ffmpeg) and D016 (local only).
- `assetiq.dashboard_theme`: one `PALETTE` for the theme, charts and KPI cards, benchmark comparisons that always carry an arrow and a word, and the card styles.
- Dashboard pages under `app/views/`, declared with `st.navigation` in Track, Research and Learn sections, with shared helpers in `app/ui.py`, an SVG logo and favicon in `app/assets/`, and a status block listing what is loaded.
- `tests/test_dashboard.py`: a headless AppTest check that every page renders, plus tests of the comparison rules.
- A Design section in `docs/dashboard.md` and decision D017 (inspection palette and colour-independent meaning).

### Changed

- `assetiq.live` now runs through `assetiq.engine`, and skips window cleanup with `--no-window`.
- The dashboard follows an inspection palette drawn from safety colours (graphite sidebar, teal primary, safety amber for review, red for worse or damage, green for better or pass) set in `.streamlit/config.toml`. Every page opens with KPI cards judged against a benchmark, followed by one card per question.
- On the Live run page the video stays fixed at the top while the frame-by-frame numbers scroll in their own card below it.

## [0.2.0] - 2026-12-17

### Added

- `assetiq.visualization`: annotated MP4 per tracker run, with track IDs and the measured frame rate.
- `assetiq.live`: detection and tracking on each new frame with an on-screen frame rate, for a live demo on a sequence or video file.
- `assetiq.summary`: one configuration's metrics across sequences, averaged by static and moving camera.
- Held-out results on six MOT17 sequences in `docs/evaluation.md`, section 4, and decision D013 on which trackers carry into the vehicle phase.

- Speed and accuracy sweep on MOT17-09 (input size 320 to 1280, FP16, stride 2) in `docs/evaluation.md`, section 3, and decision D012, which freezes input size 960 with stride 2 for the held-out run.

- `assetiq.tracking`: IoU matcher, SORT, DeepSORT and ByteTrack written in the package, replayed on cached detections (`python -m assetiq.tracking`), with tracks saved in the MOTChallenge format.
- `assetiq.appearance`: ImageNet ResNet-18 appearance vectors for DeepSORT.
- `assetiq.evaluation`: IDF1, MOTA, ID switches and end-to-end runtime per tracker run (`python -m assetiq.evaluation`).
- Tracking results on MOT17-09 in `docs/evaluation.md`, section 2.
- Decisions D009 (reference settings first), D010 (lost-track lifetime in seconds) and D011 (IDF1 as the primary metric).
- Methodology sections for tracking and evaluation, and two concept notes on tracking by detection and reading the scores.
- `assetiq.detection`: cached YOLO person detections with timing and precision and recall per score floor (`python -m assetiq.detection`).
- `assetiq.geometry`: IoU and Hungarian assignment shared by detection, tracking and evaluation.
- `docs/evaluation.md` with detection quality and runtime for all seven MOT17 training sequences.
- Decisions D007 (YOLO11 nano, no fine-tuning) and D008 (score floor 0.1).
- A referenced glossary in `docs/concepts.md`.
- `assetiq.mot`: MOT17 reader, sequence audit and ground-truth overlay, with tests (`python -m assetiq.mot --sequence <path>`).
- Runtime dependencies in `pyproject.toml`, a `dev` extra with pytest, and the MIT licence.
- MOT17 data card with the archive checksum and an audit of all seven training sequences.
- Decisions D005 (one MOT reader) and D006 (develop on MOT17-09, hold out the other six sequences).
- `docs/concepts.md`, a study companion for the fundamentals behind each step.
- Package metadata in `pyproject.toml` and the `assetiq` package skeleton.
- Decision D003, which limits the first release to a MOT17 tracking benchmark and a clearly labeled synthetic report check.
- Decision D004, which compares an IoU matcher, SORT, DeepSORT and ByteTrack on the same cached detections.
- This changelog.

### Changed

- The changelog moved to `docs/CHANGELOG.md`.
- `results/` is ignored and its audit images are no longer tracked, since benchmark outputs are regenerated from code.
- D002 is partly superseded by D004: the IoU matcher stays as the floor and DeepSORT joins the comparison.
- The methodology now separates executed work from planned work and explainswhy the MOT17 detector variant does not matter for this project.

## [0.1.0] - 2026-12-16

### Added

- Project scope, data sources and the reference inspection protocol.
