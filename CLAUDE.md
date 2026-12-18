# CLAUDE.md

Guidance for Claude when working in this repository. Read it before changing code or docs.

## What this project is

AssetIQ turns an exterior walk-around video of a vehicle into a draft inspection report with one entry per distinct finding, each linked to the frames that show it, for an inspector to review and sign. Leasing returns first; fleet, insurance and used cars later.

- **Phase A (done, tag `v0.2.0-academic`):** the tracking layer, proven on the MOT17 pedestrian benchmark. YOLO11n detections are cached once and four trackers written in this package (IoU matcher, SORT, DeepSORT, ByteTrack) replay them, scored with IDF1, MOTA and ID switches, plus a real-time factor.
- **Phase B (in progress, portfolio):** B1 and B2 added a shared detect-and-track engine, webcam input and a local Streamlit dashboard. Next: licensed damage video, a damage detector, a re-identification descriptor, finding-level evaluation, an inspector review screen, and later repair-cost ranges.

Two evaluation tracks stay separate: the MOT17 generic tracking benchmark, and the vehicle-damage prototype (CarDD and TVDT need the authors' permission; own walk-around footage). Never present MOT17 results as evidence about damage.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/assetiq/` | Package: `mot` (reader, audit), `detection` (cached YOLO), `geometry` (IoU, Hungarian), `tracking` (four trackers), `appearance` (ResNet-18 for DeepSORT), `evaluation`, `summary`, `visualization`, `engine` (shared live loop), `live` (CLI demo), `dashboard_data`, `dashboard_theme` (PALETTE, comparisons, card markup) |
| `app/` | Streamlit dashboard: `dashboard.py` (entry, `st.navigation`), `ui.py` (shared helpers), `views/` (one file per page), `assets/` (SVG logo, favicon). `.streamlit/config.toml` stays at the root because Streamlit reads it from the working directory |
| `notebooks/` | MOT17 walkthrough notebook, reads cached results |
| `scripts/reproduce.ps1` | Rebuilds every result in `docs/evaluation.md` |
| `tests/` | pytest suites owned by Daniel; `test_dashboard.py` (headless AppTest) was written at his request |
| `docs/` | `decisions.md` (D001 to D017), `methodology.md`, `evaluation.md`, `concepts.md` (study glossary), `dashboard.md`, `CHANGELOG.md` |
| `data/`, `results/` | Local data and outputs, git-ignored |

## Commands (Windows, PowerShell, from the repository root)

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e ".[dev,notebook,dashboard]"
& $py -m pytest
& $py -m assetiq.mot --sequence data\raw\mot17\MOT17\train\MOT17-09-FRCNN
& $py -m assetiq.detection --sequence <seq> --imgsz 960 --device 0
& $py -m assetiq.tracking --sequence <seq> --detection-run <run> --stride 2
& $py -m assetiq.evaluation ...
& $py -m assetiq.summary --config yolo11n_960_fp32_s2
& $py -m assetiq.live --source 0 --method deepsort --mirror
& $py -m streamlit run app/dashboard.py
.\scripts\reproduce.ps1
```

Environment: Python 3.12, torch with CUDA 12.8 on an RTX 3060 Laptop (6 GB), Windows 11. Official timings come from this laptop.

## How we work

- **Daniel runs, edits and commits.** Claude prepares copy-ready files and PowerShell commands, reviews and explains. Read-only inspection is fine. Writing into the repo, pushing or anything external needs Daniel's explicit request.
- **Never undo Daniel's edits.** He reformats code himself (long lines, `'''` in tests, comments on imports). Build on the current file, and suggest rather than revert.
- **Daniel writes the tests.** Do not regenerate test files; propose test cases instead.
- **One checkpoint at a time.** Each checkpoint teaches the fundamentals and backs every choice with evidence.
- **Docs before every commit.** Update README, `docs/decisions.md`, `docs/methodology.md`, `docs/evaluation.md`, `docs/concepts.md` and `docs/CHANGELOG.md` as the change requires.
- **Decision records** go in `docs/decisions.md` as `## D0NN. Title`, then `Status: Accepted, YYYY-MM-DD.`, then prose covering context, alternatives, evidence, the decision, consequences and how it is verified.
- **Commits:** `YYYY-MM-DD - type: concise imperative summary`, lowercase type, no final period, explicit `git add -- <paths>`.
- **Releases** use a tag and CHANGELOG entry (Keep a Changelog, SemVer). Keep course and student details out of the README, tags and public docs.

## Writing style

- Fluid, human prose with a storytelling arc: situation, tension, what was done, what was learned. Specific evidence over adjectives.
- Avoid AI patterns: filler, inflated adjectives, rule-of-three rhythm, "not just X but Y", recap endings. No em dashes.

## Python house style (overrides PEP 8 where stated)

- Spaces around `=` everywhere, including keyword arguments and defaults: `exist_ok = True`, `def f(x: int = 0)`.
- Single quotes for strings. Docstrings in triple double quotes, delimiters on their own lines, Google-style Args, Returns and Raises only when nontrivial.
- Short `#` comments above meaningful chunks that explain why; none on obvious lines.
- Multiline calls and collections: one item per line, trailing comma, closing delimiter aligned with the opening line.
- DataFrames prefixed `df_`; units in names when ambiguous; intermediate variables over dense expressions.
- No gratuitous abstraction; targeted validation; specific exceptions.
- Notebooks: `# 01. Title`, `## 1. Setup and Environment`, `### 1.1 Imports`, one operation per cell, `SEED = 0`.

## Data and licence rules

- MOT17 is CC BY-NC-SA: never commit frames or redistribute them. Clear notebook image outputs before committing.
- `results/` and `data/raw/` are git-ignored; model weights (`*.pt`) too.
- Code is MIT. Ultralytics is AGPL-3.0: fine for this public repo, a commercial AssetIQ needs a licence or another detector.

## Technical decisions to respect

| Decision | Summary |
| --- | --- |
| D001 | Judge the inspection report first: findings, not frames, are the unit that matters |
| D002, D004 | Compare four association methods on identical cached detections; the tracker is the only variable |
| D003 | Prove tracking on MOT17 before claiming anything about damage |
| D005 | One MOT reader that keeps boxes in the native format (1-based x, y, w, h); trackers work in 0-based corners |
| D006 | Tune on MOT17-09 only; MOT17-02, 04, 05, 10, 11, 13 are held out and run once |
| D007 | YOLO11n, COCO-pretrained, person class, no fine-tuning |
| D008 | Cache every box scoring 0.1 or more (ByteTrack needs weak boxes) |
| D009 | Trackers start from their published thresholds; no tuning |
| D010 | Lost-track lifetime in seconds (1 s): `max_age = max(1, round(max_age_s * frame_rate / stride))` |
| D011 | IDF1 is the primary metric, via motmetrics with our own IoU (motmetrics' IoU breaks on NumPy 2) |
| D012 | Frozen setting: `yolo11n_960_fp32`, stride 2 |
| D013 | Vehicle phase starts from DeepSORT, ByteTrack as fast fallback; upgrade the appearance model |
| D014 | `assetiq.engine` is the single live loop for the CLI and the dashboard; a bare number as source is a webcam |
| D015 | Streamlit dashboard in `app/`, H.264 through imageio-ffmpeg (OpenCV here only writes mp4v) |
| D016 | Dashboard runs locally only: GPU, webcam, and MOT17 licence |
| D017 | Inspection palette (graphite, teal, safety amber for review, red for damage or worse, green for pass) in config.toml and `PALETTE`; red and green never used for trackers; colour never carries meaning alone (arrow or symbol plus a word, AA text); pages via `st.navigation` in `app/views/` |

Gotchas: Ultralytics 8.4 replaces `half` with `quantize`; OpenCV on Windows lacks OpenH264, so `VIDEO_CODECS = ('mp4v',)` for file output; `deep-sort-realtime` fails on import (needs `pkg_resources`), which is why DeepSORT is written in-house.

## Key results (for context, not to be re-tuned)

- MOT17-09, 640 px: IoU matcher 61 ID switches and 54 IDs for 26 people; SORT 27 switches, IDF1 0.557.
- Frozen setting on MOT17-09: SORT IDF1 0.598, ByteTrack 0.602, both 2.4x real time; DeepSORT 1.6x.
- Held-out means: SORT last (0.388); ByteTrack best on static (0.417); DeepSORT best on moving (0.455). MOT17-13: IoU matcher 309 IDs for 110 people, DeepSORT 59.
