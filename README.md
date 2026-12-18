# AssetIQ: Intelligent Vehicle Inspection System

A lease return inspection usually ends with a walk around the car, a phone full of photos and a checklist typed up afterwards. The same scratch shows up in a dozen frames. If software counts each sighting as a new finding, the report inflates and so does any repair estimate. If it lumps two nearby scratches together, real damage disappears.

AssetIQ is a computer vision project that turns an exterior walk-around video into a draft report with one entry per distinct visible finding, each linked back to the frames that show it. An inspector reviews the draft and signs it off. The same idea applies to fleet returns, insurance evidence and used-car condition reports.

## The question behind the first release

Can tracking cut duplicate report entries without hiding distinct defects?

Answering that on vehicle damage needs licensed damage video and a hand-checked reference, which are still being arranged (see [data/README.md](data/README.md)). The first release therefore tests the tracking layer where ground truth already exists: the MOT17 pedestrian benchmark. Four association methods receive exactly the same cached detections, so any difference in identity metrics comes from how sightings are linked, not from the detector.

| Method | Role in the comparison |
| --- | --- |
| IoU matcher | The naive rule: a box continues a track if it overlaps the last one |
| SORT | Adds a motion model, so a track can be predicted through short gaps |
| DeepSORT | Adds an appearance descriptor, so identity can survive longer occlusions |
| ByteTrack | Gives low-confidence boxes a second chance instead of discarding them |

MOT17 tells us whether identities are preserved. It does not tell us anything about scratches or dents, and the results will say so. The reasoning behind each choice is in [docs/decisions.md](docs/decisions.md) and the procedure in [docs/methodology.md](docs/methodology.md).

## Status

The MOT17 benchmark is complete. Settings were chosen on one sequence, MOT17-09, and then run once on six held-out sequences. On the development sequence, a motion model halved identity switches against plain overlap matching, and a sweep of speed settings froze the detector at input size 960, processing every second frame. All four trackers then ran faster than the video on an RTX 3060 laptop, the slowest at 1.4 times real time.

The held-out run changed the conclusion. SORT, the best tracker on the development sequence, came last on average. ByteTrack won both static scenes, and DeepSORT won all four moving-camera scenes. On MOT17-13, the plain overlap matcher created 309 identities for 110 people, almost three per person, while DeepSORT created 59. A walk-around inspection is filmed by a moving camera, so the vehicle phase starts from DeepSORT, with ByteTrack as the fast fallback (D013). Full tables are in [docs/evaluation.md](docs/evaluation.md) and the history in [docs/CHANGELOG.md](docs/CHANGELOG.md).

A later milestone will estimate market-specific repair-cost ranges against matched quotes or invoices.

## Dashboard

A local Streamlit dashboard runs the four trackers on a webcam, a video file or a MOT17 sequence, compares them on one detection pass, and charts the stored benchmark results.

```powershell
pip install -e ".[dashboard]"
streamlit run app/dashboard.py
```

Run it from the repository root. A MOT17 sequence run to the end at the frozen setting is checked against the stored benchmark score, so the dashboard doubles as a check that the live pipeline still matches the tables. It runs locally only (D016), because it needs the GPU and MOT17 frames may not be redistributed. The live demo also takes a webcam: `python -m assetiq.live --source 0 --method deepsort --mirror`. The full guide, with the five checks worth running, is in [docs/dashboard.md](docs/dashboard.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/assetiq/` | The package: MOT17 reader, detection, trackers, evaluation, visualization, the shared engine |
| `app/` | The Streamlit dashboard: entry point, pages in `app/views/`, logo in `app/assets/` |
| `notebooks/` | The walkthrough of the MOT17 benchmark |
| `scripts/` | `reproduce.ps1`, which rebuilds every result |
| `tests/` | Unit tests |
| `docs/` | Decisions, methodology, evaluation, concepts, the dashboard guide and the changelog |
| `data/`, `results/` | Local datasets and outputs, not committed |
