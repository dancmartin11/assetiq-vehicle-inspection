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

Scope, data sources, a MOT17 data audit and a cached YOLO detection run are in place. On an RTX 3060 laptop the detector processes 1080p frames at 32 to 40 FPS; early results are in [docs/evaluation.md](docs/evaluation.md). Tracking and identity evaluation are being added one verified step at a time; see [CHANGELOG.md](CHANGELOG.md).

A later milestone will estimate market-specific repair-cost ranges against matched quotes or invoices.
