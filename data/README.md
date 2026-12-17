# Data Sources

| Candidate | Planned use | Access |
| --- | --- | --- |
| [TVDT](https://github.com/jeiva2000/RTDETR-VD) | Evaluate whether the same visible defect retains its identity across frames. | Request access from the authors and verify the permitted uses. |
| [CarDD](https://cardd-ustc.github.io/) | Evaluate damage localization and classification in still images. | Review the [dataset license](https://cardd-ustc.github.io/docs/CarDD_license.pdf) and request access from the authors. |
| Permission-cleared walk-around | Create a hand-verified reference inspection and check the evidence in the draft report. | Use footage cleared for the intended evaluation and any planned release. |
| [MOT17](https://motchallenge.net/data/MOT17/) | Check track identity, annotation alignment, and runtime on labeled video. | Start with one labeled development sequence. Store extracted files under `data/raw/mot17/`. |

Keep footage, frames, and working annotations under `data/local/`.
Use one development clip for the first reference inspection. Record one
row per distinct visible defect in `data/local/pilot_findings.csv`.

```csv
clip_id,finding_id,visual_description,representative_timestamp_s,reappearance_timestamps_s,identity_notes
```
## MOT17 data card

MOT17 is the public benchmark of the [MOTChallenge](https://motchallenge.net/data/MOT17/), introduced by [Milan et al. (2016)](https://arxiv.org/abs/1603.00831). It films pedestrians in streets, squares and a shopping mall, and labels every person with a box and an identity that persists across frames. AssetIQ uses it only to test whether a tracker keeps identities; it contains no vehicle damage of any kind.

| Item | Value |
| --- | --- |
| Archive | `MOT17.zip`, 5,860,214,001 bytes |
| SHA-256 | `7B486BB2AF5CFEDBFABC020511FF933A3EDBF12182CE4985EEC1A210F20F9E06` |
| Local path | `data/raw/mot17/MOT17/train/<sequence>-FRCNN/` (ignored by Git) |
| Variant | `-FRCNN` folders. Images and ground truth are identical in the `-DPM` and `-SDP` copies; only the bundled detections differ, and AssetIQ does not use them. |
| Licence | Published for research under CC BY-NC-SA 3.0 according to the MOTChallenge site. Check the current terms before any reuse beyond research. |
| Labels used | Class 1 (pedestrian) with `consider = 1`. Classes 2, 7, 8 and 12 are distractors whose matches are ignored rather than penalized. |

### Conventions

Frames are numbered from 1 and stored as `img1/000001.jpg`. Ground-truth boxes are top-left x, top-left y, width and height in pixels with a 1-based origin, so `assetiq.mot.to_xyxy_zero_based` subtracts one before drawing or matching. Boxes may extend past the image border when a person walks out of view.

### Audit of the seven training sequences (2026-12-16)

Produced by `python -m assetiq.mot` on the MSI laptop. Every sequence had zero missing images, zero rows outside its frame range and at least one pedestrian in every frame.

| Sequence | Camera | Frames | FPS | Resolution | Scored IDs | People per frame (mean / max) | Median box height (px) | Median visibility | Boxes crossing border | Split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-09 | Static | 525 | 30 | 1920x1080 | 26 | 10.1 / 13 | 285 | 0.69 | 11.1% | Development |
| MOT17-02 | Static | 600 | 30 | 1920x1080 | 62 | 31.0 / 36 | 102 | 0.26 | 1.7% | Held out |
| MOT17-04 | Static | 1050 | 30 | 1920x1080 | 83 | 45.3 / 52 | 171 | 0.63 | 26.0% | Held out |
| MOT17-05 | Moving | 837 | 14 | 640x480 | 133 | 8.3 / 15 | 189 | 0.55 | 22.4% | Held out |
| MOT17-10 | Moving | 654 | 30 | 1920x1080 | 57 | 19.6 / 27 | 115 | 0.84 | 3.9% | Held out |
| MOT17-11 | Moving | 900 | 30 | 1920x1080 | 75 | 10.5 / 19 | 359 | 0.77 | 7.2% | Held out |
| MOT17-13 | Moving | 750 | 25 | 1920x1080 | 110 | 15.5 / 32 | 84 | 0.73 | 3.5% | Held out |

Camera motion is taken from the MOT16 paper. Ground-truth overlays for the first, middle and last frame of each sequence are in `results/audit/`.
