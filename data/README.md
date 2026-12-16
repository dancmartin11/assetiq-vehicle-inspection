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