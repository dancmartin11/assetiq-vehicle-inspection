# Changelog

Notable changes to AssetIQ are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Package metadata in `pyproject.toml` and the `assetiq` package skeleton.
- Decision D003, which limits the first release to a MOT17 tracking benchmark
  and a clearly labeled synthetic report check.
- Decision D004, which compares an IoU matcher, SORT, DeepSORT and ByteTrack on
  the same cached detections.
- This changelog.

### Changed

- D002 is partly superseded by D004: the IoU matcher stays as the floor and
  DeepSORT joins the comparison.
- The methodology now separates executed work from planned work and explains
  why the MOT17 detector variant does not matter for this project.
- `results/` is ignored, since benchmark outputs are regenerated from code.

## [0.1.0] - 2026-12-16

### Added

- Project scope, data sources and the reference inspection protocol.
