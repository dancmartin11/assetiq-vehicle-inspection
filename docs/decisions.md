# AssetIQ Decisions

Each entry records a choice that shapes the results: the situation that forced it, the options on the table, what we picked and the evidence behind it. Entries are never deleted. When a later decision replaces an earlier one, the old entry says so.

## D001. Judge the inspection report first

Status: Accepted for the vehicle-domain experiment. Results pending. The academic release tests tracking on MOT17 instead; see D003.

Pérez-Zarate et al. showed that vehicle damage can be tracked across a walk-around video. AssetIQ asks what that tracking does for the person who has to verify the inspection. Does it save time while preserving the quality of the final report?

We will run one damage detector and save its predictions. Every tracker will receive those same predictions. This lets us see whether the way we link sightings changes what appears in the draft report. Changing the detector at the same time would make that comparison harder to interpret.

If the detector misses a visible defect throughout a clip, we will inspect capture quality and detection first. If the detector finds the defect but the tracker repeatedly gives it a new ID, we will test whether comparing the appearance of the two sightings helps.

References:

- [Pérez-Zarate et al., Vehicle damage detection with transformer-based multi-object tracking](https://doi.org/10.1016/j.engappai.2026.114725)
- [Zhang et al., ByteTrack](https://arxiv.org/abs/2110.06864)

## D002. Use SORT as the tracking baseline

Status: Partly superseded by D004 (2026-12-16). SORT stays in the comparison, but it is no longer the floor.

We will compare SORT and ByteTrack using the same detector predictions. SORT replaces the overlap-only matcher proposed in D001. Its motion prediction gives us a baseline for linking sightings when an object shifts between frames.

MOT17 provides labeled trajectories for checking that our tracker preserves identities and that our evaluation handles crowded scenes. Vehicle walk-arounds will tell us whether either tracker produces fewer duplicate findings and makes an inspection report easier to verify.

References:

- [Bewley et al., Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)
- [MOT17 benchmark archive](https://motchallenge.net/data/MOT17/)

## D003. Prove the tracking layer on MOT17 before claiming anything about damage

Status: Accepted, 2026-12-16.

The first release has a fixed date: a working, evaluated pipeline presented on 2026-12-17. The data that would let us measure damage tracking is not in hand. CarDD needs a signed licence agreement, TVDT needs the authors' approval, and no walk-around clip has been cleared for use with a verified defect reference.

We had three ways forward. We could train a damage detector on whatever public images we could find, but without licensed data or a reference clip we could not evaluate it honestly. We could build the report logic alone on hand-made detections, which proves the bookkeeping but not the computer vision. Or we could test the detection and tracking layer on MOT17, where every person carries a ground-truth identity across frames.

We chose the third, with the report logic checked on a small synthetic fixture if time allows. MOT17 has public labels for seven training sequences, so identity metrics such as IDF1 and ID switches can be computed locally. An ID switch on a pedestrian is the same failure that would turn one scratch into two report rows, which makes MOT17 a fair test of the mechanism.

The consequence is a clear boundary on what the release can claim. It can say which tracker preserves identity best on MOT17 and how fast the pipeline runs on our hardware. It cannot say that AssetIQ detects damage, that pedestrian results transfer to defects fixed on a moving car, or that inspectors work faster. Those stay listed as untested until the domain data arrives.

We will know this was the right call if the MOT17 results separate the trackers clearly enough to pick one for the vehicle experiment, and if nothing in the release overstates what was measured.

References:

- [Milan et al., MOT16: A Benchmark for Multi-Object Tracking](https://arxiv.org/abs/1603.00831)
- [CarDD licence](https://cardd-ustc.github.io/docs/CarDD_license.pdf)

## D004. Compare four association methods on identical cached detections

Status: Accepted, 2026-12-16. Extends D002.

The project proposal committed to SORT and DeepSORT. D002 had dropped the plain overlap matcher, and ByteTrack has been part of the plan since D001. Each of these answers a different question, so dropping any of them leaves a gap in the story.

| Method | What it adds | Why it stays |
| --- | --- | --- |
| IoU matcher | Nothing beyond box overlap with the previous frame | The floor. Without it we cannot show that a motion model helps at all. |
| SORT | Kalman motion prediction and optimal (Hungarian) assignment | The classic real-time baseline named in the course brief. |
| DeepSORT | An appearance descriptor for each box, compared across frames | Promised in the proposal, and the closest analogue to re-identifying a defect after the camera loses it. |
| ByteTrack | A second matching pass that uses low-confidence boxes | Strong on occlusion, and costs almost nothing extra at run time. |

All four run on the same cached detections from one detector pass. Changing the tracker is then the only thing that changes, so a better IDF1 can be credited to association and not to luck in the detector. The cache stores every box with a score of 0.1 or more, because ByteTrack needs the weak boxes that the other methods throw away.

All four trackers are written in the package, so every line can be explained and every setting is visible. Each follows its reference paper's motion model: SORT tracks box centre, area and aspect ratio, while DeepSORT and ByteTrack track centre, aspect ratio and height. We first tried the MIT-licensed [`deep-sort-realtime`](https://github.com/levan92/deep_sort_realtime) package for DeepSORT, but its embedders import `pkg_resources`, which recent setuptools releases no longer provide, so it fails on import in a fresh environment. Writing DeepSORT ourselves removed that dependency.

DeepSORT's appearance cue comes from a ResNet-18 from torchvision, trained on ImageNet classification rather than on pedestrian re-identification. Its descriptors separate people less sharply than the re-ID network in the original paper, so our DeepSORT numbers are a lower bound on what the method can do. We accept that trade for the time it saves and will report it as a limitation.

This decision will be checked in the evaluation: if DeepSORT's extra cost buys no identity improvement over SORT on MOT17, the vehicle experiment can start with the cheaper trackers.

References:

- [Wojke et al., Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402)
- [Bewley et al., Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)
- [Zhang et al., ByteTrack](https://arxiv.org/abs/2110.06864)
