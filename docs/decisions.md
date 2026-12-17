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

## D005. Keep one MOT reader that stores boxes in the native format

Status: Accepted, 2026-12-16.

Two drafts of a MOT17 loader existed: one returned NumPy arrays and carried its own overlay code, the other returned pandas DataFrames and fed the benchmark. Keeping both would have meant two places to get the 1-based origin wrong.

We kept a single module, `assetiq.mot`, built on pandas, because the ground truth is naturally a table that gets filtered by frame, class and track, and the tracker and metric code already expect DataFrames. Boxes stay in the MOT convention (top-left x, y, width, height, 1-based origin) inside every DataFrame, and only `to_xyxy_zero_based` converts them, right where they are drawn or matched. One conversion function means one place to test, and a unit test pins it: a box at MOT position (1, 1) must land on pixel (0, 0).

The overlay is part of the same module because its job is to check the reader. If boxes drawn by our own conversion sit on the people in the image, the coordinate handling is right.

## D006. Tune on MOT17-09 and hold out the other six training sequences

Status: Accepted, 2026-12-16.

MOT17's test labels are kept on the benchmark server, so all local evaluation uses the seven training sequences. The plan originally held out a single sequence. With an RTX 3060 available, detecting all seven costs minutes, which makes a single held-out sequence an unnecessary limitation.

MOT17-09 is the development sequence. It is static, moderately crowded (10 people per frame on average) and has large, mostly visible people, so problems in our own code show up clearly instead of being buried in detector failures. All thresholds are chosen there. The other six sequences are run once with frozen settings. Four of them (05, 10, 11, 13) are filmed from a moving camera, the closest MOT17 gets to a walk-around, and results are reported separately for static and moving cameras.

The cost is that development sees only one scene type. A setting tuned on a static camera might not suit a moving one; if that happens, the held-out results will show it, and it will be reported as a finding rather than fixed by retuning.

References:

- [Milan et al., MOT16: A Benchmark for Multi-Object Tracking](https://arxiv.org/abs/1603.00831)

## D007. Detect with a COCO-pretrained YOLO11 nano model, without fine-tuning

Status: Accepted, 2026-12-16.

The course asks for YOLO or Faster R-CNN, and the tracking comparison needs one detector held constant. The question was which one, and whether to fine-tune it on MOT17 first.

Faster R-CNN would have met the brief, but as a two-stage detector it is several times slower per frame, which works against the real-time requirement. Within YOLO, larger models (small, medium) trade speed for recall. Fine-tuning on MOT17 would raise recall too, but it would use the very sequences we evaluate on, and it would cost hours we do not have.

We chose `yolo11n.pt` from Ultralytics, trained on COCO, used as is for class 0 (`person`). On the MSI's RTX 3060 at an input size of 640, network inference took 10 to 15 ms per frame and the full per-frame time, including reading the 1080p JPEG from disk, averaged 25 to 31 ms on the 30 FPS sequences. The detector alone therefore keeps pace with live video, which leaves room for tracking in the real-time budget.

The price is recall. At a score floor of 0.1, recall ranged from 0.33 (MOT17-02) to 0.71 (MOT17-09). The low end matches what the audit predicted: MOT17-02's median scored person is only 26% visible, and MOT17-13's median person is 84 px tall in a 1920 px frame, which shrinks to about 28 px at an input size of 640. Absolute tracking scores will sit well below published MOT17 results that use stronger, fine-tuned detectors. That does not affect the comparison between trackers, which all receive the same boxes, and input size is the first lever the optimization step will test.

Ultralytics is licensed under AGPL-3.0. That is compatible with a public academic repository, but a commercial AssetIQ would need an enterprise licence or a differently licensed detector. Phase B revisits this.

References:

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ren et al., Faster R-CNN](https://arxiv.org/abs/1506.01497)

## D008. Cache every detection scoring 0.1 or more

Status: Accepted, 2026-12-16.

Each tracker filters detections differently. SORT and DeepSORT ignore weak boxes, while ByteTrack's second matching pass exists precisely to use them. If the cache kept only confident boxes, ByteTrack would be compared with one hand tied.

We store every box at 0.1 or above and let each tracker apply its own threshold at replay time. MOT17-09 shows what is at stake. Raising the floor from 0.1 to 0.5 lifts precision from 0.72 to 0.96 but drops recall from 0.71 to 0.60, so roughly one in six of the people the detector can find exists only as a weak box. Whether a tracker can use those boxes without being misled by the false ones is part of what the comparison measures.

The cache costs little: about 5,000 to 15,000 rows per sequence in a CSV file, regenerated by one command and kept out of Git.
