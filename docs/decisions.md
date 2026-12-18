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

We chose `yolo11n.pt` from Ultralytics, trained on COCO, used as is for class 0 (`person`). On the MSI's RTX 3060 at an input size of 640, network inference took 9 to 15 ms per frame and the full per-frame time, including reading the 1080p JPEG from disk, averaged 23 to 28 ms on the 30 FPS sequences. The detector alone therefore keeps pace with live video, which leaves room for tracking in the real-time budget.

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

## D009. Start every tracker from its reference settings

Status: Accepted, 2026-12-17.

Four trackers each come with a handful of thresholds. Tuning all of them on MOT17-09 before the first comparison would have mixed two questions, how good each method is and how much effort went into tuning it, and with one development sequence the tuning could easily fit its quirks.

We ran every tracker first with the values its authors published, translated only where the frame rate demands it (D010). The IoU matcher keeps boxes scoring 0.5 or more and links at IoU 0.3. SORT adds `min_hits = 3`. ByteTrack uses its MOT17 settings: confident boxes at 0.5, weak boxes down to 0.1, a new track only from a box above 0.6, and score-fused IoU in the first pass. DeepSORT uses a cosine threshold of 0.2, an IoU fallback of 0.7, three hits to confirm and a gallery of 100 appearance vectors per track, with a chi-square gate at the 95% level.

One of those values does not transfer. DeepSORT's 0.2 cosine threshold was set for a network trained to tell pedestrians apart; our ImageNet ResNet-18 spreads crops of the same person further apart, so many correct appearance matches are rejected and the tracker falls back to IoU. The first MOT17-09 run shows the effect: DeepSORT matched the IoU baseline on IDF1 (0.511 against 0.510) while SORT reached 0.557. We report the reference-settings result as is and treat any retuning of that threshold as part of the optimization step, scored on MOT17-09 only.

## D010. Express lost-track lifetime in seconds and keep each paper's motion model

Status: Accepted, 2026-12-17.

How long a tracker keeps a lost track alive decides whether a person who walks behind a pole comes back under the same ID. Every reference implementation counts this in frames: SORT keeps a lost track for 1 frame, DeepSORT for 30, ByteTrack for 30 at 30 FPS. The audit showed why frames are the wrong unit here. MOT17-05 runs at 14 FPS and MOT17-13 at 25 FPS, and the optimization step will process every second frame. A 30-frame lifetime would mean 2.1 s on one sequence and 1 s on another, and halving the frame rate would silently halve the memory.

The CLI takes `--max-age-s` (default 1.0 s) and `build_tracker` converts it with `max(1, round(max_age_s * frame_rate / stride))`. One second matches DeepSORT and ByteTrack at 30 FPS. For SORT it is far longer than the original single frame, which we accept so that the four methods differ in how they associate and not in how long they remember. A unit test pins the conversion: 1 s at 30 FPS with stride 2 must give 15 frames.

The motion models stay as published, since they are part of what is being compared. SORT predicts centre, area and aspect ratio with fixed noise. DeepSORT and ByteTrack predict centre, aspect ratio and height, with noise that scales with box height, so a large person near the camera is allowed to move more pixels per frame than a small one far away.

## D011. Rank trackers by IDF1, computed with motmetrics and our own IoU

Status: Accepted, 2026-12-17.

AssetIQ's business question is whether the same defect becomes one report entry. The metric that matches that question is IDF1, which asks what share of detections carry the right identity over the whole sequence. MOTA is reported next to it, but MOTA is dominated by misses and false positives, which come from the detector and are identical for all four trackers here. HOTA balances both and is the current reference, but it needs TrackEval and its folder layout; we leave it for the portfolio phase.

We compute the metrics with `motmetrics`. Its own `iou_matrix` fails on NumPy 2, so the distance matrix comes from `assetiq.geometry.iou_matrix`, the same function the detector evaluation uses, and pairs below IoU 0.5 are marked as unmatchable. Predictions that overlap a distractor class are removed first, as in the MOTChallenge protocol. With frame skipping, only processed frames are scored, so a skipped frame is not counted as a miss.

These numbers are for comparing our own runs, not for claiming a leaderboard position. TrackEval remains the reference implementation, and our preprocessing follows it closely but has not been checked against it line by line. Alongside the metrics we report the number of distinct predicted IDs against the number of real people, because that ratio is the closest MOT17 gets to "duplicate findings per real defect".

References:

- [Ristani et al., Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking](https://arxiv.org/abs/1609.01775)
- [Bernardin and Stiefelhagen, Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics](https://doi.org/10.1155/2008/246309)
- [Luiten et al., HOTA](https://arxiv.org/abs/2009.07736)
- [py-motmetrics](https://github.com/cheind/py-motmetrics)

## D012. Freeze the detector at input size 960 and process every second frame

Status: Accepted, 2026-12-17.

The course asks for a pipeline that runs in real time, and D007 left recall as the detector's weak point. The optimization step had to find the setting that tracks identities best while still keeping pace with the video, and it had to do so on MOT17-09 alone.

We changed one setting at a time against the 640, FP32, every-frame reference, then tested the one combination the results pointed to. The rule, written down before the sweep in the methodology, was to take the best IDF1 among settings with a real-time factor of at least 1. Input size mattered most. At 960 the detector found 73% of scored people instead of 70.5%, and SORT's IDF1 rose from 0.557 to 0.627. Going on to 1280 added almost no recall and fell just below real time. At 320 recall dropped to 62% and IDF1 with it. Half precision changed nothing in the boxes and did not speed up a nano model whose frame time is mostly JPEG decoding.

Taken alone, 960 passed the rule with a real-time factor of 1.04, a margin a single stall or a crowded held-out scene could erase. Processing every second frame at 960 raised the factor to 2.4 for SORT and ByteTrack and to 1.6 for DeepSORT, which made all four trackers real-time for the first time. IDF1 stayed close: SORT 0.598 and ByteTrack 0.602, against 0.627 and 0.597 at stride 1. We froze `yolo11n_960_fp32` with stride 2 for every tracker, and gave up about 3 points of SORT's IDF1 in exchange for twice the speed headroom.

Two caveats travel with this choice. At stride 2 only half the frames are scored, so its IDF1 is not computed on the same frames as the stride 1 rows. And MOT17-05, filmed at 14 FPS, will be processed at 7 frames per second, where people move twice as far between processed frames. The held-out run will show whether that hurts the moving-camera sequences; if it does, it will be reported, not retuned.

## D013. Carry ByteTrack and DeepSORT into the vehicle phase, and upgrade the appearance model

Status: Accepted, 2026-12-17.

The MOT17 benchmark existed to tell us which tracking layer to build the vehicle inspection on (D003). After the held-out run there is an answer, and it is not the one the development sequence suggested.

SORT had the best IDF1 on MOT17-09 and the worst mean on the six held-out sequences (0.388). ByteTrack won both held-out static scenes, and DeepSORT won all four moving-camera scenes, with the fewest identity switches overall (28 per sequence on average, against 43 for SORT and 157 for the IoU matcher). A walk-around inspection is filmed by a camera that moves the whole time, often faster and closer than MOT17's moving sequences, so the moving-camera result carries the most weight for AssetIQ.

We keep two trackers for the vehicle work. DeepSORT is the primary candidate, because appearance is what kept identities when camera motion broke the motion model. ByteTrack is the fast fallback and the better choice whenever the camera is fixed, such as a drive-through inspection gate. SORT and the IoU matcher stay in the package as baselines.

The appearance model is the clearest upgrade. Our DeepSORT won on moving cameras with an ImageNet ResNet-18 at a cosine threshold tuned for a different network (D009), so its result is a lower bound. For pedestrians, a re-identification network such as OSNet is the natural replacement. For defects, the descriptor will have to be learned or adapted on damage crops, since two scratches can look alike while the panel around them does not. Camera motion compensation, which estimates the global image motion between frames and removes it before the Kalman prediction, is the second upgrade to test, and could help SORT and ByteTrack as much as appearance helped DeepSORT.

These conclusions rest on six sequences of about 300 to 525 processed frames each, scored with our own preprocessing rather than TrackEval (D011). They decide where to start the vehicle phase. They do not support a claim about which tracker is best on MOT17.

## D014. Share one detect-and-track engine, and accept a webcam as a source

Status: Accepted, 2026-12-17.

After the presentation, the next step was to test the trackers on a camera and through a dashboard. Both need the loop that `live.py` already ran: detect, track, time the step, draw the result. Copying that loop into a dashboard would have given two versions that could drift apart, and a dashboard whose numbers disagree with the benchmark would be worse than none.

We moved the loop into `assetiq.engine`, which both `live.py` and the dashboard import. It reads a MOT17 sequence folder, a video file or a camera, where a bare number such as `0` is taken as a camera index and opened through DirectShow on Windows. It keeps every track in MOT format, so a run on a MOT17 sequence can still be scored against ground truth. For comparing trackers it also offers a detect-once path that caches the boxes and replays each tracker on them, the same design as the benchmark (D004). We considered running `live.py` as a subprocess from the dashboard, but it would have hidden the tracks and timings the dashboard needs to show.

`live.py` now holds only argument parsing and drawing. The check that the engine matches the benchmark is a full MOT17-09 run with SORT at the frozen setting, which should land within 0.01 of the stored IDF1 of 0.598. Cached boxes are rounded to two decimals, so an exact match is not expected.

## D015. Build the dashboard in Streamlit, and write video through imageio-ffmpeg

Status: Accepted, 2026-12-17.

The dashboard has to run a tracker live, compare all four on one clip, and chart the stored experiments, from the same Python package. Streamlit covers tabs, an image that updates every frame, Altair charts, tables with help text and file upload without leaving Python. Gradio suits a single model demo better than a multi-tab analysis, and a FastAPI backend with a React front end would give more control for several times the code.

One gap showed up in A6: OpenCV on this Windows build writes only mp4v, which browsers will not play. The dashboard writes its videos through the ffmpeg binary bundled with imageio-ffmpeg, encoded as H.264. YOLO and the appearance model are loaded once per process, and the state of a live run is kept in the session, so pressing Stop ends a run cleanly and keeps its results. A live run blocks its own tab until it ends, so the other tabs are drawn before it starts.

The page lives in `app/dashboard.py`, not at the repository root. Streamlit runs a script from any folder, so the choice is about the repository: `src/assetiq` stays a library without interface code, the root stays limited to project files, and a later `app/pages/` folder for more pages would sit where Streamlit expects it, next to the script. The one file that must stay at the root is `.streamlit/config.toml`, because Streamlit reads it from the folder the command runs in. The dashboard is therefore started from the root, which is also where its relative `data/` and `results/` paths point.

## D016. Run the dashboard locally only

Status: Accepted, 2026-12-17.

A hosted deployment on Streamlit Community Cloud was the alternative. It would have run on a CPU at a few frames per second, reached the webcam only through the browser, and MOT17 frames are licensed for non-commercial use and must not be redistributed. Daniel chose to run the dashboard on the MSI laptop, where it uses the RTX 3060 and the camera directly. The Deploy button is hidden in `.streamlit/config.toml`. Results are shared as screen recordings or the saved H.264 videos.

## D017. Give the dashboard an inspection palette, and never let colour carry meaning alone

Status: Accepted, 2026-12-18.

The first dashboard worked, but it read like a notebook: four tabs, Streamlit's default metrics, and charts in their stock colours, where the colour of a tracker and the colour of an improvement could mean anything. A reader could not tell at a glance whether a number had gone the right way, and the deltas leaned on green and red, which about one man in twelve cannot reliably tell apart. A live run also pushed the video down the page every time the frame numbers refreshed, so the one thing worth watching kept moving.

The first restyle used a fintech palette: a navy sidebar, blue for trust, emerald and rose for gains and losses. It fixed the layout but borrowed its meaning from finance, and it was the same palette as another project in this portfolio. AssetIQ is used by an inspector deciding whether a panel is damaged and whether a draft report can be signed, so the colours should come from that world. Safety signs under ISO 3864-1 already teach red for danger, yellow for caution and green for a safe condition. The palette now follows them: a graphite sidebar that reads as a tool, teal as the primary accent for precision and technology, safety amber for anything that needs review, red only for worse results, damage or failure, and green for better, validated or pass. Red and green are reserved for status, so no tracker uses them. We kept the dashboard inside Streamlit rather than building a custom front end, which would have given up the single Python package that D014 and D015 rely on.

Every judgement carries three signals, as WCAG 2.2 success criterion 1.4.1 requires. A comparison chip reads `▲ better +0.021`: the arrow follows the sign, the word gives the verdict, the colour repeats it, and fewer ID switches shows as `▼ better`. Status lines use ● and ○ with words, the settings note ● and ■, and the winners table names the winner in a column. Text keeps AA contrast: teal buttons use the darker `#0F766E` (5.5:1 with white text), and amber, green and red text use darker shades. A palette validator that simulates the three common colour-vision deficiencies picked the tracker colours. Blue and indigo for SORT fell to ΔE 6.3 against teal for tritanopes; violet passed, and teal, amber and violet stay 13.6 or more apart, with the grey baseline at least 12.5 from each. The same check puts red and green at 5.0 for deuteranopes, which is the evidence for the arrows and words.

The colours live in `.streamlit/config.toml`, including a `[theme.sidebar]` section, and in a `PALETTE` constant in `assetiq.dashboard_theme` that the charts, KPI cards and badges read. The CSS is a short block for the background, the card shadow and the chips. The tabs became pages declared with `st.navigation` and grouped into Track, Research and Learn, with a status block listing what is loaded. They live in `app/views/`, which replaces the `app/pages/` folder D015 anticipated: Streamlit gives a `pages/` folder its own automatic behaviour, and the name would suggest it is in use. Every page opens with KPI cards judged against a benchmark (the stored run, real time, or the IoU matcher), followed by one card per question with a line on how to read it. On the Live run page the video card is fixed under the toolbar and the frame-by-frame numbers scroll inside a card of fixed height below it.

No metric, threshold or computation changed; the two new helpers in `dashboard_data` only group stored results for the new cards. The verification is `tests/test_dashboard.py`, which renders every page headless with AppTest and checks that comparisons judge direction correctly and always carry an arrow and a word, plus the MOT17-09 validation run from D014, which must still land within 0.01 IDF1 of 0.598.
