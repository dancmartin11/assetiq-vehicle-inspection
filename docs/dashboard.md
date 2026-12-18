# Dashboard

The benchmark answers its question in tables: which tracker keeps identities best on MOT17, and how fast. The dashboard shows the same thing frame by frame, on any clip or on a camera pointed at yourself. It runs the four trackers through the same code as the benchmark, so what you see on screen and what the tables report cannot drift apart (D014).

It runs locally only (D016). It needs the GPU for real-time speed, it opens the webcam directly, and MOT17 frames may not be redistributed.

## Install and start

From the repository root, in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e ".[dashboard]"
& $py -m streamlit run app/dashboard.py
```

Streamlit opens the page in your browser at `http://localhost:8501`. Start it from the repository root: the page finds `data/` and `results/` relative to the folder you start it in, and Streamlit only reads `.streamlit/config.toml` from that folder.

The `dashboard` extra adds Streamlit, Altair for the charts, and imageio-ffmpeg, which writes H.264 videos that browsers can play (D015).

## The page

A dark sidebar holds everything that decides what runs. At the top sit the logo and the pages, grouped by purpose: **Track** (Live run, Compare trackers), **Research** (Experiment results) and **Learn** (How it works). On the two Track pages the sidebar then shows three steps.

1. **Source.** A video file you upload, a clip you recorded earlier, a MOT17 sequence found under `data/raw/mot17/MOT17/train`, or a webcam by index (0 is the built-in camera). The webcam view is mirrored by default, so moving left moves left on screen.
2. **Tracker.** IoU matcher, SORT, DeepSORT or ByteTrack, each with a one-line reminder of what it adds.
3. **Settings.** Input size, frame stride, detector score floor and lost-track memory. They start at the frozen setting from D012 (960 px, stride 2, score floor 0.1, 1 s memory). A note marked ● confirms the frozen setting; a note marked ■ warns that a custom setting is no longer comparable with the benchmark. One button puts everything back.

The status block at the bottom says what is loaded: the device YOLO runs on, whether YOLO and the appearance model are in memory yet, how many MOT17 sequences were found and how many benchmark runs are stored. Each line starts with ● (ready) or ○ (not yet) and says it in words. Your choices survive a switch between pages, and all controls lock while a run is active.

Every page follows the same order: KPI cards first, each judged against a benchmark, then one white card per question, each with a one-line hint on how to read it.

### Live run

The KPI cards show IDF1, MOTA and ID switches of the last run against the stored benchmark, and the real-time factor against 1.00x. Before a run they read "no run yet".

Press **Start** and the video card updates frame by frame. It stays fixed under the toolbar for the whole run. The changing numbers go into their own card below it, a scroll area of fixed height: four compact cards with the frame rate, the real-time factor, the people in view and the IDs created so far, a progress bar, and a log of the last 300 frames, newest first. The IDs created is the number to watch: when it climbs far above the number of people you can see, identities are breaking.

**Stop** ends the run and keeps its results. Two toggles sit next to Start: **Save annotated video** writes an H.264 MP4 you can play and download, and, for a webcam, **Record raw clip** keeps an unannotated copy under `results/dashboard/recordings`, so you can replay every tracker on exactly the same frames in Compare.

When a MOT17 sequence runs to its last frame, the dashboard scores the run against ground truth (IDF1, MOTA, ID switches, recall) and looks up the stored benchmark row for the same sequence, setting and tracker. The KPI cards show the difference. Within 0.01 IDF1 the validation card reports **Validated**. The cached boxes behind the benchmark are rounded to two decimals, so a perfect match is not expected; a larger gap means the setting or the code differs. A run stopped early is scored but not compared.

The tracks of every run can be downloaded as a CSV in MOT format.

### Compare trackers

Compare runs the detector once and replays each selected tracker on the same boxes, which is how the benchmark compares them (D004). For clips longer than 30 seconds a slider limits how much is used. Changing only the list of trackers reuses the cached detections.

The KPI cards give each tracker's IDF1 against the IoU matcher, the naive baseline. Two cards side by side answer "Which tracker keeps identities best?" and "Can each one keep pace with the video?", with the trackers in the same order on both so the rows line up. On any clip other than MOT17 there is no ground truth, so the first card counts IDs created, which is only a hint: a tracker that misses people also creates fewer IDs. A viewer shows the same frame through two trackers; drag the slider to watch an ID survive in one and break in the other. A table closes the page with every metric.

Compare needs a file or a sequence. For a camera test, record a raw clip in Live run first.

### Experiment results

This page reads the `metrics.csv` files the benchmark wrote under `results/mot17` and needs no GPU. The KPI cards give the mean held-out IDF1 of each tracker against the IoU matcher. The sweep card plots IDF1 (or MOTA, ID switches, real-time factor) against the real-time factor for every setting tried on MOT17-09, with a dashed line at real time and the frozen setting ringed. The held-out card shows the mean per camera type on one shared axis, and the last card names the winner of each sequence in a Best column. If the folder is empty, run `scripts/reproduce.ps1` first.

### How it works

What an ID means, five experiments to try, a key to the colours, the four trackers and the limits below.

## Design

AssetIQ is an inspection tool, so the dashboard borrows from the places inspectors already work: workshop tools, safety signage and quality checklists. Safety signs follow ISO 3864-1, where red means danger or stop, yellow means caution and green means a safe condition, so those meanings arrive already learned. A colour means one thing everywhere, and every judgement is said three times: in colour, with an arrow or a symbol, and in a word.

A first version used a fintech palette (navy, blue, emerald and rose), the same one as another project in this portfolio. Its psychology was right for money, where blue means trust and green and red mean gains and losses, but it said nothing about inspection. The palette below replaces it (D017).

### Palette

| Role | Colour | Used for | Why |
| --- | --- | --- | --- |
| Graphite | `#1F2937` | Sidebar | Reads as a tool rather than a bank: neutral, industrial, and it recedes behind the content. Light text on it reaches 11.9:1 |
| Teal | `#0D9488` | Primary accent, DeepSORT | Associated with precision and technology, and clearly apart from both blue and the status colours. Goes to the recommended tracker (D013). Buttons and links use the darker `#0F766E`, where white text reaches 5.5:1 |
| Safety amber | `#F59E0B` | Needs review, ByteTrack | The colour of hazard signs and caution tape: look again before you sign. It marks a custom setting and the validation warning, and the fallback tracker. Marks only (2.2:1); text uses `#B45309` |
| Violet | `#7C3AED` | SORT | A fourth series colour that is neither status colour; it stays apart from teal and amber in every colour-vision simulation |
| Red | `#DC2626` | Worse, damage, failure | Reserved for things that went wrong, never decoration. Text uses `#B91C1C` (5.9:1 on its tint) |
| Green | `#16A34A` | Better, validated, pass | The pass mark of a checklist. Text uses `#15803D` (4.8:1 on its tint) |
| Dark grey | `#4B5563` | Captions, axis labels | Quiet but readable, 6.9:1 on the page background |
| Light grey | `#A8B0BC` | Benchmarks, the IoU baseline, rules | Grey says "reference", not "result". Marks only |
| Soft grey | `#F3F4F6` | Page background | Lets the white cards, with a soft shadow, stand out without borders |

Red and green are kept for status, so no tracker uses them, and a red bar can only mean a worse result. The four tracker colours were checked with a palette validator that simulates protanopia, deuteranopia and tritanopia: teal, amber and violet stay at least 13.6 apart (ΔE in OKLab, where 8 is the usual floor), and the grey baseline at least 12.5 from all of them. Blue and indigo were tried for SORT first and fell to 6.3 against teal for tritanopes. Red and green sit only 5.0 apart for a deuteranope, the strongest argument for never letting them carry meaning alone.

### Colour never works alone

WCAG 2.2 success criterion 1.4.1 asks that colour is never the only way information is shown. So every comparison chip reads like `▲ better +0.021` or `▼ worse -0.014`: the arrow follows the sign of the change, the word gives the judgement, the colour repeats it. For ID switches, where lower is better, a drop shows `▼ better`. The status block uses ● and ○ with words, the settings note ● (frozen) and ■ (custom) with words, and the winners table names the winner in a Best column instead of highlighting a cell. Text stays at AA contrast (4.5:1) or above; the bright colours that fail it on white appear only as bars, dots and borders, and darker shades carry the text.

### Charts

Charts have no frame, no axis lines or ticks, a light horizontal grid in `#E5E7EB`, grey labels, and value labels on bars, which also relieve the low contrast of amber and grey bars. When charts are compared they share an axis or an order: the two Compare charts list the trackers identically, and the held-out chart puts every camera group on one axis. A dashed rule marks real time wherever speed is shown.

### How it is set up

- `.streamlit/config.toml` holds the theme: primary colour, background, text, borders, the green and red Streamlit uses for its own deltas, the chart colours, and a `[theme.sidebar]` section for the graphite sidebar. The sidebar uses a lighter teal, `#2DD4BF` (7.9:1 on graphite), so selected controls stay visible.
- `PALETTE` in `src/assetiq/dashboard_theme.py` repeats those values for Python. The Altair charts, the KPI cards and the badges all read from it, so a colour is changed in two places at most: the constant and the config file.
- The only CSS is a short block in the same module: the background, the card shadow (cards are containers whose key starts with `card`), and the KPI and chip styles.
- The logo, the sidebar mark and the favicon are SVG files in `app/assets/`.

### Sources

- Smashing Magazine, [The Psychology of Color in UX and Digital Products](https://www.smashingmagazine.com/2025/08/psychology-color-ux-design-digital-products/) (2025): colour associations in product design, and why colour meaning must be backed by other cues.
- ISO 3864-1, Graphical symbols: safety colours and safety signs: red for danger, yellow for caution, green for a safe condition.
- W3C, [Understanding Success Criterion 1.4.1: Use of Color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html) (WCAG 2.2).
- Streamlit documentation: [configuration](https://docs.streamlit.io/develop/concepts/configuration), [theming](https://docs.streamlit.io/develop/concepts/configuration/theming), [file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) and [st.navigation](https://docs.streamlit.io/develop/api-reference/navigation/st.navigation).

## Five checks worth running

1. **Validation.** MOT17, MOT17-09, SORT, frozen setting, run to the end. Expect IDF1 close to 0.598 and the Validated message.
2. **Your own ID.** Webcam, DeepSORT. Walk around: your ID should hold. Cover the lens for under a second: it should come back.
3. **Two people.** A second person gets a new ID. Cross paths, then compare SORT with DeepSORT on a recorded clip.
4. **Leaving.** Step out for five seconds and you return with a new ID, whichever tracker runs. Raise the lost-track memory and try again.
5. **Moving camera.** Compare on MOT17-13. The IoU matcher creates far more IDs than the others.

## Files it writes

Everything goes under `results/dashboard/`, which `.gitignore` already excludes:

| Folder | Contents |
| --- | --- |
| `uploads/` | Uploaded clips, named by a hash of their content so a second upload reuses the file |
| `recordings/` | Raw webcam clips, listed under Video file, My recordings |
| `outputs/` | Annotated H.264 videos from Live run |

## How it is built

| File | Role |
| --- | --- |
| `app/dashboard.py` | Entry point: page config, theme CSS, logo, navigation, status block |
| `app/ui.py` | Shared pieces: cached models, sidebar controls, cards, KPI rows, chart rendering |
| `app/views/` | One file per page: `live.py`, `compare.py`, `experiments.py`, `guide.py` |
| `app/assets/` | SVG logo, mark and favicon |
| `src/assetiq/engine.py` | Sources (sequence, file, webcam), the person detector, the tracking engine, detect-once replays |
| `src/assetiq/dashboard_data.py` | Sequence discovery, metric loading, held-out summaries, ground-truth scoring, H.264 writer |
| `src/assetiq/dashboard_theme.py` | `PALETTE`, benchmark comparisons, KPI and badge markup, chart defaults, CSS |
| `.streamlit/config.toml` | Theme, 2 GB upload limit, Deploy button hidden |
| `tests/test_dashboard.py` | Headless check that every page renders, and that comparisons carry an arrow and a word |

YOLO and the appearance model load once per process and are shared by every run and page. A live run keeps its state in the Streamlit session, so Stop can end it cleanly.

The pages are declared with `st.navigation` in `app/dashboard.py`, which is what allows the sidebar sections. They live in `app/views/` rather than `app/pages/` on purpose: Streamlit treats a `pages/` folder next to the entry script as an older, automatic kind of multipage app, and the name would suggest that mechanism is in use. Anything that computes a number stays in the `assetiq` package; the files under `app/` only lay it out.

The app lives in `app/` rather than at the repository root. Streamlit does not care where the script is, but the repository does: `src/assetiq` stays a library with no interface code in it and the root stays limited to project files. `.streamlit/config.toml` has to stay at the root, because Streamlit reads it from the folder the command runs in, not from the script's folder.

To check the pages without a browser:

```powershell
& $py -m pytest tests/test_dashboard.py
```

The test draws each page with Streamlit's AppTest. It never presses Start or Run, so it needs no GPU and loads no model.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| No camera found at index 0 | Close other apps using the camera (Teams, Zoom, the Camera app), or try index 1 |
| The status block says CPU only | `torch.cuda.is_available()` is False in this venv; reinstall the CUDA build of torch |
| No sequences found | MOT17 is not under `data/raw/mot17/MOT17/train`; see `data/README.md` |
| No benchmark results | Run `scripts/reproduce.ps1`, or start the dashboard from the repository root |
| IDF1 off by more than 0.01 | Check that the settings note shows ● frozen and the run reached the last frame |
| Default Streamlit colours | The command did not run from the repository root, so `.streamlit/config.toml` was not read |

## Limits

- The detector is COCO-pretrained YOLO11n and finds people only. Damage detection belongs to the vehicle phase.
- DeepSORT's appearance model is an ImageNet ResNet-18 that was never trained to tell people apart, so its results are a lower bound (D009, D013).
- This is short-term tracking. Anyone gone longer than the lost-track memory comes back as a new ID.
- Speeds depend on the machine. The figures in `docs/evaluation.md` come from the RTX 3060 laptop.
