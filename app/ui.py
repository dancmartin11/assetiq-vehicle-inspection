"""
Shared pieces of the dashboard pages: cached resources, the sidebar, cards and charts.

The numbers and decisions live in the assetiq package; this module only lays
them out, so every page looks and behaves the same way.
"""

# Import standard libraries
import hashlib
from pathlib import Path

# Import libraries for the interface, charts and data manipulation
import altair as alt
import pandas as pd
import streamlit as st

# Import custom assetiq modules
from assetiq.dashboard_data import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RESULTS_ROOT,
    METHOD_LABELS,
    discover_sequences,
    load_all_metrics,
)
from assetiq.dashboard_theme import CSS, NO_BENCHMARK, PALETTE, TRACKER_COLORS, Direction, altair_config, kpi_card_html
from assetiq.engine import (
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_AGE_S,
    DEFAULT_MODEL,
    DEFAULT_STRIDE,
    VIDEO_SUFFIXES,
    EngineConfig,
    PersonDetector,
    default_device,
    load_embedder,
)

APP_DIR = Path(__file__).parent
ASSETS = APP_DIR / 'assets'
DASHBOARD_ROOT = Path('results') / 'dashboard'
UPLOAD_DIR = DASHBOARD_ROOT / 'uploads'
RECORDING_DIR = DASHBOARD_ROOT / 'recordings'
OUTPUT_DIR = DASHBOARD_ROOT / 'outputs'

METHODS = list(METHOD_LABELS)
METHOD_HELP = {
    'iou': 'Links a box to the track it overlaps most. No motion model, the naive baseline.',
    'sort': 'A Kalman filter predicts where each person moves next. Best on fixed cameras in development.',
    'deepsort': 'Adds what each person looks like. Best on every moving-camera sequence.',
    'bytetrack': 'Gives weak, low-score boxes a second chance. Best on static held-out scenes.',
}
TRACKER_ORDER = [METHOD_LABELS[method] for method in METHODS]
PENDING = Direction('no run yet', '–', PALETTE['benchmark'], PALETTE['neutral_text'], PALETTE['neutral_tint'])

# Session keys that must survive a visit to a page that does not draw their widgets
PERSISTENT_KEYS = ['source_kind', 'file_origin', 'recording', 'mot_sequence', 'camera_index', 'mirror', 'method',
                   'imgsz', 'stride', 'conf', 'max_age_s']
DEFAULTS = {
    'source_kind': 'Video file',
    'file_origin': 'Upload',
    'camera_index': 0,
    'mirror': True,
    'method': 'sort',
    'imgsz': DEFAULT_IMGSZ,
    'stride': DEFAULT_STRIDE,
    'conf': DEFAULT_CONF,
    'max_age_s': DEFAULT_MAX_AGE_S,
    'uploaded_path': None,
    'uploaded_label': None,
    'live_running': False,
    'live': None,
    'live_result': None,
    'compare': None,
}

# Models loaded in this process, for the status block
LOADED: set[str] = set()


# Shared, expensive resources: loaded once per process, reused by every run and page

@st.cache_resource(show_spinner = 'Loading YOLO...')
def get_detector(model: str, device: str) -> PersonDetector:
    detector = PersonDetector(model, device)
    LOADED.add('detector')
    return detector


@st.cache_resource(show_spinner = 'Loading the appearance model...')
def get_embedder(device: str):
    embedder = load_embedder(device)
    LOADED.add('embedder')
    return embedder


@st.cache_resource(show_spinner = False)
def get_device() -> tuple[str, str]:
    """
    Return the device id for YOLO and a short label for the status block.
    """
    device = default_device()
    if device == 'cpu':
        return device, 'CPU only'
    import torch

    return device, torch.cuda.get_device_name(0)


@st.cache_data(show_spinner = False, ttl = 60)
def get_sequences(data_root: str = str(DEFAULT_DATA_ROOT)) -> pd.DataFrame:
    return discover_sequences(Path(data_root))


@st.cache_data(show_spinner = False, ttl = 60)
def get_metrics(results_root: str = str(DEFAULT_RESULTS_ROOT)) -> pd.DataFrame:
    return load_all_metrics(Path(results_root))


def init_state() -> None:
    """
    Create missing session keys, and keep widget values alive across pages.
    """
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    # Streamlit drops a widget's key when a page does not draw it; writing it back keeps the choice
    for key in PERSISTENT_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def inject_css() -> None:
    st.html(CSS)


def method_label(method: str) -> str:
    return METHOD_LABELS[method]


def page_header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def card(key: str, question: str, how_to_read: str):
    """
    A white card answering one question, with a one-line hint on how to read it.
    """
    container = st.container(key = f'card-{key}')
    with container:
        st.markdown(f'#### {question}')
        st.html(f'<div class="aiq-how">{how_to_read}</div>')

    return container


def kpi_row(cards: list[dict]) -> None:
    """
    Draw KPI cards side by side; each dict holds the kpi_card_html arguments.
    """
    for column, spec in zip(st.columns(len(cards)), cards):
        with column:
            st.html(kpi_card_html(**spec))


def pending_kpis(labels: list[str]) -> list[dict]:
    return [{'label': label, 'value': '—', 'direction': PENDING} for label in labels]


def tracker_scale() -> alt.Scale:
    return alt.Scale(domain = TRACKER_ORDER, range = [TRACKER_COLORS[method] for method in METHODS])


def show_chart(chart: alt.TopLevelMixin) -> None:
    """
    Render an Altair chart with the dashboard's own chart theme.
    """
    st.altair_chart(chart.configure(**altair_config()), width = 'stretch', theme = None)


def save_upload(upload) -> Path:
    """
    Write an uploaded file once, named by its content hash so re-uploads reuse it.
    """
    data = upload.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:10]
    path = UPLOAD_DIR / f'{Path(upload.name).stem}_{digest}{Path(upload.name).suffix.lower()}'
    if not path.is_file():
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(data)

    return path


def reset_settings() -> None:
    st.session_state.imgsz = DEFAULT_IMGSZ
    st.session_state.stride = DEFAULT_STRIDE
    st.session_state.conf = DEFAULT_CONF
    st.session_state.max_age_s = DEFAULT_MAX_AGE_S


def track_controls() -> dict:
    """
    Draw source, tracker and settings in the sidebar, and return the choice.
    """
    running = st.session_state.live_running
    device, _ = get_device()

    with st.session_state['_controls_slot']:
        st.markdown('**Source**')
        kind = st.segmented_control('Source type', ['Video file', 'MOT17', 'Webcam'], key = 'source_kind',
                                    disabled = running, label_visibility = 'collapsed') or 'Video file'
        source = {'kind': kind, 'location': None, 'mirror': False, 'label': None}

        if kind == 'Video file':
            recordings = sorted(RECORDING_DIR.glob('*.mp4'), reverse = True)
            origin = 'Upload'
            if recordings:
                origin = st.radio('From', ['Upload', 'My recordings'], key = 'file_origin', horizontal = True,
                                  disabled = running)
            if origin == 'Upload':
                upload = st.file_uploader('Video file', type = [suffix.lstrip('.') for suffix in VIDEO_SUFFIXES],
                                          help = 'Files stay on this computer, under results/dashboard.',
                                          disabled = running)
                if upload is not None:
                    st.session_state.uploaded_path = str(save_upload(upload))
                    st.session_state.uploaded_label = upload.name
                if st.session_state.uploaded_path:
                    source['location'] = st.session_state.uploaded_path
                    source['label'] = st.session_state.uploaded_label
                    st.caption(f'Using {st.session_state.uploaded_label}')
            else:
                if st.session_state.get('recording') not in [str(path) for path in recordings]:
                    st.session_state.recording = str(recordings[0])
                chosen = st.selectbox('Recording', [str(path) for path in recordings], key = 'recording',
                                      format_func = lambda path: Path(path).stem, disabled = running)
                source['location'] = chosen
                source['label'] = Path(chosen).stem

        elif kind == 'MOT17':
            df_sequences = get_sequences()
            if df_sequences.empty:
                st.info(f'No sequences under `{DEFAULT_DATA_ROOT}`.')
            else:
                labels = {row.sequence: f'{row.sequence} · {row.camera} · {row.split}' for row in df_sequences.itertuples()}
                if st.session_state.get('mot_sequence') not in labels:
                    st.session_state.mot_sequence = list(labels)[0]
                chosen = st.selectbox('Sequence', list(labels), key = 'mot_sequence', format_func = labels.get,
                                      disabled = running, help = 'Ground truth exists, so runs are scored.')
                row = df_sequences.set_index('sequence').loc[chosen]
                source['location'] = row['path']
                source['label'] = chosen
                st.caption(f'{row["frames"]} frames at {row["fps"]:.0f} FPS')

        else:
            index = st.number_input('Camera index', min_value = 0, max_value = 9, step = 1, key = 'camera_index',
                                    disabled = running, help = '0 is the built-in camera; try 1 for an external one.')
            source['mirror'] = st.toggle('Mirror view', key = 'mirror', disabled = running)
            source['location'] = str(index)
            source['label'] = f'Camera {index}'

        st.markdown('**Tracker**')
        method = st.radio('Tracker', METHODS, key = 'method', format_func = method_label,
                          captions = [METHOD_HELP[method] for method in METHODS], disabled = running,
                          label_visibility = 'collapsed')

        changed = (st.session_state.imgsz, st.session_state.stride, st.session_state.conf, st.session_state.max_age_s) != (
            DEFAULT_IMGSZ, DEFAULT_STRIDE, DEFAULT_CONF, DEFAULT_MAX_AGE_S)
        st.markdown('**Settings**')
        # Amber marks a choice to review, green the benchmark setting; the symbol and words say the same
        if changed:
            st.html(f'<div class="aiq-note"><span style="color:{PALETTE["review"]}">■</span> '
                    'Custom setting, not comparable with the benchmark</div>')
        else:
            st.html(f'<div class="aiq-note"><span style="color:{PALETTE["positive"]}">●</span> '
                    'Frozen benchmark setting (D012): 960 px, stride 2</div>')
        with st.expander('Detector and tracker'):
            st.select_slider('Input size (px)', options = [320, 640, 960, 1280], key = 'imgsz', disabled = running,
                             help = 'Larger finds small, distant people but costs time.')
            st.slider('Frame stride', 1, 4, key = 'stride', disabled = running,
                      help = 'Process every n-th frame. 2 halves the work.')
            st.slider('Detector score floor', 0.05, 0.5, step = 0.05, key = 'conf', disabled = running,
                      help = 'Boxes below this are dropped. ByteTrack relies on weak boxes, so keep it low.')
            st.slider('Lost-track memory (s)', 0.5, 5.0, step = 0.5, key = 'max_age_s', disabled = running,
                      help = 'How long a person can vanish and still get the same ID back (D010).')
            st.button('Reset to frozen setting', on_click = reset_settings, disabled = running or not changed,
                      width = 'stretch')
        st.divider()

    config = EngineConfig(
        method = method,
        model = DEFAULT_MODEL,
        imgsz = st.session_state.imgsz,
        conf = st.session_state.conf,
        stride = st.session_state.stride,
        max_age_s = st.session_state.max_age_s,
        device = device,
    )

    return {'source': source, 'config': config}


def status_block() -> str:
    """
    Markup listing what is loaded; every line has a symbol and a word, never colour alone.
    """
    device, device_label = get_device()
    df_sequences = get_sequences()
    df_metrics = get_metrics()

    def line(ok: bool, name: str, detail: str) -> str:
        symbol, color = ('●', PALETTE['positive']) if ok else ('○', PALETTE['benchmark'])
        return f'<span style="color:{color}">{symbol}</span> <b>{name}</b> · {detail}<br>'

    rows = [
        line(device != 'cpu', 'Device', device_label if device != 'cpu' else 'CPU only, a few FPS'),
        line('detector' in LOADED, 'YOLO11n', 'loaded' if 'detector' in LOADED else 'loads on first run'),
        line('embedder' in LOADED, 'Appearance model', 'loaded' if 'embedder' in LOADED else 'loads for DeepSORT'),
        line(not df_sequences.empty, 'MOT17', f'{len(df_sequences)} sequences' if not df_sequences.empty else 'not found'),
        line(not df_metrics.empty, 'Benchmark', f'{len(df_metrics)} stored runs' if not df_metrics.empty else 'none yet'),
    ]

    return '<div class="aiq-status"><b>Status</b><br>' + ''.join(rows) + '</div>'


def legend_html() -> str:
    """
    Tracker colour key with names, for captions under charts.
    """
    items = [f'<span class="aiq-swatch" style="background:{TRACKER_COLORS[m]}"></span>{METHOD_LABELS[m]}' for m in METHODS]
    return '<div class="aiq-how">' + ' &nbsp; '.join(items) + '</div>'


def no_benchmark_kpi(label: str, value: str) -> dict:
    return {'label': label, 'value': value, 'direction': NO_BENCHMARK}
