"""
Data helpers for the Streamlit dashboard, kept apart from the page so they can be tested without a browser.

Everything here reads files the benchmark already wrote, finds MOT17 sequences on
disk, scores a run against ground truth, or writes a video a browser can play.
"""

# Import standard libraries
import re
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd

# Import custom assetiq modules
from assetiq.mot import load_sequence_info
from assetiq.summary import CAMERA, DEV_SEQUENCE
from assetiq.visualization import draw_header, draw_tracks

DEFAULT_DATA_ROOT = Path('data') / 'raw' / 'mot17' / 'MOT17' / 'train'
DEFAULT_RESULTS_ROOT = Path('results') / 'mot17'

# Display order shared by every chart and table
METHOD_LABELS = {
    'iou': 'IoU matcher',
    'sort': 'SORT',
    'deepsort': 'DeepSORT',
    'bytetrack': 'ByteTrack',
}

# Run names look like yolo11n_960_fp32_s2/sort
RUN_PATTERN = re.compile(r'^(?P<model>[^_]+)_(?P<imgsz>\d+)_(?P<precision>fp16|fp32)_s(?P<stride>\d+)/(?P<method>\w+)$')


def sequence_short_name(name: str) -> str:
    """
    Turn MOT17-09-FRCNN into MOT17-09.
    """
    return '-'.join(name.split('-')[:2])


def discover_sequences(data_root: Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """
    List the MOT17 sequences on disk, one detector variant each, with camera and split.

    Returns:
        Columns sequence, path, frames, fps, camera, split; empty when none are found.
    """

    rows = []
    seen = set()
    for seqinfo in sorted(Path(data_root).glob('MOT17-*/seqinfo.ini')):
        short = sequence_short_name(seqinfo.parent.name)
        # The three detector variants share frames and ground truth, so one is enough
        if short in seen:
            continue
        seen.add(short)
        info = load_sequence_info(seqinfo.parent)
        rows.append({
            'sequence': short,
            'path': str(seqinfo.parent),
            'frames': info.length,
            'fps': info.frame_rate,
            'camera': CAMERA.get(short, 'unknown'),
            'split': 'dev' if short == DEV_SEQUENCE else 'held-out',
        })

    return pd.DataFrame(rows, columns = ['sequence', 'path', 'frames', 'fps', 'camera', 'split'])


def load_all_metrics(results_root: Path = DEFAULT_RESULTS_ROOT) -> pd.DataFrame:
    """
    Stack every metrics.csv the benchmark wrote, with the run name split into its settings.

    Returns:
        One row per sequence, setting and tracker; empty when no results exist.
    """

    frames = []
    for path in sorted(Path(results_root).glob('MOT17-*/metrics.csv')):
        frames.append(pd.read_csv(path).assign(sequence = path.parent.name))
    if not frames:
        return pd.DataFrame()

    df_all = pd.concat(frames, ignore_index = True)
    df_settings = df_all['run'].str.extract(RUN_PATTERN)
    df_all['config'] = df_all['run'].str.split('/').str[0]
    df_all['imgsz'] = df_settings['imgsz'].astype(int)
    df_all['precision'] = df_settings['precision']
    df_all['stride'] = df_settings['stride'].astype(int)
    df_all['camera'] = df_all['sequence'].map(CAMERA)
    df_all['split'] = np.where(df_all['sequence'] == DEV_SEQUENCE, 'dev', 'held-out')
    df_all['tracker'] = df_all['method'].map(METHOD_LABELS)

    return df_all


def setting_label(row: pd.Series) -> str:
    """
    Short label for a detector setting, such as '960 px, stride 2' or '640 px FP16'.
    """
    label = f'{row["imgsz"]} px'
    if row['precision'] == 'fp16':
        label += ' FP16'
    if row['stride'] > 1:
        label += f', stride {row["stride"]}'
    return label


def held_out_means(df_all: pd.DataFrame, config: str) -> pd.DataFrame:
    """
    Mean metrics per tracker on the held-out sequences, overall and per camera type.

    Returns:
        Columns camera ('static', 'moving' or 'all held-out'), method, tracker and the metric means;
        empty when the configuration has no held-out runs.
    """

    metrics = ['idf1', 'mota', 'num_switches', 'realtime_factor']
    df_held = df_all[(df_all['split'] == 'held-out') & (df_all['config'] == config)] if not df_all.empty else df_all
    if df_held.empty:
        return pd.DataFrame(columns = ['camera', 'method', 'tracker'] + metrics)
    df_camera = df_held.groupby(['camera', 'method'], as_index = False)[metrics].mean()
    df_overall = df_held.groupby('method', as_index = False)[metrics].mean().assign(camera = 'all held-out')
    df_means = pd.concat([df_camera, df_overall], ignore_index = True)
    df_means['tracker'] = df_means['method'].map(METHOD_LABELS)

    return df_means


def winners_by_sequence(df_held: pd.DataFrame, metric: str, lower_is_better: bool = False) -> pd.DataFrame:
    """
    One row per held-out sequence with each tracker's value and the name of the winner.
    """
    df_table = df_held.pivot_table(index = ['sequence', 'camera'], columns = 'tracker', values = metric).reset_index()
    trackers = [label for label in METHOD_LABELS.values() if label in df_table.columns]
    values = df_table[trackers]
    df_table['Best'] = values.idxmin(axis = 1) if lower_is_better else values.idxmax(axis = 1)

    return df_table[['sequence', 'camera'] + trackers + ['Best']]


def benchmark_row(df_all: pd.DataFrame, sequence: str, run: str) -> pd.Series | None:
    """
    Return the stored benchmark row for one sequence and run, or None.
    """
    if df_all.empty:
        return None
    df_match = df_all[(df_all['sequence'] == sequence) & (df_all['run'] == run)]

    return None if df_match.empty else df_match.iloc[0]


def score_run(sequence_dir: Path, df_tracks: pd.DataFrame, frames: list[int]) -> dict:
    """
    Score tracks against MOT17 ground truth over the processed frames only.
    """
    from assetiq.evaluation import evaluate_tracks
    from assetiq.mot import load_ground_truth

    df_gt = load_ground_truth(Path(sequence_dir))

    return evaluate_tracks(df_gt, df_tracks, frames, name = 'dashboard')


def tracks_to_corners(df_frame: pd.DataFrame) -> np.ndarray:
    """
    Convert MOT-format rows (1-based x, y, w, h) to 0-based x1, y1, x2, y2.
    """
    x1 = df_frame['x'].to_numpy() - 1.0
    y1 = df_frame['y'].to_numpy() - 1.0

    return np.column_stack([x1, y1, x1 + df_frame['w'].to_numpy(), y1 + df_frame['h'].to_numpy()])


def annotate(image: np.ndarray, corners: np.ndarray, track_ids: np.ndarray, status: str, width: int | None = None) -> np.ndarray:
    """
    Draw tracks and a status line on a copy of a BGR frame, optionally resized to a display width.
    """
    canvas = image.copy()
    draw_tracks(canvas, corners, track_ids)
    draw_header(canvas, status)
    if width is not None and canvas.shape[1] > width:
        scale = width / canvas.shape[1]
        canvas = cv2.resize(canvas, None, fx = scale, fy = scale, interpolation = cv2.INTER_AREA)

    return canvas


def to_rgb(image: np.ndarray) -> np.ndarray:
    """
    BGR to RGB, for st.image.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BrowserVideoWriter:
    """
    Write H.264 MP4 that browsers play, through the ffmpeg binary bundled with imageio-ffmpeg.

    OpenCV's own writer on Windows only offers mp4v here, which st.video cannot play.
    Frames are resized to even dimensions, which yuv420p requires.
    """

    def __init__(self, path: Path, fps: float, width: int) -> None:
        import imageio_ffmpeg

        self.path = Path(path)
        self.path.parent.mkdir(parents = True, exist_ok = True)
        self.fps = fps
        self.width = width - width % 2
        self._imageio_ffmpeg = imageio_ffmpeg
        self._writer = None
        self._size = None

    def write(self, image: np.ndarray) -> None:
        """
        Append one BGR frame.
        """
        if self._writer is None:
            height = round(image.shape[0] * self.width / image.shape[1])
            self._size = (self.width, height - height % 2)
            self._writer = self._imageio_ffmpeg.write_frames(
                str(self.path),
                self._size,
                fps = self.fps,
                codec = 'libx264',
                pix_fmt_out = 'yuv420p',
                macro_block_size = 2,
                ffmpeg_log_level = 'error',
            )
            self._writer.send(None)
        frame = cv2.resize(image, self._size, interpolation = cv2.INTER_AREA)
        self._writer.send(np.ascontiguousarray(to_rgb(frame)))

    def close(self) -> Path | None:
        """
        Finish the file; returns its path, or None if no frame was written.
        """
        if self._writer is None:
            return None
        self._writer.close()
        self._writer = None

        return self.path
