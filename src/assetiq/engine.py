"""
One detect-and-track loop shared by the live demo and the dashboard.

The benchmark replays cached detections, which is right for a fair comparison
but not for a camera. This module runs YOLO and a tracker on each new frame,
times both, and keeps the tracks so a run on a MOT17 sequence can still be
scored against ground truth. live.py and the Streamlit dashboard both call it,
so the numbers they show come from the same code.
"""

# Import standard libraries
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Import custom assetiq modules
from assetiq.detection import COCO_PERSON_CLASS
from assetiq.mot import load_sequence_info
from assetiq.tracking import EMPTY_OUTPUT, TRACK_COLUMNS, build_tracker, replay_tracker

# The frozen setting from D012, and the lost-track lifetime from D010
DEFAULT_MODEL = 'yolo11n.pt'
DEFAULT_IMGSZ = 960
DEFAULT_STRIDE = 2
DEFAULT_CONF = 0.1
DEFAULT_MAX_AGE_S = 1.0

# Most webcams, and some files, report 0 FPS through OpenCV
FALLBACK_FPS = 30.0

# Weight of the newest frame in the smoothed frame rate shown on screen
FPS_SMOOTHING = 0.1

VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm')


@dataclass(frozen = True)
class EngineConfig:
    """
    Detector and tracker settings for one run; defaults are the frozen setting.
    """
    method: str = 'sort'
    model: str = DEFAULT_MODEL
    imgsz: int = DEFAULT_IMGSZ
    conf: float = DEFAULT_CONF
    stride: int = DEFAULT_STRIDE
    max_age_s: float = DEFAULT_MAX_AGE_S
    device: str = '0'

    @property
    def run_name(self) -> str:
        """
        Name the benchmark uses for this detector and stride, such as yolo11n_960_fp32_s2.
        """
        return f'{Path(self.model).stem}_{self.imgsz}_fp32_s{self.stride}'


def default_device() -> str:
    """
    Return '0' when a CUDA GPU is available, otherwise 'cpu'.
    """
    import torch

    return '0' if torch.cuda.is_available() else 'cpu'


def open_webcam(index: int) -> cv2.VideoCapture:
    """
    Open a local camera by its index, 0 being the default camera.

    Raises:
        FileNotFoundError: If no camera answers at that index.
    """

    # DirectShow opens Windows webcams faster and more reliably than the default backend
    backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        raise FileNotFoundError(f'No camera found at index {index}')

    return capture


class FrameStream:
    """
    A MOT17 sequence folder, a video file or a webcam, read as 1-based BGR frames.

    Attributes:
        kind: 'sequence', 'file' or 'webcam'.
        name: Display name.
        frame_rate: Source frames per second.
        length: Number of frames, or None for a webcam.
        width: Frame width in pixels.
        height: Frame height in pixels.
        sequence_dir: The MOT17 folder when ground truth exists, else None.
    """

    def __init__(self, location: str | Path, mirror: bool = False) -> None:

        self.mirror = mirror
        self.sequence_dir = None
        self._info = None
        self._capture = None

        # A bare number means a camera index, anything else is a path
        if str(location).isdigit():
            self.kind = 'webcam'
            self._capture = open_webcam(int(location))
            self.name = f'webcam {location}'
            self.length = None
        elif Path(location).is_dir():
            self.kind = 'sequence'
            self._info = load_sequence_info(Path(location))
            self.name = self._info.name
            self.length = self._info.length
            self.frame_rate = self._info.frame_rate
            self.width = self._info.width
            self.height = self._info.height
            if (Path(location) / 'gt' / 'gt.txt').is_file():
                self.sequence_dir = Path(location)
            return
        else:
            self.kind = 'file'
            self._capture = cv2.VideoCapture(str(location))
            if not self._capture.isOpened():
                raise FileNotFoundError(f'Cannot open video {location}')
            self.name = Path(location).stem
            frame_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self.length = frame_count if frame_count > 0 else None

        self.frame_rate = self._capture.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _finish(self, image: np.ndarray | None) -> np.ndarray | None:
        if image is not None and self.mirror:
            image = cv2.flip(image, 1)
        return image

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        """
        Yield (frame number, image) pairs from the first frame to the end.
        """
        if self.kind == 'sequence':
            for frame in range(1, self.length + 1):
                yield frame, self._finish(cv2.imread(str(self._info.frame_path(frame))))
            return

        if self.kind == 'file':
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame = 1
        while True:
            ok, image = self._capture.read()
            if not ok:
                return
            yield frame, self._finish(image)
            frame += 1

    def read(self, frame: int) -> np.ndarray:
        """
        Return one frame by number, for replays and the frame viewer.

        Reading forward is cheap; jumping back seeks, which is slower but exact
        enough for viewing.

        Raises:
            ValueError: For a webcam, which cannot go back in time.
            IndexError: If the frame cannot be read.
        """

        if self.kind == 'webcam':
            raise ValueError('A webcam stream has no random access')
        if self.kind == 'sequence':
            image = cv2.imread(str(self._info.frame_path(frame)))
        else:
            # Seek only when the capture is not already positioned on this frame
            if int(self._capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame - 1:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
            ok, image = self._capture.read()
            image = image if ok else None
        if image is None:
            raise IndexError(f'Cannot read frame {frame} of {self.name}')

        return self._finish(image)

    def release(self) -> None:
        """
        Close the underlying capture, if any.
        """
        if self._capture is not None:
            self._capture.release()


class PersonDetector:
    """
    YOLO restricted to the COCO person class, returning 0-based x1, y1, x2, y2, score rows.
    """

    def __init__(self, model: str = DEFAULT_MODEL, device: str = '0') -> None:
        self.model = YOLO(model)
        self.device = device
        self._warm = False

    def __call__(self, image: np.ndarray, imgsz: int = DEFAULT_IMGSZ, conf: float = DEFAULT_CONF) -> np.ndarray:
        """
        Detect people in one BGR frame; returns an (n, 5) array.
        """
        predict_kwargs = {
            'imgsz': imgsz,
            'conf': conf,
            'classes': [COCO_PERSON_CLASS],
            'device': self.device,
            'verbose': False,
        }

        # One warm-up pass keeps CUDA setup out of the first measurement
        if not self._warm:
            self.model.predict(image, **predict_kwargs)
            self._warm = True

        result = self.model.predict(image, **predict_kwargs)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()[:, None]

        return np.hstack([boxes, scores]) if len(boxes) else EMPTY_OUTPUT


def load_embedder(device: str):
    """
    Build DeepSORT's appearance model; imported lazily because it loads torchvision.
    """
    from assetiq.appearance import ResNetEmbedder

    return ResNetEmbedder(device = device)


@dataclass
class StepResult:
    """
    What one processed frame produced: tracks as x1, y1, x2, y2, id rows, and timings.
    """
    frame: int
    tracks: np.ndarray
    num_detections: int
    det_ms: float
    track_ms: float

    @property
    def fps(self) -> float:
        return 1000.0 / max(self.det_ms + self.track_ms, 1e-6)


@dataclass
class TrackingEngine:
    """
    Detect and track frame by frame with one tracker, keeping running statistics.

    Args:
        config: Detector and tracker settings.
        frame_rate: Source frames per second, used for the lost-track lifetime and the real-time factor.
        detector: A PersonDetector; pass a shared one to avoid reloading YOLO.
        embedder: DeepSORT's appearance model; built on demand when missing.
    """
    config: EngineConfig
    frame_rate: float
    detector: PersonDetector | None = None
    embedder: object | None = None
    track_rows: list = field(default_factory = list)
    ids_seen: set = field(default_factory = set)
    processed: int = 0
    smoothed_fps: float | None = None

    def __post_init__(self) -> None:
        if self.detector is None:
            self.detector = PersonDetector(self.config.model, self.config.device)
        if self.config.method == 'deepsort' and self.embedder is None:
            self.embedder = load_embedder(self.config.device)
        self.tracker = build_tracker(
            self.config.method,
            frame_rate = self.frame_rate,
            stride = self.config.stride,
            max_age_s = self.config.max_age_s,
            embedder = self.embedder,
        )

    def should_process(self, frame: int) -> bool:
        """
        True for the frames the stride keeps: 1, 1 + stride, 1 + 2 * stride, ...
        """
        return (frame - 1) % self.config.stride == 0

    def step(self, frame: int, image: np.ndarray) -> StepResult:
        """
        Detect and track one frame, and update the running statistics.
        """

        # Time the whole step a live system would repeat: detect, then track
        start = time.perf_counter()
        detections = self.detector(image, imgsz = self.config.imgsz, conf = self.config.conf)
        det_done = time.perf_counter()
        tracks = self.tracker.update(detections, image = image)
        track_done = time.perf_counter()

        result = StepResult(
            frame = frame,
            tracks = tracks,
            num_detections = len(detections),
            det_ms = (det_done - start) * 1000.0,
            track_ms = (track_done - det_done) * 1000.0,
        )

        self.processed += 1
        if self.smoothed_fps is None:
            self.smoothed_fps = result.fps
        else:
            self.smoothed_fps = (1 - FPS_SMOOTHING) * self.smoothed_fps + FPS_SMOOTHING * result.fps

        # Keep tracks in MOT format (1-based, width and height) so they can be scored later
        for x1, y1, x2, y2, track_id in tracks:
            self.ids_seen.add(int(track_id))
            self.track_rows.append((frame, int(track_id), x1 + 1.0, y1 + 1.0, x2 - x1, y2 - y1))

        return result

    @property
    def realtime_factor(self) -> float:
        """
        Smoothed processed FPS times the stride, divided by the source FPS (1 or more keeps pace).
        """
        if not self.smoothed_fps:
            return 0.0
        return self.smoothed_fps * self.config.stride / self.frame_rate

    def tracks_frame(self) -> pd.DataFrame:
        """
        All tracks so far in MOT format, with columns TRACK_COLUMNS.
        """
        return pd.DataFrame(self.track_rows, columns = TRACK_COLUMNS)


@dataclass
class DetectionCache:
    """
    Detections for every processed frame of one source, made once and replayed by each tracker.
    """
    dets_by_frame: dict[int, np.ndarray]
    det_ms: dict[int, float]
    frames: list[int]
    frame_rate: float
    stride: int


def detect_once(stream: FrameStream, detector: PersonDetector, config: EngineConfig, *,
                max_frames: int | None = None, progress: Callable[[int, int | None], None] | None = None) -> DetectionCache:
    """
    Run the detector once over a file or sequence, keeping every stride-th frame.

    Args:
        stream: An open FrameStream that is not a webcam.
        detector: Shared PersonDetector.
        config: Supplies imgsz, conf and stride.
        max_frames: Stop after this many source frames, to keep long clips short.
        progress: Called with (frames read, total frames or None) after each processed frame.

    Raises:
        ValueError: For a webcam, which never ends.
    """

    if stream.kind == 'webcam':
        raise ValueError('Detect once needs a file or a sequence, not a webcam')

    total = stream.length if max_frames is None else min(max_frames, stream.length or max_frames)
    dets_by_frame = {}
    det_ms = {}
    for frame, image in stream:
        if total is not None and frame > total:
            break
        if image is None or (frame - 1) % config.stride:
            continue
        start = time.perf_counter()
        dets_by_frame[frame] = detector(image, imgsz = config.imgsz, conf = config.conf)
        det_ms[frame] = (time.perf_counter() - start) * 1000.0
        if progress is not None:
            progress(frame, total)

    return DetectionCache(dets_by_frame, det_ms, sorted(dets_by_frame), stream.frame_rate, config.stride)


def replay(method: str, cache: DetectionCache, *, max_age_s: float = DEFAULT_MAX_AGE_S,
           embedder = None, load_image: Callable[[int], np.ndarray] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Replay one tracker over a DetectionCache, as the benchmark does.

    Returns:
        Tracks in MOT format and a per-frame timing table with det_ms and track_ms.
    """

    tracker = build_tracker(
        method,
        frame_rate = cache.frame_rate,
        stride = cache.stride,
        max_age_s = max_age_s,
        embedder = embedder,
    )
    df_tracks, df_timing = replay_tracker(
        tracker,
        cache.dets_by_frame,
        cache.frames,
        load_image = load_image if method == 'deepsort' else None,
    )
    df_timing['det_ms'] = df_timing['frame'].map(cache.det_ms)

    return df_tracks, df_timing


def summarize_replay(df_tracks: pd.DataFrame, df_timing: pd.DataFrame, cache: DetectionCache) -> dict:
    """
    Ground-truth-free statistics of one replay, comparable across trackers on any video.
    """
    det_ms = df_timing['det_ms'].mean()
    track_ms = df_timing['track_ms'].mean()
    processed_fps = 1000.0 / (det_ms + track_ms)
    if df_tracks.empty:
        lengths = pd.Series(dtype = float)
    else:
        lengths = df_tracks.groupby('track_id').size()

    return {
        'ids_created': int(df_tracks['track_id'].nunique()),
        'tracks_per_frame': len(df_tracks) / max(len(cache.frames), 1),
        'median_track_s': float(lengths.median() * cache.stride / cache.frame_rate) if len(lengths) else 0.0,
        'det_ms': det_ms,
        'track_ms': track_ms,
        'processed_fps': processed_fps,
        'realtime_factor': processed_fps * cache.stride / cache.frame_rate,
    }
