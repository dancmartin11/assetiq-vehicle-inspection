"""
Read MOTChallenge sequences (MOT17 layout), audit them and draw their labels.

MOT files store a box as top-left x, top-left y, width and height in pixels, with 1-based frame numbers and a 1-based pixel origin.
This module keeps thatconvention in every DataFrame it returns. Conversion to 0-based corner coordinates happens only where a box is drawn, matched or tracked.

Run an audit from the repository root:
    python -m assetiq.mot --sequence data/raw/mot17/MOT17/train/MOT17-09-FRCNN
"""

# Import standard libraries
import argparse
import configparser
from dataclasses import dataclass
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd

# Constants for MOT17 classes and columns
PEDESTRIAN_CLASS = 1
# Matched predictions on these classes are ignored rather than counted as false positives: person on vehicle, static person, distractor, reflection
DISTRACTOR_CLASSES = (2, 7, 8, 12)
CLASS_NAMES = {
    1: 'pedestrian',
    2: 'person on vehicle',
    3: 'car',
    4: 'bicycle',
    5: 'motorbike',
    6: 'non motorized vehicle',
    7: 'static person',
    8: 'distractor',
    9: 'occluder',
    10: 'occluder on ground',
    11: 'occluder full',
    12: 'reflection'
    }
# Columns in MOT17 ground truth files (gt/gt.txt)
GT_COLUMNS = ['frame', 'track_id', 'x', 'y', 'w', 'h', 'consider', 'class_id', 'visibility']
DEFAULT_AUDIT_ROOT = Path('results') / 'audit'


@dataclass(frozen = True)
class SequenceInfo:
    """
    Metadata from a sequence's seqinfo.ini file.
    Attributes:
        name: Sequence name.
        sequence_dir: Path to the sequence folder.
        image_dir: Path to the image folder.
        frame_rate: Frames per second.
        length: Number of frames in the sequence.
        width: Width of the images in pixels.
        height: Height of the images in pixels.
        image_ext: Image file extension (e.g., '.jpg').
    """
    name: str
    sequence_dir: Path
    image_dir: Path
    frame_rate: float
    length: int
    width: int
    height: int
    image_ext: str

    def frame_path(self, frame: int) -> Path:
        """
        Return the image path for a 1-based frame number.
        """
        return self.image_dir / f'{frame:06d}{self.image_ext}'

    def frame_paths(self) -> list[Path]:
        """
        Return all image paths in frame order.
        """
        return [self.frame_path(frame) for frame in range(1, self.length + 1)]


def load_sequence_info(sequence_dir: Path) -> SequenceInfo:
    """
    Parse seqinfo.ini and check that the image folder exists.
    
    Args:
        sequence_dir: Path to the sequence folder.
    Returns:
        SequenceInfo object with metadata.
    Raises:
        FileNotFoundError: If seqinfo.ini or the image folder is missing.
    """
    sequence_dir = Path(sequence_dir)
    ini_path = sequence_dir / 'seqinfo.ini'
    if not ini_path.is_file():
        raise FileNotFoundError(f'Missing seqinfo.ini in {sequence_dir}')

    # Parse the INI file using configparser
    parser = configparser.ConfigParser()
    parser.read(ini_path)
    section = parser['Sequence']
    info = SequenceInfo(
        name = section['name'],
        sequence_dir = sequence_dir,
        image_dir = sequence_dir / section['imDir'],
        frame_rate = float(section['frameRate']),
        length = int(section['seqLength']),
        width = int(section['imWidth']),
        height = int(section['imHeight']),
        image_ext = section['imExt']
        )
    if not info.image_dir.is_dir():
        raise FileNotFoundError(f'Missing image folder {info.image_dir}')
    
    return info


def load_ground_truth(sequence_dir: Path) -> pd.DataFrame:
    """
    Load gt/gt.txt with named columns (MOT17 train sequences only).
    
    Args:
        sequence_dir: Path to the sequence folder.
    Returns:
        DataFrame with columns: frame, track_id, x, y, w, h, consider, class_id, visibility.
    Raises:
        FileNotFoundError: If gt/gt.txt is missing.
    """
    gt_path = Path(sequence_dir) / 'gt' / 'gt.txt'
    if not gt_path.is_file():
        raise FileNotFoundError(f'Missing {gt_path}. Test sequences have no public ground truth.')
    
    return pd.read_csv(gt_path, header = None, names = GT_COLUMNS)


def evaluated_pedestrians(gt: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the rows that standard MOT17 scoring counts.
    
    Args:
        gt: DataFrame with ground truth annotations.
    Returns:
        DataFrame with only pedestrian boxes that are considered for evaluation.
    """
    return gt[(gt['class_id'] == PEDESTRIAN_CLASS) & (gt['consider'] == 1)]


def to_xyxy_zero_based(boxes: pd.DataFrame) -> np.ndarray:
    """
    Convert MOT x, y, w, h (1-based origin) to 0-based x1, y1, x2, y2.
    
    Args:
        boxes: DataFrame with columns x, y, w, h.
    Returns:
        NumPy array with columns x1, y1, x2, y2.
    """
    x1 = boxes['x'].to_numpy(dtype = float) - 1.0
    y1 = boxes['y'].to_numpy(dtype = float) - 1.0
    x2 = x1 + boxes['w'].to_numpy(dtype = float)
    y2 = y1 + boxes['h'].to_numpy(dtype = float)
    
    return np.stack([x1, y1, x2, y2], axis = 1)


def summarize_sequence(info: SequenceInfo, gt: pd.DataFrame) -> dict:
    """
    Return a compact audit of a sequence and its annotations.

    Some numbers are sanity checks rather than descriptions: missing images,
    frames outside the sequence and empty frames should all be zero, and a
    share of boxes crossing the border is normal for people walking out of view.
    
    Args:
        info: SequenceInfo object with metadata.
        gt: DataFrame with ground truth annotations.
    Returns:
        Dictionary with summary statistics about the sequence and its ground truth.
    """
    missing_images = sum(not path.is_file() for path in info.frame_paths())
    pedestrians = evaluated_pedestrians(gt)
    per_frame = pedestrians.groupby('frame').size()
    frames_without_boxes = info.length - per_frame.index.nunique()
    out_of_range = gt[(gt['frame'] < 1) | (gt['frame'] > info.length)]

    xyxy = to_xyxy_zero_based(pedestrians)
    crosses_border = ((xyxy[:, 0] < 0) | (xyxy[:, 1] < 0) | (xyxy[:, 2] > info.width) | (xyxy[:, 3] > info.height))
    track_lengths = pedestrians.groupby('track_id').size()
    # A track that skips frames was occluded or out of view for a while, those gaps are exactly what a tracker has to bridge
    spans = pedestrians.groupby('track_id')['frame'].agg(['min', 'max'])
    gaps = (spans['max'] - spans['min'] + 1) - track_lengths

    return {
        'sequence': info.name,
        'frames': info.length,
        'frame_rate': info.frame_rate,
        'duration_s': round(info.length / info.frame_rate, 2),
        'resolution': f'{info.width}x{info.height}',
        'missing_images': missing_images,
        'gt_rows_all_classes': len(gt),
        'gt_rows_out_of_range': len(out_of_range),
        'class_counts': {CLASS_NAMES.get(int(k), str(k)): int(v) for k, v in gt['class_id'].value_counts().sort_index().items()},
        'eval_pedestrian_boxes': len(pedestrians),
        'eval_pedestrian_ids': int(pedestrians['track_id'].nunique()),
        'frames_without_pedestrians': int(frames_without_boxes),
        'pedestrians_per_frame_mean': round(float(per_frame.mean()), 1),
        'pedestrians_per_frame_max': int(per_frame.max()),
        'median_box_height_px': float(pedestrians['h'].median()),
        'boxes_crossing_border_pct': round(100 * float(crosses_border.mean()), 1),
        'median_visibility': round(float(pedestrians['visibility'].median()), 2),
        'track_length_median_frames': int(track_lengths.median()),
        'tracks_with_gaps': int((gaps > 0).sum())
    }


def track_color(track_id: int) -> tuple[int, int, int]:
    """
    Return a stable BGR colour for a track ID.
    
    Args:
        track_id: Integer track ID.
    Returns:
        Tuple of three integers (B, G, R) in the range 64-255
    """
    rng = np.random.default_rng(int(track_id))
    
    return tuple(int(c) for c in rng.integers(64, 256, size=3))


def draw_ground_truth(info: SequenceInfo, gt: pd.DataFrame, frame: int) -> np.ndarray:
    """
    Draw the evaluated pedestrian boxes and IDs on one frame.

    Ignored rows are drawn thin and grey so a reviewer can see what scoring leaves out, not only what it keeps.
    
    Args:
        info: SequenceInfo object with metadata.
        gt: DataFrame with ground truth annotations.
        frame: 1-based frame number to draw.
    Returns:
        NumPy array with the image and drawn boxes.
    Raises:
        FileNotFoundError: If the image for the specified frame cannot be read.
    """
    image = cv2.imread(str(info.frame_path(frame)))
    if image is None:
        raise FileNotFoundError(f'Cannot read {info.frame_path(frame)}')

    # Draw boxes and IDs for evaluated pedestrians, grey boxes for ignored rows
    rows = gt[gt['frame'] == frame]
    keep = (rows['class_id'] == PEDESTRIAN_CLASS) & (rows['consider'] == 1)
    for (_, row), box, counted in zip(rows.iterrows(), to_xyxy_zero_based(rows).round().astype(int), keep):
        x1, y1, x2, y2 = box
        if counted:
            color = track_color(row['track_id'])
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, str(int(row['track_id'])), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.rectangle(image, (x1, y1), (x2, y2), (160, 160, 160), 1)

    stamp = f'{info.name}  frame {frame}/{info.length}  t={frame / info.frame_rate:.2f}s'
    cv2.putText(image, stamp, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(image, stamp, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return image


def default_audit_frames(info: SequenceInfo) -> list[int]:
    """
    First, middle and last frame: enough to catch a shifted or late label.
    
    Args:
        info: SequenceInfo object with metadata.
    Returns:
        Sorted list of frame numbers to audit by default.
    """
    return sorted({1, (info.length + 1) // 2, info.length})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command line arguments for the MOT audit script.
    
    Args:
        argv: List of command line arguments (default: None, which uses sys.argv).
    Returns:
        Namespace with parsed arguments: sequence (Path), frames (list of int), output_root (Path).
    """
    parser = argparse.ArgumentParser(description='Audit one MOT17 sequence.')
    parser.add_argument('--sequence', type = Path, required = True)
    parser.add_argument('--frames', type = int, nargs = '*', default = None)
    parser.add_argument('--output-root', type = Path, default = DEFAULT_AUDIT_ROOT)
    
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    
    # Parse command line arguments and load sequence info and ground truth
    args = parse_args(argv)
    info = load_sequence_info(args.sequence)
    gt = load_ground_truth(args.sequence)

    for key, value in summarize_sequence(info, gt).items():
        print(f'{key:28s} {value}')

    output_dir = args.output_root / info.name
    output_dir.mkdir(parents=True, exist_ok = True)
    for frame in args.frames or default_audit_frames(info):
        path = output_dir / f'gt_frame_{frame:06d}.jpg'
        cv2.imwrite(str(path), draw_ground_truth(info, gt, frame))
        print(f'overlay saved: {path}')


if __name__ == '__main__':
    main()