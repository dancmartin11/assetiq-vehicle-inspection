"""
Run a pretrained YOLO person detector over a sequence and cache the boxes.

Detections are computed once per configuration and replayed by every tracker, so the trackers are compared on identical inputs.
Boxes are saved in MOT format (top-left x, top-left y, width, height, 1-based origin) so they share one convention with the ground truth.

Detect one sequence from the repository root:

    python -m assetiq.detection --device 0 --sequence data/raw/mot17/MOT17/train/MOT17-09-FRCNN
"""

# Import standard libraries
import argparse
import json
import platform
import time
from pathlib import Path

# Import libraries for image processing and data manipulation
import pandas as pd
from ultralytics import YOLO
import torch
import ultralytics

# Import custom assetiq modules
from assetiq.geometry import iou_matrix, match_by_cost
from assetiq.mot import DISTRACTOR_CLASSES, SequenceInfo, evaluated_pedestrians, load_ground_truth, load_sequence_info, to_xyxy_zero_based

# Constants for detection
COCO_PERSON_CLASS = 0
DETECTION_COLUMNS = ['frame', 'x', 'y', 'w', 'h', 'score']
MATCH_IOU = 0.5
DEFAULT_OUTPUT_ROOT = Path('results') / 'mot17'


def sequence_key(sequence_name: str) -> str:
    """
    Return 'MOT17-09' for 'MOT17-09-FRCNN'; all variants share images.
    """
    return '-'.join(sequence_name.split('-')[:2])


def detection_run_dir(output_root: Path, sequence_name: str, model_name: str, imgsz: int, half: bool) -> Path:
    """
    Return the cache folder for one sequence and detector configuration.
    
    Args:
        output_root: Root of the results folder.
        sequence_name: MOT17 sequence name, such as 'MOT17-09-FRCNN'.
        model_name: Ultralytics weights name or path, such as 'yolo11n.pt'.
        imgsz: Inference size in pixels for the longest image side.
        half: Run inference in FP16; only meaningful on a GPU.
        
    Returns:
        Path to the folder where detections and timings are cached.
    """
    precision = 'fp16' if half else 'fp32'
    run_name = f'{Path(model_name).stem}_{imgsz}_{precision}'
    sequence_dir = Path(output_root) / sequence_key(sequence_name)
    
    return sequence_dir / 'detections' / run_name


def detect_sequence(info: SequenceInfo, *, model_name: str, imgsz: int, conf: float, device: str,
                    half: bool = False,warmup_frames: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect people in every frame of a sequence.

    Args:
        info: Sequence metadata.
        model_name: Ultralytics weights name or path, such as 'yolo11n.pt'.
        imgsz: Inference size in pixels for the longest image side.
        conf: Lowest score kept. Keep it low (0.1) because ByteTrack uses weak boxes that the other trackers filter out at replay time.
        device: 'cpu', or '0' for the first CUDA GPU.
        half: Run inference in FP16; only meaningful on a GPU. warmup_frames: Frames run once before timing, so CUDA kernel setup 
              and memory allocation do not inflate the first measurements.

    Returns:
        Detections with DETECTION_COLUMNS, and one timing row per frame in milliseconds. wall_ms covers image decode, preprocessing,
        inference and non-maximum suppression.
    """
    # Warm up the model so that the first frames are not slowed by CUDA kernel compilation or memory allocation
    model = YOLO(model_name)
    predict_kwargs = {
        'imgsz': imgsz,
        'conf': conf,
        'classes': [COCO_PERSON_CLASS],
        'device': device,
        'quantize': 16 if half else None,
        'verbose': False
        }
    for path in info.frame_paths()[:warmup_frames]:
        model.predict(str(path), **predict_kwargs)

    # Run the detector over every frame and record the detections and timings
    detection_rows = []
    timing_rows = []
    for frame, path in enumerate(info.frame_paths(), start = 1):
        start = time.perf_counter()
        result = model.predict(str(path), **predict_kwargs)[0]
        wall_ms = (time.perf_counter() - start) * 1000.0

        # YOLO returns 0-based corners; add one to match the MOT origin.
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            detection_rows.append((frame, x1 + 1.0, y1 + 1.0, x2 - x1, y2 - y1, float(score)))

        timing_rows.append({
            'frame': frame,
            'wall_ms': wall_ms,
            'preprocess_ms': result.speed['preprocess'],
            'inference_ms': result.speed['inference'],
            'postprocess_ms': result.speed['postprocess'],
            'num_detections': len(scores)
            })
        if frame % 100 == 0:
            print(f'  frame {frame}/{info.length}, {wall_ms:.1f} ms')

    df_detections = pd.DataFrame(detection_rows, columns = DETECTION_COLUMNS)
    df_timings = pd.DataFrame(timing_rows)
    
    return df_detections, df_timings


def remove_distractor_matches(df_gt_frame: pd.DataFrame, df_pred_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Drop predictions that land on a distractor in the ground truth.

    MOT17 labels static people, reflections and similar look-alikes so that a detector is not punished for finding them.
    Following the official protocol, predictions are first matched to every labeled box, and those matched to a distractor
    class are removed before scoring.
    """

    # If either frame is empty, there are no matches to remove
    if df_gt_frame.empty or df_pred_frame.empty:
        return df_pred_frame

    # Compute the IoU matrix and find the matches, then drop predictions that match a distractor
    iou = iou_matrix(to_xyxy_zero_based(df_gt_frame), to_xyxy_zero_based(df_pred_frame))
    matches, _, _ = match_by_cost(1.0 - iou, 1.0 - MATCH_IOU)
    gt_classes = df_gt_frame['class_id'].to_numpy()
    distractor_hits = [pred for gt, pred in matches if gt_classes[gt] in DISTRACTOR_CLASSES]
    
    return df_pred_frame.drop(df_pred_frame.index[distractor_hits])


def detection_quality(df_gt: pd.DataFrame, df_detections: pd.DataFrame,
                      score_thresholds: tuple[float, ...] = (0.1, 0.3, 0.5)) -> pd.DataFrame:
    """
    Measure frame-level precision and recall of raw detections at IoU 0.5.

    This checks the detector before any tracking. Each threshold shows the
    trade the trackers will face: a lower score floor finds more people but
    also more false alarms.

    Args:
        df_gt: Ground truth rows from load_ground_truth.
        df_detections: Cached detections with DETECTION_COLUMNS.
        score_thresholds: Score floors to evaluate.

    Returns:
        One row per threshold with counts, precision and recall.
    """

    # Group the ground truth and detections by frame for fast lookup
    gt_by_frame = dict(tuple(df_gt.groupby('frame')))
    rows = []
    for threshold in score_thresholds:
        df_kept = df_detections[df_detections['score'] >= threshold]
        det_by_frame = dict(tuple(df_kept.groupby('frame')))
        true_positives = false_positives = misses = 0

        for frame, df_gt_frame in gt_by_frame.items():
            df_det_frame = det_by_frame.get(frame, df_kept.iloc[0:0])
            df_det_frame = remove_distractor_matches(df_gt_frame, df_det_frame)
            df_target = evaluated_pedestrians(df_gt_frame)

            iou = iou_matrix(to_xyxy_zero_based(df_target), to_xyxy_zero_based(df_det_frame))
            matches, _, _ = match_by_cost(1.0 - iou, 1.0 - MATCH_IOU)
            true_positives += len(matches)
            false_positives += len(df_det_frame) - len(matches)
            misses += len(df_target) - len(matches)

        rows.append({
            'score_threshold': threshold,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'misses': misses,
            'precision': true_positives / max(true_positives + false_positives, 1),
            'recall': true_positives / max(true_positives + misses, 1)
            })

    return pd.DataFrame(rows)


def environment_summary(device: str) -> dict:
    """
    Record library versions and hardware next to every timing.
    """

    summary = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'processor': platform.processor(),
        'ultralytics': ultralytics.__version__,
        'torch': torch.__version__,
        'device_arg': device,
        'cuda_available': torch.cuda.is_available()
        }
    if torch.cuda.is_available() and device != 'cpu':
        summary['gpu'] = torch.cuda.get_device_name(0)
        
    return summary


def save_detection_run(run_dir: Path, df_detections: pd.DataFrame,
                       df_timings: pd.DataFrame, df_quality: pd.DataFrame, meta: dict) -> None:
    """
    Write detections, timings, quality and run metadata to run_dir.
    """
    run_dir.mkdir(parents = True, exist_ok = True)
    csv_options = {'index': False, 'float_format': '%.4f'}
    df_detections.to_csv(run_dir / 'detections.csv', **csv_options)
    df_timings.to_csv(run_dir / 'timing.csv', **csv_options)
    df_quality.to_csv(run_dir / 'detection_quality.csv', **csv_options)
    meta_text = json.dumps(meta, indent = 2)
    (run_dir / 'meta.json').write_text(meta_text, encoding = 'utf-8')


def load_detections(run_dir: Path) -> pd.DataFrame:
    """
    Load cached detections from a detection run folder.
    """
    return pd.read_csv(Path(run_dir) / 'detections.csv')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the detection command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Detect people in one MOT17 sequence.')
    parser.add_argument('--sequence', type = Path, required = True)
    parser.add_argument('--model', default = 'yolo11n.pt')
    parser.add_argument('--imgsz', type = int, default = 640)
    parser.add_argument('--conf', type = float, default = 0.1)
    parser.add_argument('--device', default = '0')
    parser.add_argument('--half', action = 'store_true')
    parser.add_argument('--output-root', type = Path, default = DEFAULT_OUTPUT_ROOT)
    
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Detect, cache and summarize one sequence.
    """
    # Parse the command line and prepare the output folder
    args = parse_args(argv)
    info = load_sequence_info(args.sequence)
    run_dir = detection_run_dir(args.output_root, info.name, args.model, args.imgsz, args.half)
    print(f'Detecting {info.length} frames of {info.name} -> {run_dir}')

    # Run the detector and save the results
    df_detections, df_timings = detect_sequence(info, model_name = args.model, imgsz = args.imgsz, conf = args.conf, device = args.device, half = args.half)
    df_gt = load_ground_truth(args.sequence)
    df_quality = detection_quality(df_gt, df_detections)
    meta = {
        'sequence': info.name,
        'frames': info.length,
        'source_fps': info.frame_rate,
        'model': args.model,
        'imgsz': args.imgsz,
        'half': args.half,
        'conf': args.conf,
        'classes': ['person'],
        'environment': environment_summary(args.device)
        }
    save_detection_run(run_dir, df_detections, df_timings, df_quality, meta)

    mean_ms = df_timings['wall_ms'].mean()
    boxes_per_frame = len(df_detections) / info.length
    
    # Print a summary of the detection run
    print('\nDetection run summary:')
    print(f'Detections: {len(df_detections)} boxes')
    print(f'{boxes_per_frame:.1f} per frame\n')
    
    print(f'Mean wall time: {mean_ms:.1f} ms per frame')
    print(f'{1000.0 / mean_ms:.1f} FPS against a source of {info.frame_rate:g} FPS\n')
    
    print('Detection quality at IoU 0.5:')
    print(df_quality.round(3).to_string(index = False))


if __name__ == '__main__':
    main()
