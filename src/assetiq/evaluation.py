"""
Score tracker runs against MOT17 ground truth with py-motmetrics.

Preprocessing follows the MOTChallenge protocol closely: in each frame, predictions that match a distractor class are removed, and the rest are
matched one-to-one to scored pedestrians at IoU 0.5. TrackEval remains the reference for official numbers; this module is for comparing our own runs
under one consistent procedure.

IoU comes from assetiq.geometry because motmetrics.distances.iou_matrix
calls np.asfarray, which NumPy 2 removed.

Score every run of one sequence from the repository root:

    python -m assetiq.evaluation --sequence data/raw/mot17/MOT17/train/MOT17-09-FRCNN
"""

# Import standard libraries
import argparse
import json
from pathlib import Path

# Import libraries for image processing and data manipulation
import motmetrics as mm
import numpy as np
import pandas as pd

from assetiq.detection import DEFAULT_OUTPUT_ROOT, MATCH_IOU, remove_distractor_matches, sequence_key
from assetiq.geometry import iou_matrix
from assetiq.mot import evaluated_pedestrians, load_ground_truth, load_sequence_info, to_xyxy_zero_based
from assetiq.tracking import load_tracks


# Constants for evaluation
METRICS = [
    'idf1',
    'idp',
    'idr',
    'mota',
    'motp',
    'num_switches',
    'num_fragmentations',
    'mostly_tracked',
    'mostly_lost',
    'num_false_positives',
    'num_misses',
    'num_unique_objects',
    'precision',
    'recall'
]

SHOWN_COLUMNS = [
    'run',
    'idf1',
    'mota',
    'num_switches',
    'num_fragmentations',
    'num_false_positives',
    'num_misses',
    'det_ms',
    'track_ms',
    'processed_fps',
    'realtime_factor'
]


def evaluate_tracks(df_gt: pd.DataFrame, df_tracks: pd.DataFrame, frames: list[int], name: str = 'run') -> dict:
    """
    Compute identity and CLEAR MOT metrics over the given frames.

    Args:
        df_gt: Ground truth rows from load_ground_truth.
        df_tracks: Predictions with columns frame, track_id, x, y, w, h in
            MOT format.
        frames: Frames to score. With frame skipping, pass only processed
            frames, so skipped frames are not counted as misses.
        name: Row label in the motmetrics summary.

    Returns:
        Metric values keyed by the names in METRICS.
    """

    # Create a new MOTAccumulator for this run, and group the ground truth and predictions by frame
    accumulator = mm.MOTAccumulator(auto_id = True)
    gt_by_frame = dict(tuple(df_gt.groupby('frame')))
    pred_by_frame = dict(tuple(df_tracks.groupby('frame')))
    df_empty_gt = df_gt.iloc[0:0]
    df_empty_pred = df_tracks.iloc[0:0]

    for frame in frames:
        df_gt_frame = gt_by_frame.get(frame, df_empty_gt)
        df_pred_frame = pred_by_frame.get(frame, df_empty_pred)
        df_pred_frame = remove_distractor_matches(df_gt_frame, df_pred_frame)
        df_target = evaluated_pedestrians(df_gt_frame)

        iou = iou_matrix(to_xyxy_zero_based(df_target), to_xyxy_zero_based(df_pred_frame))
        # motmetrics reads NaN as "may not be matched".
        distance = np.where(iou >= MATCH_IOU, 1.0 - iou, np.nan)
        accumulator.update(df_target['track_id'].tolist(), df_pred_frame['track_id'].tolist(), distance)

    # Compute the metrics and return them as a dictionary
    host = mm.metrics.create()
    df_summary = host.compute(accumulator, metrics = METRICS, name = name)
    
    return df_summary.iloc[0].to_dict()


def runtime_summary(run: dict, run_dir: Path, source_fps: float) -> dict:
    """
    Combine detector and tracker time into end-to-end throughput.

    The real-time factor is processed frames per second times the stride,
    divided by the source frame rate. At 1 or more the pipeline keeps pace
    with live video.
    
    Args:
        run: The run.json dictionary.
        run_dir: Path to the run directory.
        source_fps: Frame rate of the source video.
    Returns:
        Dictionary with keys det_ms, track_ms, processed_fps, realtime_factor.
    """

    # Read the detector timing from the detection run directory and compute the mean wall time per frame
    detection_run = Path(run['detection_run'])
    df_det_timing = pd.read_csv(detection_run / 'timing.csv')
    df_det_timing = df_det_timing.set_index('frame')
    det_ms = df_det_timing.loc[run['frames'], 'wall_ms'].mean()
    track_ms = pd.read_csv(run_dir / 'timing.csv')['track_ms'].mean()
    processed_fps = 1000.0 / (det_ms + track_ms)
    
    runtime_metrics = {
        'det_ms': det_ms,
        'track_ms': track_ms,
        'processed_fps': processed_fps,
        'realtime_factor': processed_fps * run['stride'] / source_fps
        }
    
    return runtime_metrics

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the evaluation command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Score every tracker run of one sequence.')
    parser.add_argument('--sequence', type = Path, required = True)
    parser.add_argument('--output-root', type = Path, default = DEFAULT_OUTPUT_ROOT)
    
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Score all runs found for a sequence and write metrics.csv.
    """
    # Parse the command line and load the sequence info and ground truth
    args = parse_args(argv)
    info = load_sequence_info(args.sequence)
    df_gt = load_ground_truth(args.sequence)
    sequence_dir = Path(args.output_root) / sequence_key(info.name)

    # Score every run found in the sequence directory and collect the metrics
    rows = []
    for run_path in sorted((sequence_dir / 'tracks').glob('*/*/run.json')):
        run = json.loads(run_path.read_text(encoding = 'utf-8'))
        run_dir = run_path.parent
        name = f'{run_dir.parent.name}/{run["method"]}'
        metrics = evaluate_tracks(df_gt, load_tracks(run_dir), run['frames'], name = name)
        rows.append({
            'run': name,
            'sequence': info.name,
            'method': run['method'],
            'stride': run['stride'],
            **metrics,
            **runtime_summary(run, run_dir, info.frame_rate)
            })

    # Write the metrics to a CSV file and print a summary to the console
    df_metrics = pd.DataFrame(rows)
    out_path = sequence_dir / 'metrics.csv'
    df_metrics.to_csv(out_path, index = False, float_format = '%.4f')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(df_metrics[SHOWN_COLUMNS].round(3).to_string(index = False))
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
