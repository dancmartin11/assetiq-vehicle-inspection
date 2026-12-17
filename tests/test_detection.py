"""
Check box overlap, assignment and detector scoring on hand-made boxes.
"""
# Import standard libraries
from pathlib import Path

# Import libraries for image processing and data manipulation
import numpy as np
import pandas as pd
import pytest

# Import custom assetiq modules
from assetiq.detection import detection_quality, detection_run_dir
from assetiq.geometry import iou_matrix, match_by_cost


def make_gt(rows: list[tuple]) -> pd.DataFrame:
    columns = ['frame', 'track_id', 'x', 'y', 'w', 'h', 'consider', 'class_id', 'visibility']
    return pd.DataFrame(rows, columns = columns)


def make_detections(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns = ['frame', 'x', 'y', 'w', 'h', 'score'])


def test_iou_of_half_overlapping_boxes_is_one_third():
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
    boxes_b = np.array([[5.0, 0.0, 15.0, 10.0]])
    assert iou_matrix(boxes_a, boxes_b)[0, 0] == pytest.approx(1 / 3)


def test_iou_handles_empty_inputs():
    assert iou_matrix(np.empty((0, 4)), np.ones((3, 4))).shape == (0, 3)


def test_assignment_never_reuses_a_box_and_respects_the_threshold():
    # Greedy matching would give row 0 column 0; the optimal total is lower
    cost = np.array([[0.1, 0.2], [0.15, 0.9]])
    matches, unmatched_rows, unmatched_cols = match_by_cost(cost, max_cost = 0.5)
    assert matches == [(0, 1), (1, 0)]
    assert unmatched_rows == [] and unmatched_cols == []

    # The threshold is applied after the global assignment, so a cheap pair
    # (0, 0) that the optimum did not choose is not rescued.
    matches, unmatched_rows, _ = match_by_cost(cost, max_cost = 0.12)
    assert matches == []
    assert unmatched_rows == [0, 1]


def test_quality_counts_hits_misses_and_ignores_distractors():
    df_gt = make_gt([
        (1, 1, 11, 11, 20, 40, 1, 1, 1.0),  # pedestrian, found
        (1, 2, 101, 11, 20, 40, 1, 1, 0.2),  # pedestrian, missed
        (1, 3, 201, 11, 20, 40, 0, 12, 1.0)  # reflection, a distractor
    ])
    
    df_detections = make_detections([
        (1, 11, 11, 20, 40, 0.9),  # exact copy of the first pedestrian
        (1, 201, 11, 20, 40, 0.8),  # lands on the reflection
        (1, 400, 400, 20, 40, 0.2)  # empty background
    ])
    
    # The quality function returns a DataFrame indexed by score threshold, so we can check two thresholds
    df_quality = detection_quality(df_gt, df_detections).set_index('score_threshold')

    at_low = df_quality.loc[0.1]
    assert (at_low['true_positives'], at_low['false_positives'], at_low['misses']) == (1, 1, 1)

    at_high = df_quality.loc[0.3]
    assert at_high['false_positives'] == 0
    assert at_high['precision'] == pytest.approx(1.0)


def test_run_folder_names_the_configuration():
    run_dir = detection_run_dir(Path('results'), 'MOT17-09-FRCNN', 'yolo11n.pt', 640, half = True)
    assert run_dir == Path('results') / 'MOT17-09' / 'detections' / 'yolo11n_640_fp16'
