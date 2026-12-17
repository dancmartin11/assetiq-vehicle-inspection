"""
Check MOT17 parsing and coordinate handling on a tiny synthetic sequence.
"""

# Import required libraries
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest

# Import custom functions from the assetiq.mot module
from assetiq.mot import draw_ground_truth, evaluated_pedestrians, load_ground_truth, load_sequence_info, summarize_sequence, to_xyxy_zero_based


def make_sequence(root: Path, length: int = 3) -> Path:
    """
    Create a tiny synthetic MOT17 sequence with a few frames and ground truth boxes for testing.
    """
    sequence_dir = root / 'MOT17-99-FRCNN'
    (sequence_dir / 'img1').mkdir(parents = True)
    (sequence_dir / 'gt').mkdir()
    (sequence_dir / 'seqinfo.ini').write_text(
        '[Sequence]\n'
        'name=MOT17-99-FRCNN\n'
        'imDir=img1\n'
        'frameRate=30\n'
        f'seqLength={length}\n'
        'imWidth=64\n'
        'imHeight=48\n'
        'imExt=.jpg\n'
        )
    for frame in range(1, length + 1):
        image = np.zeros((48, 64, 3), dtype = np.uint8)
        cv2.imwrite(str(sequence_dir / 'img1' / f'{frame:06d}.jpg'), image)

    rows = [
        # frame, id, x, y, w, h, consider, class, visibility
        (1, 1, 1, 1, 10, 20, 1, 1, 1.0),
        (2, 1, 3, 1, 10, 20, 1, 1, 0.8),
        (3, 1, 5, 1, 10, 20, 1, 1, 0.6),
        (1, 2, 60, 30, 10, 20, 1, 1, 0.5),  # runs past the right border
        (3, 2, 58, 30, 10, 20, 1, 1, 0.5),  # skips frame 2: a gap
        (2, 3, 20, 20, 8, 8, 0, 3, 1.0)  # a car, ignored by scoring
        ]
    pd.DataFrame(rows).to_csv(sequence_dir / 'gt' / 'gt.txt', header = False, index = False)
    return sequence_dir


def test_one_based_origin_becomes_zero_based_corners():
    """
    Test that the conversion from one-based origin with width/height to zero-based corners works correctly.
    """
    boxes = pd.DataFrame({'x': [1.0], 'y': [1.0], 'w': [10.0], 'h': [20.0]})
    np.testing.assert_allclose(to_xyxy_zero_based(boxes), [[0, 0, 10, 20]])


def test_scoring_keeps_only_considered_pedestrians(tmp_path):
    """
    Test that the scoring function correctly filters out non-considered pedestrians and returns only the relevant track IDs.
    """
    gt = load_ground_truth(make_sequence(tmp_path))
    assert set(evaluated_pedestrians(gt)['track_id']) == {1, 2}


def test_summary_counts_gaps_and_border_boxes(tmp_path):
    """
    Test that the summary function correctly counts missing images, evaluated pedestrian IDs, tracks with gaps, and the percentage of boxes crossing the border.
    """
    sequence_dir = make_sequence(tmp_path)
    summary = summarize_sequence(load_sequence_info(sequence_dir), load_ground_truth(sequence_dir))
    assert summary['missing_images'] == 0
    assert summary['eval_pedestrian_ids'] == 2
    assert summary['tracks_with_gaps'] == 1
    assert summary['boxes_crossing_border_pct'] == pytest.approx(40.0)


def test_overlay_draws_on_the_right_frame(tmp_path):
    """
    Test that the overlay function correctly draws the ground truth boxes on the specified frame and that the resulting image has the expected shape and content.
    """
    sequence_dir = make_sequence(tmp_path)
    image = draw_ground_truth(load_sequence_info(sequence_dir), load_ground_truth(sequence_dir), 1)
    assert image.shape == (48, 64, 3)
    assert image[0:20, 0].any()  # left edge of track 1 at x = 0


def test_missing_ground_truth_explains_why(tmp_path):
    """
    Test that the function raises a FileNotFoundError with an appropriate message when the ground truth file is missing.
    """
    sequence_dir = make_sequence(tmp_path)
    (sequence_dir / 'gt' / 'gt.txt').unlink()
    with pytest.raises(FileNotFoundError, match='no public ground truth'):
        load_ground_truth(sequence_dir)