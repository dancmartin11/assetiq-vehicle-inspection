"""
Check tracker behaviour on a small synthetic crossing scene (CPU only).
"""

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd
import pytest

# Import custom assetiq modules
from assetiq.evaluation import evaluate_tracks
from assetiq.tracking import TRACKER_CLASSES, build_tracker, replay_tracker
from assetiq.appearance import ResNetEmbedder

# Constants for the synthetic scene
COLORS = {1: (0, 0, 255), 2: (255, 0, 0)}
FRAME_RATE = 30.0


def mean_color_embedder(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    Stand-in for the CNN: the average colour inside each box.
    """
    vectors = []
    for x1, y1, x2, y2 in boxes.astype(int):
        crop = image[max(y1, 0):y2, max(x1, 0):x2].reshape(-1, 3)
        vectors.append(crop.astype(float).mean(axis = 0) + 1.0)
    vectors = np.array(vectors)
    
    return vectors / np.linalg.norm(vectors, axis = 1, keepdims = True)


def make_scene(num_frames: int = 60):
    """
    Two people walk toward each other and cross.

    Frames 20 to 24: person 1 is partly occluded and scores only 0.3.
    Frames 40 to 42: person 1 is not detected at all.
    """

    rng = np.random.default_rng(0)
    gt_rows = []
    dets_by_frame = {}
    images = {}
    for frame in range(1, num_frames + 1):
        dets = []
        image = np.zeros((400, 900, 3), dtype = np.uint8)
        for track_id, (x0, vx) in enumerate([(100.0, 6.0), (500.0, -6.0)], start = 1):
            x = x0 + vx * frame
            y = 200.0 + 10.0 * track_id
            gt_rows.append((frame, track_id, x + 1, y + 1, 40.0, 100.0, 1, 1, 1.0))
            cv2.rectangle(image, (int(x), int(y)), (int(x + 40), int(y + 100)), COLORS[track_id], -1)
            if track_id == 1 and 40 <= frame <= 42:
                continue
            score = 0.3 if track_id == 1 and 20 <= frame <= 24 else 0.9
            noise = rng.normal(0.0, 1.0, size = 2)
            dets.append([x + noise[0], y + noise[1], x + 40.0, y + 100.0, score])
        dets_by_frame[frame] = np.array(dets)
        images[frame] = image

    columns = ['frame', 'track_id', 'x', 'y', 'w', 'h', 'consider', 'class_id', 'visibility']
    
    return pd.DataFrame(gt_rows, columns = columns), dets_by_frame, images


def run_method(method: str, dets_by_frame: dict, images: dict) -> pd.DataFrame:
    """
    Run the specified tracking method on the given detections and images.
    """
    tracker = build_tracker(method, frame_rate = FRAME_RATE, embedder = mean_color_embedder)
    df_tracks, _ = replay_tracker(tracker, dets_by_frame, sorted(dets_by_frame), images.get)
    
    return df_tracks


def test_empty_frames_are_handled():
    """
    Check that the tracker can handle empty frames without crashing.
    """
    image = np.zeros((10, 10, 3), dtype = np.uint8)
    for method in TRACKER_CLASSES:
        tracker = build_tracker(method, frame_rate = FRAME_RATE, embedder = mean_color_embedder)
        assert tracker.update(np.empty((0, 5)), image = image).shape == (0, 5)


def test_lost_track_lifetime_is_set_in_seconds():
    """
    Check that the tracker sets the maximum age of lost tracks in seconds.
    """
    assert build_tracker('sort', frame_rate = 30.0).max_age == 30
    assert build_tracker('sort', frame_rate = 14.0).max_age == 14
    assert build_tracker('sort', frame_rate = 30.0, stride = 2).max_age == 15


def test_deepsort_requires_an_embedder():
    """
    Check that the tracker requires an embedder.
    """
    with pytest.raises(ValueError, match = 'embedder'):
        build_tracker('deepsort', frame_rate = FRAME_RATE)


def test_motion_and_appearance_beat_the_overlap_baseline():
    """
    Checkv that the trackers using motion and appearance beat the baseline tracker using only overlap.
    """
    # Use the synthetic crossing scene to compare the trackers
    df_gt, dets_by_frame, images = make_scene()
    frames = sorted(dets_by_frame)
    results = {
        method: evaluate_tracks(df_gt, run_method(method, dets_by_frame, images), frames, name = method)
        for method in TRACKER_CLASSES
    }
    # ByteTrack alone uses the weak boxes in frames 20 to 24
    assert results['bytetrack']['num_switches'] == 0
    assert results['bytetrack']['idf1'] >= results['sort']['idf1']
    assert results['deepsort']['num_switches'] == 0
    assert results['sort']['idf1'] > results['iou']['idf1']


def test_tracks_come_back_in_mot_format():
    """
    Check that the tracker returns tracks in the MOT format.
    """
    df_gt, dets_by_frame, images = make_scene(num_frames = 5)
    df_tracks = run_method('iou', dets_by_frame, images)
    first = df_tracks[df_tracks['frame'] == 1].sort_values('x').iloc[0]
    
    # Detection x1 near 106 (0-based) becomes about 107 with the MOT origin
    assert first['x'] == pytest.approx(107.0, abs = 3.0)


def test_resnet_embedder_returns_unit_vectors():
    """
    Check that the ResNet embedder returns unit vectors.
    """
    # Skip this test if torchvision is not installed
    pytest.importorskip('torchvision')
    
    # Create a ResNet embedder and run it on a random image with two boxes
    embedder = ResNetEmbedder(pretrained = False)
    image = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype = np.uint8)
    boxes = np.array([[10.0, 10.0, 60.0, 150.0], [250.0, 50.0, 320.0, 220.0]])
    
    # Run the embedder and check that the output has the expected shape and that each vector is a unit vector
    features = embedder(image, boxes)
    assert features.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(features, axis = 1), 1.0, rtol = 1e-5)
