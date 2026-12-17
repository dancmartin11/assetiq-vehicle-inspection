"""
Online trackers that link cached detections into identities.

Four ways of deciding which box in the new frame belongs to which object, all behind the same update() call:

* IouTracker: the floor. Hungarian matching on IoU between each track's last box and the new boxes, with
  no motion model.
* SortTracker: SORT (Bewley et al., 2016). A constant-velocity Kalman filter per track and IoU matching
  on confident boxes.
* DeepSortTracker: DeepSORT (Wojke et al., 2017). Adds appearance vectors, a matching cascade that
  favours recently seen tracks, and Mahalanobis gating on the motion prediction.
* ByteTracker: ByteTrack (Zhang et al., 2022). No appearance model, but a second pass lets unmatched
  tracks claim low-score boxes.

Each tracker receives an (n, 5) array of 0-based x1, y1, x2, y2, score and returns a (k, 5) array of
x1, y1, x2, y2, track_id for the tracks it reports on that frame.

Replay a detection cache from the repository root:

    python -m assetiq.tracking --device 0 --sequence data/raw/mot17/MOT17/train/MOT17-09-FRCNN`
    --detection-run results/mot17/MOT17-09/detections/yolo11n_640_fp32
"""

# Import standard libraries
import argparse
import json
import time
from collections.abc import Callable
from itertools import count
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd

# Import assetiq custom modules
from assetiq.detection import load_detections, sequence_key
from assetiq.geometry import iou_matrix, match_by_cost
from assetiq.mot import load_sequence_info, to_xyxy_zero_based


# Constants for tracking
EMPTY_OUTPUT = np.empty((0, 5))
TRACK_COLUMNS = ['frame', 'track_id', 'x', 'y', 'w', 'h']
DEFAULT_OUTPUT_ROOT = Path('results') / 'mot17'
# 95% quantile of the chi-square distribution with 4 degrees of freedom, the gate DeepSORT uses on the (cx, cy, aspect, height) measurement
CHI2_95_4DOF = 9.4877
TENTATIVE, CONFIRMED = 'tentative', 'confirmed'
TRACKED, LOST, REMOVED = 'tracked', 'lost', 'removed'

# Type alias for an embedding function that takes two arrays of boxes and returns a similarity matrix
Embedder = Callable[[np.ndarray, np.ndarray], np.ndarray]


class KalmanBox:
    """
    Constant-velocity Kalman filter over (cx, cy, area, aspect), as in SORT.

    State: [cx, cy, s, r, vcx, vcy, vs], where s is the box area and r = w / h is assumed constant.
    Noise settings follow the SORT reference code.
    """
    # State transition matrix
    _F = np.eye(7)
    _F[0, 4] = _F[1, 5] = _F[2, 6] = 1.0
    _H = np.eye(4, 7)
    _R = np.diag([1.0, 1.0, 10.0, 10.0])
    _Q = np.eye(7)
    _Q[4:, 4:] *= 0.01
    _Q[-1, -1] *= 0.01

    def __init__(self, box: np.ndarray) -> None:
        self.x = np.zeros(7)
        self.x[:4] = self.box_to_z(box)
        # Unknown velocities start with a large variance
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0

    @staticmethod
    def box_to_z(box: np.ndarray) -> np.ndarray:
        """
        Convert x1, y1, x2, y2 to the measurement cx, cy, s, r.
        """
        width = box[2] - box[0]
        height = max(box[3] - box[1], 1e-6)
 
        z = np.array([
            box[0] + width / 2.0,
            box[1] + height / 2.0,
            width * height,
            width / height
        ])
        
        return z
    
    def box(self) -> np.ndarray:
        """
        Return the current state as x1, y1, x2, y2.
        """
        cx, cy, area, aspect = self.x[:4]
        width = np.sqrt(max(area * aspect, 1e-6))
        height = area / width
        
        return np.array([
            cx - width / 2.0,
            cy - height / 2.0,
            cx + width / 2.0,
            cy + height / 2.0
        ])

    def predict(self) -> np.ndarray:
        """
        Advance one frame and return the predicted box.
        """
        # A shrinking box must not reach a negative area
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.0
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self._Q
        
        return self.box()

    def update(self, box: np.ndarray) -> None:
        """
        Correct the state with a matched detection.
        """
        residual = self.box_to_z(box) - self._H @ self.x
        S = self._H @ self.P @ self._H.T + self._R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ residual
        self.P = (np.eye(7) - K @ self._H) @ self.P


class KalmanXYAH:
    """
    Kalman filter used by DeepSORT and ByteTrack.

    State: [cx, cy, a, h, vcx, vcy, va, vh], with a = w / h. Process and measurement noise scale
    with the box height, so a tall  person near the camera may move more pixels per frame than a
    small one far away.
    """

    _std_pos = 1.0 / 20
    _std_vel = 1.0 / 160
    _F = np.eye(8)
    _F[:4, 4:] = np.eye(4)
    _H = np.eye(4, 8)

    def __init__(self, box: np.ndarray) -> None:
 
        # Initialize the state vector and covariance matrix based on the initial box
        z = self.box_to_z(box)
        height = z[3]
        self.x = np.r_[z, np.zeros(4)]
        std = [
            2 * self._std_pos * height,
            2 * self._std_pos * height,
            1e-2,
            2 * self._std_pos * height,
            10 * self._std_vel * height,
            10 * self._std_vel * height,
            1e-5,
            10 * self._std_vel * height
        ]
        self.P = np.diag(np.square(std))

    @staticmethod
    def box_to_z(box: np.ndarray) -> np.ndarray:
        """
        Convert x1, y1, x2, y2 to the measurement cx, cy, a, h.
        """
        width = box[2] - box[0]
        height = max(box[3] - box[1], 1e-6)
        
        return np.array([
            box[0] + width / 2.0,
            box[1] + height / 2.0,
            width / height,
            height
        ])

    def box(self) -> np.ndarray:
        """
        Return the current state as x1, y1, x2, y2.
        """
        cx, cy, aspect, height = self.x[:4]
        width = aspect * height
        
        return np.array([
            cx - width / 2.0,
            cy - height / 2.0,
            cx + width / 2.0,
            cy + height / 2.0
        ])

    def predict(self) -> np.ndarray:
        """
        Advance one frame and return the predicted box.
        """
        height = self.x[3]
        std = [
            self._std_pos * height,
            self._std_pos * height,
            1e-2,
            self._std_pos * height,
            self._std_vel * height,
            self._std_vel * height,
            1e-5,
            self._std_vel * height
        ]
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + np.diag(np.square(std))
        
        return self.box()

    def project(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the predicted measurement and its covariance.
        """
        height = self.x[3]
        R = np.diag(np.square([
            self._std_pos * height,
            self._std_pos * height,
            1e-1,
            self._std_pos * height
        ]))
        
        return self._H @ self.x, self._H @ self.P @ self._H.T + R

    def update(self, box: np.ndarray) -> None:
        """
        Correct the state with a matched detection.
        """
        z_pred, S = self.project()
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (self.box_to_z(box) - z_pred)
        self.P = self.P - K @ S @ K.T

    def gating_distance(self, boxes: np.ndarray) -> np.ndarray:
        """
        Return the squared Mahalanobis distance to each box.
        """
        z_pred, S = self.project()
        measurements = np.array([self.box_to_z(b) for b in boxes])
        diff = measurements.reshape(-1, 4) - z_pred
        
        return np.einsum('ij,jk,ik->i', diff, np.linalg.inv(S), diff)


class IouTracker:
    """
    Overlap-only baseline: a box continues the track it overlaps most.

    Args:
        max_age: Frames a track may go unmatched before it is dropped.
        det_thresh: Lowest detection score used.
        iou_threshold: Lowest IoU that continues a track.
    """

    def __init__(self, max_age: int, det_thresh: float = 0.5, iou_threshold: float = 0.3) -> None:
        
        # Store the parameters for the tracker
        self.max_age = max_age
        self.det_thresh = det_thresh
        self.iou_threshold = iou_threshold
        self._ids = count(1)
        self.tracks: list[dict] = []

    def update(self, detections: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        """
        Link one frame of detections and return the reported tracks.
        """
        # Filter detections by score and compute the cost matrix based on IoU
        dets = detections[detections[:, 4] >= self.det_thresh]
        last_boxes = np.array([t['box'] for t in self.tracks]).reshape(-1, 4)
        cost = 1.0 - iou_matrix(last_boxes, dets[:, :4])
        matches, unmatched_tracks, unmatched_dets = match_by_cost(cost, 1.0 - self.iou_threshold)

        # Update matched tracks with the new detections, increment missed counts for unmatched tracks, and create new tracks for unmatched detections
        outputs = []
        for t_idx, d_idx in matches:
            track = self.tracks[t_idx]
            track['box'] = dets[d_idx, :4]
            track['missed'] = 0
            outputs.append([*track['box'], track['id']])
        for t_idx in unmatched_tracks:
            self.tracks[t_idx]['missed'] += 1
        for d_idx in unmatched_dets:
            track = {
                'id': next(self._ids),
                'box': dets[d_idx, :4],
                'missed': 0
                }
            self.tracks.append(track)
            outputs.append([*track['box'], track['id']])

        self.tracks = [t for t in self.tracks if t['missed'] <= self.max_age]
        
        return np.array(outputs) if outputs else EMPTY_OUTPUT


class SortTracker:
    """
    SORT with the reference association logic.

    Args:
        max_age: Frames a track survives without a match (reference: 1).
        det_thresh: Lowest detection score used.
        iou_threshold: Lowest IoU between prediction and detection.
        min_hits: Consecutive matches before a track is reported (reference: 3), except during the first min_hits frames.
    """

    def __init__(self, max_age: int, det_thresh: float = 0.5, iou_threshold: float = 0.3, min_hits: int = 3) -> None:
        # Store the parameters for the tracker
        self.max_age = max_age
        self.det_thresh = det_thresh
        self.iou_threshold = iou_threshold
        self.min_hits = min_hits
        self.frame_count = 0
        self._ids = count(1)
        self.tracks: list[dict] = []

    def update(self, detections: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        """
        Link one frame of detections and return the reported tracks.
        """
        
        # Increment the frame count and filter detections by score
        self.frame_count += 1
        dets = detections[detections[:, 4] >= self.det_thresh]

        # Predict every track forward before matching, so the comparison is between where a person should be now and where boxes were found
        predicted = []
        kept = []
        for track in self.tracks:
            box = track['kf'].predict()
            if track['missed'] > 0:
                track['hit_streak'] = 0
            track['missed'] += 1
            if np.all(np.isfinite(box)):
                predicted.append(box)
                kept.append(track)
        self.tracks = kept
        predicted = np.array(predicted).reshape(-1, 4)

        # Compute the cost matrix based on IoU and match tracks to detections
        cost = 1.0 - iou_matrix(predicted, dets[:, :4])
        matches, _, unmatched_dets = match_by_cost(cost, 1.0 - self.iou_threshold)
        for t_idx, d_idx in matches:
            track = self.tracks[t_idx]
            track['kf'].update(dets[d_idx, :4])
            track['missed'] = 0
            track['hit_streak'] += 1
        for d_idx in unmatched_dets:
            self.tracks.append({
                'id': next(self._ids),
                'kf': KalmanBox(dets[d_idx, :4]),
                'missed': 0,
                'hit_streak': 1,
                })

        # Remove tracks that have been unmatched for too long and report only confirmed tracks
        outputs = []
        for track in self.tracks:
            confirmed = (track['hit_streak'] >= self.min_hits or self.frame_count <= self.min_hits)
            if track['missed'] == 0 and confirmed:
                outputs.append([*track['kf'].box(), track['id']])
        self.tracks = [t for t in self.tracks if t['missed'] <= self.max_age]
        return np.array(outputs) if outputs else EMPTY_OUTPUT


class ByteTracker:
    """
    ByteTrack association with the reference thresholds for MOT17.

    Args:
        max_age: Frames a lost track is kept for recovery (reference: track_buffer = 30 at 30 FPS).
        track_thresh: Boundary between high- and low-score detections.
        low_thresh: Detections at or below this score are discarded.
        new_track_thresh: Lowest score that starts a new track.
        match_thresh: Largest (1 - IoU x score) cost in the first pass.
        second_match_thresh: Largest (1 - IoU) cost in the low-score pass.
        unconfirmed_match_thresh: Largest cost for tentative tracks.
        fuse_score: Multiply IoU by detection score in the first pass, as the reference code does for MOT17.
    """

    def __init__(self, max_age: int, track_thresh: float = 0.5, low_thresh: float = 0.1, new_track_thresh: float = 0.6,
                 match_thresh: float = 0.8, second_match_thresh: float = 0.5, unconfirmed_match_thresh: float = 0.7,
                 fuse_score: bool = True) -> None:
        
        # Store the parameters for the tracker
        self.max_age = max_age
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.second_match_thresh = second_match_thresh
        self.unconfirmed_match_thresh = unconfirmed_match_thresh
        self.fuse_score = fuse_score
        self.frame_id = 0
        self._ids = count(1)
        self.tracks: list[dict] = []

    def _cost(self, tracks: list[dict], dets: np.ndarray, fuse: bool) -> np.ndarray:
        """
        Compute the cost matrix for matching tracks to detections.
        
        Args:
            tracks: List of track dictionaries, each containing a 'box' key.
            dets: Array of detections with shape (n, 5), where the last column is the detection score.
            fuse: Whether to multiply IoU by detection score in the cost calculation.
        """
        boxes = np.array([t['box'] for t in tracks]).reshape(-1, 4)
        similarity = iou_matrix(boxes, dets[:, :4])
        if fuse and self.fuse_score:
            similarity = similarity * dets[None, :, 4]
            
        return 1.0 - similarity

    def _apply(self, track: dict, det: np.ndarray) -> None:
        """
        Helper function to apply a detection to a track.
        """
        track['kf'].update(det[:4])
        track['box'] = track['kf'].box()
        track['state'] = TRACKED
        track['activated'] = True
        track['last_frame'] = self.frame_id

    def update(self, detections: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        """
        Link one frame of detections and return the reported tracks.
        """
        self.frame_id += 1
        scores = detections[:, 4]
        high = detections[scores >= self.track_thresh]
        is_low = (scores > self.low_thresh) & (scores < self.track_thresh)
        low = detections[is_low]

        tracked = [t for t in self.tracks if t['state'] == TRACKED]
        confirmed = [t for t in tracked if t['activated']]
        unconfirmed = [t for t in tracked if not t['activated']]
        pool = confirmed + [t for t in self.tracks if t['state'] == LOST]
        for track in pool + unconfirmed:
            # The reference code freezes height velocity while a track is lost
            if track['state'] == LOST:
                track['kf'].x[7] = 0.0
            track['box'] = track['kf'].predict()

        # First pass: confirmed and lost tracks against confident boxes
        matches, rest_tracks, rest_high = match_by_cost(self._cost(pool, high, fuse = True), self.match_thresh)
        for t_idx, d_idx in matches:
            self._apply(pool[t_idx], high[d_idx])

        # Second pass: tracks still unmatched may claim a weak box, which is often a partly occluded person the first pass could not trust
        remaining = [pool[i] for i in rest_tracks if pool[i]['state'] == TRACKED]
        matches, rest_remaining, _ = match_by_cost(self._cost(remaining, low, fuse = False), self.second_match_thresh)
        for t_idx, d_idx in matches:
            self._apply(remaining[t_idx], low[d_idx])
        for t_idx in rest_remaining:
            remaining[t_idx]['state'] = LOST

        # Tracks born last frame get one chance at leftover confident boxes.
        leftover_high = high[rest_high]
        matches, rest_unconfirmed, rest_new = match_by_cost(self._cost(unconfirmed, leftover_high, fuse = True), self.unconfirmed_match_thresh)
        for t_idx, d_idx in matches:
            self._apply(unconfirmed[t_idx], leftover_high[d_idx])
        for t_idx in rest_unconfirmed:
            unconfirmed[t_idx]['state'] = REMOVED

        for d_idx in rest_new:
            det = leftover_high[d_idx]
            if det[4] < self.new_track_thresh:
                continue
            
            kf = KalmanXYAH(det[:4])
            
            self.tracks.append({
                'id': next(self._ids),
                'kf': kf,
                'box': kf.box(),
                'state': TRACKED,
                'activated': self.frame_id == 1,
                'last_frame': self.frame_id
                })

        for track in self.tracks:
            lost_for = self.frame_id - track['last_frame']
            if track['state'] == LOST and lost_for > self.max_age:
                track['state'] = REMOVED
        self.tracks = [t for t in self.tracks if t['state'] != REMOVED]

        outputs = [[*track['box'], track['id']] for track in self.tracks if track['state'] == TRACKED and track['activated'] and track['last_frame'] == self.frame_id]
        
        return np.array(outputs) if outputs else EMPTY_OUTPUT


class DeepSortTracker:
    """
    DeepSORT with the reference matching cascade.

    Args:
        max_age: Frames a confirmed track survives without a match.
        embedder: Callable mapping (image, boxes) to unit-length appearance vectors, one row per box.
        det_thresh: Lowest detection score used.
        max_cosine_distance: Appearance threshold (reference: 0.2, tuned for a person re-identification network).
        max_iou_distance: Largest (1 - IoU) in the IoU fallback stage.
        n_init: Consecutive matches before a track is confirmed.
        budget: Appearance vectors kept per track.
    """

    def __init__(self, max_age: int, embedder: Embedder, det_thresh: float = 0.5, max_cosine_distance: float = 0.2,
                 max_iou_distance: float = 0.7, n_init: int = 3, budget: int = 100) -> None:
        
        # Store the parameters for the tracker
        self.max_age = max_age
        self.embedder = embedder
        self.det_thresh = det_thresh
        self.max_cosine_distance = max_cosine_distance
        self.max_iou_distance = max_iou_distance
        self.n_init = n_init
        self.budget = budget
        self._ids = count(1)
        self.tracks: list[dict] = []

    def _appearance_cost(self, tracks: list[dict], dets: np.ndarray, features: np.ndarray) -> np.ndarray:
        cost = np.zeros((len(tracks), len(dets)))
        for row, track in enumerate(tracks):
            # Distance to the closest of the track's stored appearances
            gallery = np.array(track['features'])
            cost[row] = (1.0 - features @ gallery.T).min(axis = 1)
            # Rule out boxes the motion model finds implausible
            too_far = track['kf'].gating_distance(dets[:, :4]) > CHI2_95_4DOF
            cost[row, too_far] = np.inf
        cost[cost > self.max_cosine_distance] = np.inf
        
        return cost

    def _match_cascade(self, dets: np.ndarray, features: np.ndarray) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """
        Match confirmed tracks by appearance, most recently seen first.
        """
        # Start with all detections unmatched and an empty list of matches
        unmatched_dets = list(range(len(dets)))
        matches = []
        confirmed = [i for i, t in enumerate(self.tracks) if t['state'] == CONFIRMED]
        for level in range(self.max_age):
            if not unmatched_dets:
                break
            level_tracks = [i for i in confirmed if self.tracks[i]['missed'] == level + 1]
            if not level_tracks:
                continue
            cost = self._appearance_cost([self.tracks[i] for i in level_tracks], dets[unmatched_dets], features[unmatched_dets])
            cost = np.where(np.isfinite(cost), cost, 1e5)
            pairs, _, rest = match_by_cost(cost, self.max_cosine_distance)
            matches += [(level_tracks[r], unmatched_dets[c]) for r, c in pairs]
            unmatched_dets = [unmatched_dets[c] for c in rest]

        # Return the matches and the unmatched tracks and detections
        matched = {t for t, _ in matches}
        unmatched_tracks = [i for i in confirmed if i not in matched]
        
        return matches, unmatched_tracks, unmatched_dets

    def update(self, detections: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        """
        Link one frame of detections and return the reported tracks.
        """
        # Filter detections by score and compute appearance features for the remaining boxes
        dets = detections[detections[:, 4] >= self.det_thresh]
        if len(dets):
            features = self.embedder(image, dets[:, :4])
        else:
            features = np.empty((0, 1))
        for track in self.tracks:
            track['kf'].predict()
            track['missed'] += 1

        matches, unmatched_confirmed, unmatched_dets = self._match_cascade(dets, features)

        # IoU fallback for tentative tracks and for confirmed tracks missed only in this frame, as in the reference implementation
        candidates = [i for i, t in enumerate(self.tracks) if t['state'] == TENTATIVE]
        candidates += [i for i in unmatched_confirmed if self.tracks[i]['missed'] == 1]
        boxes = np.array([self.tracks[i]['kf'].box() for i in candidates]).reshape(-1, 4)
        iou_cost = 1.0 - iou_matrix(boxes, dets[unmatched_dets, :4])
        pairs, _, rest = match_by_cost(iou_cost, self.max_iou_distance)
        matches += [(candidates[r], unmatched_dets[c]) for r, c in pairs]
        unmatched_dets = [unmatched_dets[c] for c in rest]

        for t_idx, d_idx in matches:
            track = self.tracks[t_idx]
            track['kf'].update(dets[d_idx, :4])
            gallery = track['features'] + [features[d_idx]]
            track['features'] = gallery[-self.budget:]
            track['hits'] += 1
            track['missed'] = 0
            if track['state'] == TENTATIVE and track['hits'] >= self.n_init:
                track['state'] = CONFIRMED

        # Remove tracks that have been unmatched for too long and create new tracks for unmatched detections
        survivors = []
        for track in self.tracks:
            if track['missed'] > 0 and track['state'] == TENTATIVE:
                continue
            if track['missed'] > self.max_age:
                continue
            survivors.append(track)
        self.tracks = survivors
        
        for d_idx in unmatched_dets:
            self.tracks.append({
                'id': next(self._ids),
                'kf': KalmanXYAH(dets[d_idx, :4]),
                'features': [features[d_idx]],
                'state': TENTATIVE,
                'hits': 1,
                'missed': 0
                })

        outputs = [[*track['kf'].box(), track['id']]
                   for track in self.tracks
                   if track['state'] == CONFIRMED and track['missed'] == 0]
        
        return np.array(outputs) if outputs else EMPTY_OUTPUT


# Mapping of tracker method names to their corresponding classes
TRACKER_CLASSES = {
    'iou': IouTracker,
    'sort': SortTracker,
    'deepsort': DeepSortTracker,
    'bytetrack': ByteTracker
}


def build_tracker(method: str, *, frame_rate: float, stride: int = 1, max_age_s: float = 1.0, embedder: Embedder | None = None, **overrides):
    """
    Create a tracker whose lost-track lifetime is set in seconds.

    MOT17 runs at 14, 25 or 30 FPS, and frame skipping lowers the effective rate further, so a budget in frames would
    mean different amounts of video time per run. Converting from seconds keeps it identical (D010).

    Args:
        method: One of TRACKER_CLASSES.
        frame_rate: Source frames per second.
        stride: Process every stride-th frame.
        max_age_s: Seconds a lost track is kept before it is dropped.
        embedder: Appearance model, required for DeepSORT.
        **overrides: Tracker-specific settings, such as det_thresh.

    Returns:
        A tracker instance with an update(detections, image) method.

    Raises:
        ValueError: If DeepSORT is requested without an embedder.
    """

    # Convert the max_age from seconds to frames, ensuring at least 1 frame is allowed
    max_age = max(1, round(max_age_s * frame_rate / stride))
    if method == 'deepsort':
        if embedder is None:
            raise ValueError('DeepSORT needs an appearance embedder')
        overrides['embedder'] = embedder
    return TRACKER_CLASSES[method](max_age = max_age, **overrides)


def tracker_settings(tracker) -> dict:
    """
    Return a tracker's numeric settings for the run record.
    """
    return {
        key: value
        for key, value in vars(tracker).items()
        if not key.startswith('_') and isinstance(value, (int, float, bool))
    }


def track_run_dir(output_root: Path, sequence_name: str, detection_run: Path, stride: int, method: str) -> Path:
    """
    Return the folder for one tracker run on one detection cache.
    """
    sequence_dir = Path(output_root) / sequence_key(sequence_name)
    config = f'{Path(detection_run).name}_s{stride}'
    
    return sequence_dir / 'tracks' / config / method


def replay_tracker(tracker, dets_by_frame: dict[int, np.ndarray], frames: list[int], load_image: Callable[[int], np.ndarray] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Feed cached detections frame by frame and collect the tracks.

    Args:
        tracker: An instance from build_tracker.
        dets_by_frame: 0-based x1, y1, x2, y2, score arrays keyed by frame.
        frames: Frames to process, in order.
        load_image: Returns the BGR frame; only DeepSORT needs it.

    Returns:
        Tracks in MOT format (TRACK_COLUMNS, 1-based origin) and one timing
        row per frame. track_ms covers update() only: in a live pipeline
        the frame is already decoded for the detector.
    """

    # Initialize lists to hold tracking results and timing information
    track_rows = []
    timing_rows = []
    for frame in frames:
        dets = dets_by_frame.get(frame, EMPTY_OUTPUT)
        image = load_image(frame) if load_image else None

        start = time.perf_counter()
        output = tracker.update(dets, image = image)
        track_ms = (time.perf_counter() - start) * 1000.0
        timing_rows.append({'frame': frame, 'track_ms': track_ms})

        for x1, y1, x2, y2, track_id in output:
            track_rows.append((frame, int(track_id), x1 + 1.0, y1 + 1.0, x2 - x1, y2 - y1))

    df_tracks = pd.DataFrame(track_rows, columns = TRACK_COLUMNS)
    df_timing = pd.DataFrame(timing_rows)
    return df_tracks, df_timing


def save_tracks_mot(df_tracks: pd.DataFrame, path: Path) -> None:
    """
    Write tracks in the 10-column MOTChallenge submission format.
    """
    df_out = df_tracks.copy()
    df_out['conf'] = 1
    df_out['x3d'] = df_out['y3d'] = df_out['z3d'] = -1
    df_out.to_csv(path, header = False, index = False, float_format = '%.2f')


def load_tracks(run_dir: Path) -> pd.DataFrame:
    """
    Load tracks.txt from a tracker run folder.
    """
    columns = TRACK_COLUMNS + ['conf', 'x3d', 'y3d', 'z3d']
    df_tracks = pd.read_csv(Path(run_dir) / 'tracks.txt', header = None, names = columns)
    
    return df_tracks[TRACK_COLUMNS]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the tracking command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Replay cached detections through the trackers.')
    parser.add_argument('--sequence', type = Path, required = True)
    parser.add_argument('--detection-run', type = Path, required = True)
    parser.add_argument('--methods', nargs = '+', default = list(TRACKER_CLASSES), choices = list(TRACKER_CLASSES))
    parser.add_argument('--stride', type = int, default = 1)
    parser.add_argument('--max-age-s', type = float, default = 1.0)
    parser.add_argument('--device', default = '0')
    parser.add_argument('--output-root', type = Path, default = DEFAULT_OUTPUT_ROOT)
    
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run each requested tracker on one detection cache and save tracks.
    """
    # Parse command line arguments and load sequence information and detections
    args = parse_args(argv)
    info = load_sequence_info(args.sequence)
    df_detections = load_detections(args.detection_run)

    # Trackers work in 0-based corners; the cache is in MOT format.
    dets_by_frame = {}
    for frame, df_frame in df_detections.groupby('frame'):
        boxes = to_xyxy_zero_based(df_frame)
        scores = df_frame['score'].to_numpy()[:, None]
        dets_by_frame[int(frame)] = np.hstack([boxes, scores])
    frames = list(range(1, info.length + 1, args.stride))

    # Run each requested tracker method on the detections and save the results
    for method in args.methods:
        embedder = None
        load_image = None
        if method == 'deepsort':
            from assetiq.appearance import ResNetEmbedder

            embedder = ResNetEmbedder(device = args.device)

            # DeepSORT needs the frame image to compute appearance features, so define a loader function
            def load_image(frame: int) -> np.ndarray:
                
                return cv2.imread(str(info.frame_path(frame)))

        # Build the tracker instance with the specified method and parameters
        tracker = build_tracker(
            method,
            frame_rate = info.frame_rate,
            stride = args.stride,
            max_age_s = args.max_age_s,
            embedder = embedder
        )
        
        # Replay the tracker on the cached detections and collect the tracking results and timing information
        df_tracks, df_timing = replay_tracker(
            tracker,
            dets_by_frame,
            frames,
            load_image
        )

        # Save the tracking results and timing information to the appropriate output directory
        run_dir = track_run_dir(
            args.output_root,
            info.name,
            args.detection_run,
            args.stride,
            method
        )
        
        # Create the output directory if it doesn't exist and save the tracking results and timing information
        run_dir.mkdir(parents = True, exist_ok = True)
        save_tracks_mot(df_tracks, run_dir / 'tracks.txt')
        df_timing.to_csv(run_dir / 'timing.csv', index = False, float_format = '%.4f')
        run_record = {
            'sequence': info.name,
            'method': method,
            'stride': args.stride,
            'max_age_s': args.max_age_s,
            'detection_run': str(args.detection_run),
            'frames': frames,
            'settings': tracker_settings(tracker)
        }
        run_text = json.dumps(run_record, indent = 2)
        (run_dir / 'run.json').write_text(run_text, encoding = 'utf-8')

        n_ids = df_tracks['track_id'].nunique()
        mean_ms = df_timing['track_ms'].mean()
        print(f'{method:10s} {len(frames)} frames, {n_ids} track IDs')
        print(f'{mean_ms:.2f} ms per frame -> {run_dir}')


if __name__ == '__main__':
    main()