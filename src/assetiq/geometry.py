"""
Box overlap and one-to-one assignment, shared by tracking and evaluation.

Every function here works on 0-based corner boxes (x1, y1, x2, y2) in pixels.

Use assetiq.mot.to_xyxy_zero_based to get there from MOT format.
"""

# Import required libraries
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise intersection over union of two sets of boxes.

    Args:
        boxes_a: Array of shape (n, 4) with x1, y1, x2, y2.
        boxes_b: Array of shape (m, 4) with x1, y1, x2, y2.

    Returns:
        Array of shape (n, m) with values between 0 and 1.
    """

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        
        return np.zeros((len(boxes_a), len(boxes_b)))

    # Broadcasting (n, 1, 4) against (1, m, 4) compares every pair at once
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    left = np.maximum(a[..., 0], b[..., 0])
    top = np.maximum(a[..., 1], b[..., 1])
    right = np.minimum(a[..., 2], b[..., 2])
    bottom = np.minimum(a[..., 3], b[..., 3])
    width = np.clip(right - left, 0, None)
    height = np.clip(bottom - top, 0, None)
    intersection = width * height

    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - intersection
    
    return np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0)


def match_by_cost(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """
    Find the cheapest one-to-one assignment, then drop costly pairs.

    The Hungarian algorithm minimizes the total cost over all rows and columns, so a box is never claimed twice.
    Pairs above max_cost are then discarded, which is how an IoU threshold enters the matching.

    Args:
        cost: Array of shape (n, m); lower means a better match.
        max_cost: Largest cost accepted for a pair.

    Returns:
        Matched (row, column) pairs, unmatched rows and unmatched columns.
    """
    
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    row_idx, col_idx = linear_sum_assignment(cost)
    matches = [(int(row), int(col)) for row, col in zip(row_idx, col_idx) if cost[row, col] <= max_cost]
    matched_rows = {row for row, _ in matches}
    matched_cols = {col for _, col in matches}
    unmatched_rows = [row for row in range(n_rows) if row not in matched_rows]
    unmatched_cols = [col for col in range(n_cols) if col not in matched_cols]
    
    return matches, unmatched_rows, unmatched_cols
