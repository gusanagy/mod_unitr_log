import math

import cv2
import numpy as np


def _rect_from_rbox(rbox):
    # rbox format: [cx, cy, dx, dy, heading(rad)]
    cx, cy, dx, dy, heading = float(rbox[0]), float(rbox[1]), float(rbox[2]), float(rbox[3]), float(rbox[4])
    angle_deg = -heading * 180.0 / math.pi
    return ((cx, cy), (max(dx, 0.0), max(dy, 0.0)), angle_deg)


def _intersection_area(rect_a, rect_b):
    inter_type, inter_pts = cv2.rotatedRectangleIntersection(rect_a, rect_b)
    if inter_type <= 0 or inter_pts is None:
        return 0.0
    hull = cv2.convexHull(inter_pts, returnPoints=True)
    return float(abs(cv2.contourArea(hull)))


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """
    CPU fallback for KITTI rotated IoU eval.
    Signature is intentionally identical to rotate_iou_gpu_eval.
    """
    del device_id  # keep compatibility with caller signature

    boxes = np.asarray(boxes, dtype=np.float32)
    query_boxes = np.asarray(query_boxes, dtype=np.float32)
    n, k = boxes.shape[0], query_boxes.shape[0]
    out = np.zeros((n, k), dtype=np.float32)
    if n == 0 or k == 0:
        return out

    for i in range(n):
        rect_a = _rect_from_rbox(boxes[i])
        area_a = float(rect_a[1][0] * rect_a[1][1])
        for j in range(k):
            rect_b = _rect_from_rbox(query_boxes[j])
            area_b = float(rect_b[1][0] * rect_b[1][1])
            inter = _intersection_area(rect_a, rect_b)
            if inter <= 0.0:
                continue

            if criterion == -1:
                denom = area_a + area_b - inter
            elif criterion == 0:
                denom = area_a
            elif criterion == 1:
                denom = area_b
            else:
                denom = 1.0

            if denom > 0.0:
                out[i, j] = inter / denom
    return out
