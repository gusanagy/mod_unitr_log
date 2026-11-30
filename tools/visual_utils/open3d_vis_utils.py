"""
Open3d visualization tool box
Written by Jihan YANG
All rights preserved from 2021 - present.
"""
import math

import open3d
import torch
import matplotlib
import numpy as np

box_colormap = [
    [1, 1, 1],
    [0, 1, 0],
    [0, 1, 1],
    [1, 1, 0],
]


def get_coor_colors(obj_labels):
    """
    Args:
        obj_labels: 1 is ground, labels > 1 indicates different instance cluster

    Returns:
        rgb: [N, 3]. color for each point.
    """
    colors = matplotlib.colors.XKCD_COLORS.values()
    max_color_num = obj_labels.max()

    color_list = list(colors)[:max_color_num+1]
    colors_rgba = [matplotlib.colors.to_rgba_array(color) for color in color_list]
    label_rgba = np.array(colors_rgba)[obj_labels]
    label_rgba = label_rgba.squeeze()[:, :3]

    return label_rgba


def build_class_color_map(class_names):
    unique = sorted(set(class_names))
    if not unique:
        return {}

    cmap = matplotlib.cm.get_cmap('tab20', max(1, len(unique)))
    color_map = {}
    for idx, name in enumerate(unique):
        rgba = cmap(idx)
        color_map[name] = tuple(float(v) for v in rgba[:3])
    return color_map


def make_point_cloud(points, point_colors=None, color_by_height=True):
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()

    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f'Expected points with shape [N, >=3], got {pts.shape}')

    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(pts[:, :3])

    if point_colors is not None:
        colors = np.asarray(point_colors, dtype=np.float64)
    elif color_by_height and pts.shape[0] > 0:
        z = pts[:, 2]
        z_span = float(z.max() - z.min())
        z_norm = (z - z.min()) / (z_span + 1e-6)
        colors = matplotlib.cm.get_cmap('viridis')(z_norm)[:, :3]
    else:
        colors = np.ones((pts.shape[0], 3), dtype=np.float64)

    pcd.colors = open3d.utility.Vector3dVector(colors)
    return pcd


def _make_heading_lines(box, color, forward_scale=0.7, arrow_scale=0.22):
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)

    length = max(0.6, l * forward_scale)
    arrow_len = max(0.25, length * arrow_scale)
    arrow_width = max(0.2, min(w * 0.35, arrow_len * 0.8))

    center = np.array([x, y, z], dtype=np.float64)
    tip = center + forward * length
    left_wing = tip - forward * arrow_len + left * arrow_width
    right_wing = tip - forward * arrow_len - left * arrow_width

    pts = np.stack([center, tip, left_wing, right_wing], axis=0)
    lines = np.array([[0, 1], [1, 2], [1, 3]], dtype=np.int32)
    colors = np.tile(np.asarray(color, dtype=np.float64), (lines.shape[0], 1))

    line_set = open3d.geometry.LineSet()
    line_set.points = open3d.utility.Vector3dVector(pts)
    line_set.lines = open3d.utility.Vector2iVector(lines)
    line_set.colors = open3d.utility.Vector3dVector(colors)
    return line_set


def make_boxes_with_heading(boxes, box_labels=None, default_color=(0, 1, 0), class_color_map=None):
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()

    boxes = np.asarray(boxes)
    if boxes.size == 0:
        return []
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError(f'Expected boxes with shape [N, >=7], got {boxes.shape}')

    geometries = []
    labels = list(box_labels) if box_labels is not None else [None] * boxes.shape[0]
    for box, label in zip(boxes, labels):
        color = default_color
        if label is not None and class_color_map is not None:
            color = class_color_map.get(label, default_color)

        line_set, _ = translate_boxes_to_open3d_instance(box)
        line_set.paint_uniform_color(color)
        geometries.append(line_set)
        geometries.append(_make_heading_lines(box, color))
    return geometries


def draw_scenes(points, gt_boxes=None, ref_boxes=None, ref_labels=None, ref_scores=None, point_colors=None, draw_origin=True):
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(gt_boxes, torch.Tensor):
        gt_boxes = gt_boxes.cpu().numpy()
    if isinstance(ref_boxes, torch.Tensor):
        ref_boxes = ref_boxes.cpu().numpy()

    vis = open3d.visualization.Visualizer()
    vis.create_window()

    vis.get_render_option().point_size = 1.0
    vis.get_render_option().background_color = np.zeros(3)

    # draw origin
    if draw_origin:
        axis_pcd = open3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
        vis.add_geometry(axis_pcd)

    pts = open3d.geometry.PointCloud()
    pts.points = open3d.utility.Vector3dVector(points[:, :3])

    vis.add_geometry(pts)
    if point_colors is None:
        pts.colors = open3d.utility.Vector3dVector(np.ones((points.shape[0], 3)))
    else:
        pts.colors = open3d.utility.Vector3dVector(point_colors)

    if gt_boxes is not None:
        vis = draw_box(vis, gt_boxes, (0, 0, 1))

    if ref_boxes is not None:
        vis = draw_box(vis, ref_boxes, (0, 1, 0), ref_labels, ref_scores)

    vis.run()
    vis.destroy_window()


def draw_dataset_frame_with_boxes(
    points,
    boxes=None,
    box_labels=None,
    point_colors=None,
    draw_origin=True,
    point_size=1.0,
    window_name='Open3D GT Viewer',
):
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()

    vis = open3d.visualization.Visualizer()
    vis.create_window(window_name=window_name)
    render_option = vis.get_render_option()
    render_option.point_size = float(point_size)
    render_option.background_color = np.zeros(3)

    if draw_origin:
        vis.add_geometry(open3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0]))

    pcd = make_point_cloud(points, point_colors=point_colors)
    vis.add_geometry(pcd)

    if boxes is not None:
        class_color_map = build_class_color_map(box_labels or [])
        for geom in make_boxes_with_heading(
            boxes=boxes,
            box_labels=box_labels,
            default_color=(1, 0, 0),
            class_color_map=class_color_map,
        ):
            vis.add_geometry(geom)

    vis.run()
    vis.destroy_window()


def translate_boxes_to_open3d_instance(gt_boxes):
    """
             4-------- 6
           /|         /|
          5 -------- 3 .
          | |        | |
          . 7 -------- 1
          |/         |/
          2 -------- 0
    """
    center = gt_boxes[0:3]
    lwh = gt_boxes[3:6]
    axis_angles = np.array([0, 0, gt_boxes[6] + 1e-10])
    rot = open3d.geometry.get_rotation_matrix_from_axis_angle(axis_angles)
    box3d = open3d.geometry.OrientedBoundingBox(center, rot, lwh)

    line_set = open3d.geometry.LineSet.create_from_oriented_bounding_box(box3d)

    # import ipdb; ipdb.set_trace(context=20)
    lines = np.asarray(line_set.lines)
    lines = np.concatenate([lines, np.array([[1, 4], [7, 6]])], axis=0)

    line_set.lines = open3d.utility.Vector2iVector(lines)

    return line_set, box3d


def draw_box(vis, gt_boxes, color=(0, 1, 0), ref_labels=None, score=None):
    for i in range(gt_boxes.shape[0]):
        line_set, box3d = translate_boxes_to_open3d_instance(gt_boxes[i])
        if ref_labels is None:
            line_set.paint_uniform_color(color)
        else:
            line_set.paint_uniform_color(box_colormap[ref_labels[i]])

        vis.add_geometry(line_set)

        # if score is not None:
        #     corners = box3d.get_box_points()
        #     vis.add_3d_label(corners[5], '%.2f' % score[i])
    return vis
