#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from easydict import EasyDict
from matplotlib.patches import Polygon
from PIL import Image

from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import __all__ as DATASET_REGISTRY
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import box_utils


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DET_CFG = REPO_ROOT / "tools/cfgs/custom_models/bev_record_unitr.yaml"
DEFAULT_DET_CKPT = REPO_ROOT / "output/cfgs/custom_models/bev_record_unitr/train_from_finetune_weights/ckpt/checkpoint_epoch_500.pth"
DEFAULT_MAP_CFG = REPO_ROOT / "tools/cfgs/custom_models/bev_record_unitr_map.yaml"
DEFAULT_MAP_CKPT = REPO_ROOT / "output/cfgs/custom_models/bev_record_unitr_map/map_bootstrap_1ep/ckpt/checkpoint_epoch_1.pth"

CLASS_COLORS = {
    "carga": "#ff8c42",
    "estrutura": "#c44dff",
    "humano": "#35c759",
    "maquina": "#ff5a5f",
    "navegavel": "#00bcd4",
    "obstrucao": "#8d6e63",
}

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


class StdLogger:
    def info(self, msg, *args):
        if args:
            msg = msg % args
        print(msg)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualizacao qualitativa de deteccao + mapa BEV a partir de uma imagem do dataset"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Caminho para uma imagem do dataset, ex.: data/.../data/zed_left/<timestamp>.png",
    )
    parser.add_argument("--det-cfg", type=str, default=str(DEFAULT_DET_CFG))
    parser.add_argument("--det-ckpt", type=str, default=str(DEFAULT_DET_CKPT))
    parser.add_argument("--map-cfg", type=str, default=str(DEFAULT_MAP_CFG))
    parser.add_argument("--map-ckpt", type=str, default=str(DEFAULT_MAP_CKPT))
    parser.add_argument("--score-thresh", type=float, default=0.2)
    parser.add_argument("--seg-thresh", type=float, default=0.5)
    parser.add_argument("--map-crop-m", type=float, default=90.0)
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="PNG de saida. Default: output/qualitative_vis/<frame>_<camera>.png",
    )
    parser.add_argument("--show", action="store_true", default=False, help="Abre a figura com matplotlib")
    return parser.parse_args()


def setup_matplotlib(show: bool):
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def load_config(cfg_path: Path) -> EasyDict:
    cfg = EasyDict()
    cfg.ROOT_DIR = REPO_ROOT
    cfg.LOCAL_RANK = 0
    cfg_from_yaml_file(str(cfg_path), cfg)
    return cfg


def read_split_ids(dataset_root: Path, split_name: str) -> List[str]:
    split_file = dataset_root / "ImageSets" / f"{split_name}.txt"
    if not split_file.exists():
        return []
    return [line.strip() for line in split_file.read_text().splitlines() if line.strip()]


def infer_split(dataset_root: Path, frame_id: str) -> str:
    for split_name in ("val", "train"):
        if frame_id in set(read_split_ids(dataset_root, split_name)):
            return split_name
    raise ValueError(f"Frame {frame_id} nao encontrado em ImageSets/train.txt nem ImageSets/val.txt")


def adapt_cfg_for_split(cfg: EasyDict, split_name: str) -> EasyDict:
    out = copy.deepcopy(cfg)
    out.DATA_CONFIG.DATA_SPLIT.test = split_name
    if split_name == "train":
        out.DATA_CONFIG.INFO_PATH.test = list(out.DATA_CONFIG.INFO_PATH.train)
    elif split_name == "val":
        out.DATA_CONFIG.INFO_PATH.test = list(out.DATA_CONFIG.INFO_PATH.test)
    else:
        raise ValueError(f"Split nao suportado: {split_name}")
    return out


def build_dataset(cfg: EasyDict, logger: StdLogger):
    dataset_cls = DATASET_REGISTRY[cfg.DATA_CONFIG.DATASET]
    root_path = (cfg.ROOT_DIR / cfg.DATA_CONFIG.DATA_PATH).resolve()
    return dataset_cls(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=root_path,
        logger=logger,
    )


def find_sample_index(dataset, frame_id: str) -> int:
    for idx, info in enumerate(dataset.custom_infos):
        if info["point_cloud"]["lidar_idx"] == frame_id:
            return idx
    raise ValueError(f"Frame {frame_id} nao encontrado nos infos carregados")


def build_model(cfg: EasyDict, dataset, ckpt_path: Path, logger: StdLogger):
    model = build_network(model_cfg=copy.deepcopy(cfg.MODEL), num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=False)
    model.cuda()
    model.eval()
    return model


def get_image_norm_stats(cfg: EasyDict) -> Tuple[np.ndarray, np.ndarray]:
    for processor in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if processor.NAME == "image_normalize":
            mean = np.asarray(processor.mean, dtype=np.float32).reshape(3, 1, 1)
            std = np.asarray(processor.std, dtype=np.float32).reshape(3, 1, 1)
            return mean, std
    raise ValueError("Nao encontrei image_normalize na configuracao")


def get_raster_map_processor(cfg: EasyDict):
    for processor in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if processor.NAME == "load_bev_segmentation_raster":
            return processor
    raise ValueError("Nao encontrei load_bev_segmentation_raster na configuracao")


def get_camera_name_from_path(image_path: Path, camera_dir_map: Dict[str, str]) -> str:
    image_path_posix = image_path.as_posix()
    parent_name = image_path.parent.name
    for camera_name, rel_dir in camera_dir_map.items():
        rel_dir_posix = Path(rel_dir).as_posix().rstrip("/")
        if image_path_posix.endswith(f"{rel_dir_posix}/{image_path.name}"):
            return camera_name
        if parent_name == Path(rel_dir).name or parent_name == camera_name:
            return camera_name
    raise ValueError(f"Nao consegui inferir a camera a partir de {image_path}")


def unnormalize_image(image_tensor: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    image = image_tensor.detach().cpu().numpy().astype(np.float32)
    image = image * std + mean
    image = np.clip(image, 0.0, 1.0)
    return np.transpose(image, (1, 2, 0))


def box_bottom_corners_xy(boxes_lidar: np.ndarray) -> np.ndarray:
    corners = box_utils.boxes_to_corners_3d(boxes_lidar[:, :7])
    return corners[:, [0, 1, 2, 3], :2]


def project_boxes_to_image(
    boxes_lidar: np.ndarray,
    lidar2image: np.ndarray,
    img_aug_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    corners_3d = box_utils.boxes_to_corners_3d(boxes_lidar[:, :7]).astype(np.float32)
    corners_h = np.concatenate(
        [corners_3d, np.ones((corners_3d.shape[0], corners_3d.shape[1], 1), dtype=np.float32)],
        axis=-1,
    )
    proj = corners_h @ lidar2image.T
    depths = proj[..., 2]
    valid = depths > 1e-4

    xy = np.zeros((corners_3d.shape[0], corners_3d.shape[1], 2), dtype=np.float32)
    xy[..., 0] = proj[..., 0] / np.clip(depths, 1e-4, None)
    xy[..., 1] = proj[..., 1] / np.clip(depths, 1e-4, None)

    xy_h = np.concatenate(
        [
            xy,
            np.ones((xy.shape[0], xy.shape[1], 1), dtype=np.float32),
            np.ones((xy.shape[0], xy.shape[1], 1), dtype=np.float32),
        ],
        axis=-1,
    )
    xy_aug = xy_h @ img_aug_matrix.T
    return xy_aug[..., :2], valid


def draw_projected_boxes(
    ax,
    image_rgb: np.ndarray,
    boxes_lidar: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    lidar2image: np.ndarray,
    img_aug_matrix: np.ndarray,
    score_thresh: float,
):
    ax.imshow(image_rgb)
    ax.set_title("Imagem de entrada com deteccoes")
    ax.axis("off")

    if boxes_lidar.size == 0:
        return

    corners_2d, valid_mask = project_boxes_to_image(boxes_lidar, lidar2image, img_aug_matrix)
    for idx in range(boxes_lidar.shape[0]):
        score = float(scores[idx])
        if score < score_thresh:
            continue
        label_idx = int(labels[idx]) - 1
        class_name = class_names[label_idx]
        color = CLASS_COLORS.get(class_name, "#ffcc00")
        visible = valid_mask[idx]
        for start, end in BOX_EDGES:
            if visible[start] and visible[end]:
                p0 = corners_2d[idx, start]
                p1 = corners_2d[idx, end]
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=1.4)

        if visible.any():
            p = corners_2d[idx, visible][0]
            ax.text(
                p[0],
                p[1],
                f"{class_name} {score:.2f}",
                color="white",
                fontsize=8,
                bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
            )


def draw_bev_detections(
    ax,
    points: np.ndarray,
    boxes_lidar: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    score_thresh: float,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
):
    mask = (
        (points[:, 0] >= xlim[0]) & (points[:, 0] <= xlim[1]) &
        (points[:, 1] >= ylim[0]) & (points[:, 1] <= ylim[1])
    )
    if np.any(mask):
        ax.scatter(points[mask, 0], points[mask, 1], s=0.3, c="black", alpha=0.35)

    if boxes_lidar.size > 0:
        bottoms = box_bottom_corners_xy(boxes_lidar)
        for idx in range(boxes_lidar.shape[0]):
            score = float(scores[idx])
            if score < score_thresh:
                continue
            label_idx = int(labels[idx]) - 1
            class_name = class_names[label_idx]
            color = CLASS_COLORS.get(class_name, "#ffcc00")
            poly = Polygon(bottoms[idx], closed=True, fill=False, edgecolor=color, linewidth=1.8)
            ax.add_patch(poly)
            cx, cy = boxes_lidar[idx, 0], boxes_lidar[idx, 1]
            ax.text(cx, cy, f"{class_name}\n{score:.2f}", color=color, fontsize=7)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", "box")
    ax.grid(alpha=0.2)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("BEV da deteccao")


def render_local_segmentation(ax, pred_mask: np.ndarray, gt_mask: Optional[np.ndarray], threshold: float):
    heatmap = pred_mask.astype(np.float32)
    ax.imshow(heatmap, cmap="viridis", origin="upper", vmin=0.0, vmax=1.0)
    ax.contour(pred_mask >= threshold, levels=[0.5], colors=["red"], linewidths=1.0)
    if gt_mask is not None:
        ax.contour(gt_mask.astype(np.float32), levels=[0.5], colors=["white"], linewidths=0.9)
    ax.set_title("Segmentacao local BEV")
    ax.set_xlabel("X local")
    ax.set_ylabel("Y local")


def render_combined_local_bev(
    ax,
    pred_mask: np.ndarray,
    boxes_lidar: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    score_thresh: float,
    seg_thresh: float,
    xbound: Sequence[float],
    ybound: Sequence[float],
):
    h, w = pred_mask.shape
    canvas = np.zeros((h, w, 3), dtype=np.float32)

    active = pred_mask >= seg_thresh
    canvas[..., 1] = np.where(active, 0.72, 0.08)
    canvas[..., 0] = np.where(active, 0.12, 0.08)
    canvas[..., 2] = np.where(active, 0.18, 0.08)

    ax.imshow(canvas, origin="upper")

    if boxes_lidar.size > 0:
        bottoms = box_bottom_corners_xy(boxes_lidar)
        for idx in range(boxes_lidar.shape[0]):
            score = float(scores[idx])
            if score < score_thresh:
                continue
            label_idx = int(labels[idx]) - 1
            class_name = class_names[label_idx]
            color = CLASS_COLORS.get(class_name, "#ffcc00")

            px = (bottoms[idx][:, 0] - xbound[0]) / xbound[2]
            py = (ybound[1] - bottoms[idx][:, 1]) / ybound[2]
            poly = np.stack([px, py], axis=-1)
            ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor=color, linewidth=1.8))

            cx = (boxes_lidar[idx, 0] - xbound[0]) / xbound[2]
            cy = (ybound[1] - boxes_lidar[idx, 1]) / ybound[2]
            ax.text(
                cx,
                cy,
                f"{class_name}\n{score:.2f}",
                color="white",
                fontsize=7,
                bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
            )

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title("Objetos sobre espaco navegavel inferido")
    ax.set_xlabel("X local")
    ax.set_ylabel("Y local")


def load_static_map(map_dir: Path):
    yaml_path = map_dir / "static_map.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Mapa yaml nao encontrado: {yaml_path}")
    with open(yaml_path, "r") as f:
        map_meta = yaml.safe_load(f)
    image_path = (yaml_path.parent / map_meta["image"]).resolve()
    map_gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    map_rgb = np.stack([map_gray, map_gray, map_gray], axis=-1)
    origin_xy = tuple(float(v) for v in map_meta.get("origin", [0.0, 0.0, 0.0])[:2])
    resolution = float(map_meta.get("resolution", 0.05))
    return map_rgb, origin_xy, resolution


def local_mask_to_global_pixels(
    pred_mask: np.ndarray,
    threshold: float,
    xbound: Sequence[float],
    ybound: Sequence[float],
    ref_from_car: np.ndarray,
    car_from_global: np.ndarray,
    lidar_aug_matrix: np.ndarray,
    map_origin_xy: Tuple[float, float],
    map_resolution: float,
    map_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    point2lidar = np.linalg.inv(lidar_aug_matrix)
    lidar2ego = np.linalg.inv(ref_from_car)
    ego2global = np.linalg.inv(car_from_global)
    lidar2global = ego2global @ lidar2ego @ point2lidar

    active = pred_mask >= threshold
    row_idx, col_idx = np.where(active)
    if row_idx.size == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    x = xbound[0] + (col_idx.astype(np.float64) + 0.5) * xbound[2]
    y = ybound[1] - (row_idx.astype(np.float64) + 0.5) * ybound[2]
    local_points = np.stack([x, y, np.zeros_like(x), np.ones_like(x)], axis=-1)
    global_points = (lidar2global @ local_points.T).T

    px = np.round((global_points[:, 0] - map_origin_xy[0]) / map_resolution).astype(np.int32)
    py = np.round(map_shape[0] - 1 - (global_points[:, 1] - map_origin_xy[1]) / map_resolution).astype(np.int32)
    valid = (px >= 0) & (px < map_shape[1]) & (py >= 0) & (py < map_shape[0])
    return px[valid], py[valid]


def local_boxes_to_global_pixels(
    boxes_lidar: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    score_thresh: float,
    ref_from_car: np.ndarray,
    car_from_global: np.ndarray,
    lidar_aug_matrix: np.ndarray,
    map_origin_xy: Tuple[float, float],
    map_resolution: float,
    map_shape: Tuple[int, int],
):
    point2lidar = np.linalg.inv(lidar_aug_matrix)
    lidar2ego = np.linalg.inv(ref_from_car)
    ego2global = np.linalg.inv(car_from_global)
    lidar2global = ego2global @ lidar2ego @ point2lidar

    polygons = []
    if boxes_lidar.size == 0:
        return polygons

    bottoms = box_bottom_corners_xy(boxes_lidar)
    for idx in range(boxes_lidar.shape[0]):
        score = float(scores[idx])
        if score < score_thresh:
            continue
        corners_xy = bottoms[idx]
        corners_h = np.concatenate(
            [corners_xy, np.zeros((corners_xy.shape[0], 1), dtype=np.float32), np.ones((corners_xy.shape[0], 1), dtype=np.float32)],
            axis=-1,
        )
        global_corners = (lidar2global @ corners_h.T).T
        px = (global_corners[:, 0] - map_origin_xy[0]) / map_resolution
        py = map_shape[0] - 1 - (global_corners[:, 1] - map_origin_xy[1]) / map_resolution
        label_idx = int(labels[idx]) - 1
        polygons.append(
            {
                "points": np.stack([px, py], axis=-1),
                "color": CLASS_COLORS.get(class_names[label_idx], "#ffcc00"),
                "name": class_names[label_idx],
                "score": score,
            }
        )
    return polygons


def crop_map_image(image: np.ndarray, center_px: Tuple[int, int], radius_px: int) -> Tuple[np.ndarray, int, int]:
    cy, cx = center_px[1], center_px[0]
    h, w = image.shape[:2]
    x0 = max(0, cx - radius_px)
    x1 = min(w, cx + radius_px)
    y0 = max(0, cy - radius_px)
    y1 = min(h, cy + radius_px)
    return image[y0:y1, x0:x1], x0, y0


def get_free_gpu_memory_mb() -> Optional[int]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        first_line = result.stdout.strip().splitlines()[0]
        return int(first_line.strip())
    except Exception:
        return None


def render_map_overlay(
    ax,
    map_rgb: np.ndarray,
    pred_mask: np.ndarray,
    boxes_lidar: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    score_thresh: float,
    seg_thresh: float,
    raster_cfg,
    ref_from_car: np.ndarray,
    car_from_global: np.ndarray,
    lidar_aug_matrix: np.ndarray,
    map_origin_xy: Tuple[float, float],
    map_resolution: float,
    map_crop_m: float,
):
    overlay = map_rgb.copy()
    px, py = local_mask_to_global_pixels(
        pred_mask=pred_mask,
        threshold=seg_thresh,
        xbound=raster_cfg.xbound,
        ybound=raster_cfg.ybound,
        ref_from_car=ref_from_car,
        car_from_global=car_from_global,
        lidar_aug_matrix=lidar_aug_matrix,
        map_origin_xy=map_origin_xy,
        map_resolution=map_resolution,
        map_shape=overlay.shape[:2],
    )
    overlay[py, px] = np.array([255, 64, 64], dtype=np.uint8)

    ego2global = np.linalg.inv(car_from_global)
    center_global = ego2global[:2, 3]
    center_px = int(round((center_global[0] - map_origin_xy[0]) / map_resolution))
    center_py = int(round(overlay.shape[0] - 1 - (center_global[1] - map_origin_xy[1]) / map_resolution))
    radius_px = max(50, int(round(map_crop_m / map_resolution)))

    crop_rgb, x0, y0 = crop_map_image(overlay, (center_px, center_py), radius_px)
    ax.imshow(crop_rgb)

    polygons = local_boxes_to_global_pixels(
        boxes_lidar=boxes_lidar,
        scores=scores,
        labels=labels,
        class_names=class_names,
        score_thresh=score_thresh,
        ref_from_car=ref_from_car,
        car_from_global=car_from_global,
        lidar_aug_matrix=lidar_aug_matrix,
        map_origin_xy=map_origin_xy,
        map_resolution=map_resolution,
        map_shape=overlay.shape[:2],
    )
    for poly in polygons:
        shifted = poly["points"].copy()
        shifted[:, 0] -= x0
        shifted[:, 1] -= y0
        ax.add_patch(Polygon(shifted, closed=True, fill=False, edgecolor=poly["color"], linewidth=1.6))

    ax.scatter([center_px - x0], [center_py - y0], s=40, c="yellow", marker="x")
    ax.set_title("Mapa estatico + segmentacao + deteccoes")
    ax.axis("off")


def main():
    args = parse_args()
    plt = setup_matplotlib(args.show)

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Imagem nao encontrada: {image_path}")

    map_cfg = load_config(Path(args.map_cfg).resolve())
    det_cfg = load_config(Path(args.det_cfg).resolve())

    dataset_root = (map_cfg.ROOT_DIR / map_cfg.DATA_CONFIG.DATA_PATH).resolve()
    frame_id = image_path.stem
    split_name = infer_split(dataset_root, frame_id)

    map_cfg = adapt_cfg_for_split(map_cfg, split_name)
    det_cfg = adapt_cfg_for_split(det_cfg, split_name)

    logger = StdLogger()
    dataset = build_dataset(map_cfg, logger)
    sample_index = find_sample_index(dataset, frame_id)
    sample = dataset[sample_index]

    free_gpu_mb = get_free_gpu_memory_mb()
    if free_gpu_mb is not None and free_gpu_mb < 1024:
        raise RuntimeError(
            f"GPU com pouca memoria livre ({free_gpu_mb} MB). "
            "Feche outros processos CUDA e rode novamente."
        )

    camera_dir_map = dict(map_cfg.DATA_CONFIG.CAMERA_CONFIG.CAMERA_DIR_MAP)
    camera_name = get_camera_name_from_path(image_path, camera_dir_map)
    camera_order = list(map_cfg.DATA_CONFIG.CAMERA_CONFIG.CAMERA_ORDER)
    camera_idx = camera_order.index(camera_name)

    mean, std = get_image_norm_stats(map_cfg)
    image_rgb = unnormalize_image(sample["camera_imgs"][camera_idx], mean, std)

    det_batch = dataset.collate_batch([copy.deepcopy(sample)])
    map_batch = dataset.collate_batch([copy.deepcopy(sample)])

    det_model = build_model(det_cfg, dataset, Path(args.det_ckpt).resolve(), logger)
    load_data_to_gpu(det_batch)
    with torch.no_grad():
        det_preds, _ = det_model(det_batch)
    del det_model
    torch.cuda.empty_cache()

    map_model = build_model(map_cfg, dataset, Path(args.map_ckpt).resolve(), logger)
    load_data_to_gpu(map_batch)
    with torch.no_grad():
        map_preds = map_model(map_batch)
    del map_model
    torch.cuda.empty_cache()

    det_pred = det_preds[0]
    map_pred = map_preds[0]

    pred_boxes = det_pred["pred_boxes"].detach().cpu().numpy()
    pred_scores = det_pred["pred_scores"].detach().cpu().numpy()
    pred_labels = det_pred["pred_labels"].detach().cpu().numpy()

    pred_mask = map_pred["masks_bev"].detach().cpu().numpy()[0]
    gt_mask = None
    if "gt_masks_bev" in sample:
        gt_mask = np.asarray(sample["gt_masks_bev"][0], dtype=np.float32)

    lidar2image = np.asarray(sample["lidar2image"][camera_idx], dtype=np.float32)
    img_aug_matrix = np.asarray(sample["img_aug_matrix"][camera_idx], dtype=np.float32)

    raster_cfg = get_raster_map_processor(map_cfg)
    map_dir = (map_cfg.ROOT_DIR / raster_cfg.map_dir).resolve()
    map_rgb, map_origin_xy, map_resolution = load_static_map(map_dir)

    ref_from_car = np.asarray(sample["ref_from_car"], dtype=np.float32)
    car_from_global = np.asarray(sample["car_from_global"], dtype=np.float32)
    lidar_aug_matrix = np.asarray(sample["lidar_aug_matrix"], dtype=np.float32)

    output_path = Path(args.output) if args.output else (
        REPO_ROOT / "output/qualitative_vis" / f"{frame_id}_{camera_name}.png"
    )
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    draw_projected_boxes(
        ax=axes[0, 0],
        image_rgb=image_rgb,
        boxes_lidar=pred_boxes,
        scores=pred_scores,
        labels=pred_labels,
        class_names=det_cfg.CLASS_NAMES,
        lidar2image=lidar2image,
        img_aug_matrix=img_aug_matrix,
        score_thresh=args.score_thresh,
    )
    draw_bev_detections(
        ax=axes[0, 1],
        points=np.asarray(sample["points"], dtype=np.float32),
        boxes_lidar=pred_boxes,
        scores=pred_scores,
        labels=pred_labels,
        class_names=det_cfg.CLASS_NAMES,
        score_thresh=args.score_thresh,
        xlim=(float(det_cfg.DATA_CONFIG.POINT_CLOUD_RANGE[0]), float(det_cfg.DATA_CONFIG.POINT_CLOUD_RANGE[3])),
        ylim=(float(det_cfg.DATA_CONFIG.POINT_CLOUD_RANGE[1]), float(det_cfg.DATA_CONFIG.POINT_CLOUD_RANGE[4])),
    )
    render_local_segmentation(axes[0, 2], pred_mask=pred_mask, gt_mask=gt_mask, threshold=args.seg_thresh)
    render_combined_local_bev(
        ax=axes[1, 0],
        pred_mask=pred_mask,
        boxes_lidar=pred_boxes,
        scores=pred_scores,
        labels=pred_labels,
        class_names=det_cfg.CLASS_NAMES,
        score_thresh=args.score_thresh,
        seg_thresh=args.seg_thresh,
        xbound=raster_cfg.xbound,
        ybound=raster_cfg.ybound,
    )
    render_map_overlay(
        ax=axes[1, 1],
        map_rgb=map_rgb,
        pred_mask=pred_mask,
        boxes_lidar=pred_boxes,
        scores=pred_scores,
        labels=pred_labels,
        class_names=det_cfg.CLASS_NAMES,
        score_thresh=args.score_thresh,
        seg_thresh=args.seg_thresh,
        raster_cfg=raster_cfg,
        ref_from_car=ref_from_car,
        car_from_global=car_from_global,
        lidar_aug_matrix=lidar_aug_matrix,
        map_origin_xy=map_origin_xy,
        map_resolution=map_resolution,
        map_crop_m=args.map_crop_m,
    )
    axes[1, 2].axis("off")

    fig.suptitle(
        f"Frame {frame_id} | camera={camera_name} | split={split_name}",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    print(f"Visualizacao salva em: {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
