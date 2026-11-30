import pickle
import time
from pathlib import Path

import numpy as np
import torch
import tqdm
from PIL import Image

from pcdet.models import load_data_to_gpu
from pcdet.utils import common_utils


MAP_VIS_COLORS = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (230, 126, 34),
]


def _sanitize_frame_id(frame_id):
    text = str(frame_id)
    return text.replace('/', '_').replace('\\', '_')


def _mask_to_rgb(mask, threshold=0.5):
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[None, ...]

    h, w = mask.shape[-2:]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    active = mask >= threshold
    for idx in range(active.shape[0]):
        color = np.asarray(MAP_VIS_COLORS[idx % len(MAP_VIS_COLORS)], dtype=np.uint8)
        canvas[active[idx]] = color
    return canvas


def _save_map_predictions(predictions, output_dir, threshold=0.5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for pred in predictions:
        frame_id = _sanitize_frame_id(pred.get('frame_id', 'frame'))
        pred_rgb = _mask_to_rgb(pred['masks_bev'], threshold=threshold)
        gt_rgb = _mask_to_rgb(pred['gt_masks_bev'], threshold=0.5)

        Image.fromarray(pred_rgb).save(output_dir / f'{frame_id}_pred.png')
        Image.fromarray(gt_rgb).save(output_dir / f'{frame_id}_gt.png')
        np.savez_compressed(
            output_dir / f'{frame_id}_raw.npz',
            masks_bev=pred['masks_bev'].detach().cpu().numpy(),
            gt_masks_bev=pred['gt_masks_bev'].detach().cpu().numpy(),
        )


def statistics_info(cfg, ret_dict, metric, disp_dict):
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        metric['recall_roi_%s' % str(cur_thresh)] += ret_dict.get('roi_%s' % str(cur_thresh), 0)
        metric['recall_rcnn_%s' % str(cur_thresh)] += ret_dict.get('rcnn_%s' % str(cur_thresh), 0)
    metric['gt_num'] += ret_dict.get('gt', 0)
    min_thresh = cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST[0]
    disp_dict['recall_%s' % str(min_thresh)] = \
        '(%d, %d) / %d' % (metric['recall_roi_%s' % str(min_thresh)], metric['recall_rcnn_%s' % str(min_thresh)], metric['gt_num'])


def eval_one_epoch(cfg, args, model, dataloader, epoch_id, logger, dist_test=False, result_dir=None):
    result_dir.mkdir(parents=True, exist_ok=True)

    final_output_dir = result_dir / 'final_result' / 'data'
    if args.save_to_file:
        final_output_dir.mkdir(parents=True, exist_ok=True)

    metric = {
        'gt_num': 0,
    }
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        metric['recall_roi_%s' % str(cur_thresh)] = 0
        metric['recall_rcnn_%s' % str(cur_thresh)] = 0

    dataset = dataloader.dataset
    class_names = dataset.class_names
    det_annos = []

    if getattr(args, 'infer_time', False):
        start_iter = int(len(dataloader) * 0.1)
        infer_time_meter = common_utils.AverageMeter()

    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)
    if dist_test:
        num_gpus = torch.cuda.device_count()
        local_rank = cfg.LOCAL_RANK % num_gpus
        model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                broadcast_buffers=False
        )
    model.eval()

    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=len(dataloader), leave=True, desc='eval', dynamic_ncols=True)
    start_time = time.time()
    for i, batch_dict in enumerate(dataloader):
        load_data_to_gpu(batch_dict)

        if getattr(args, 'infer_time', False):
            start_time = time.time()

        with torch.no_grad():
            pred_dicts, ret_dict = model(batch_dict)

        disp_dict = {}

        if getattr(args, 'infer_time', False):
            inference_time = time.time() - start_time
            infer_time_meter.update(inference_time * 1000)
            # use ms to measure inference time
            disp_dict['infer_time'] = f'{infer_time_meter.val:.2f}({infer_time_meter.avg:.2f})'

        statistics_info(cfg, ret_dict, metric, disp_dict)
        annos = dataset.generate_prediction_dicts(
            batch_dict, pred_dicts, class_names,
            output_path=final_output_dir if args.save_to_file else None
        )
        det_annos += annos
        if cfg.LOCAL_RANK == 0:
            progress_bar.set_postfix(disp_dict)
            progress_bar.update()

    if cfg.LOCAL_RANK == 0:
        progress_bar.close()

    if dist_test:
        rank, world_size = common_utils.get_dist_info()
        det_annos = common_utils.merge_results_dist(det_annos, len(dataset), tmpdir=result_dir / 'tmpdir')
        metric = common_utils.merge_results_dist([metric], world_size, tmpdir=result_dir / 'tmpdir')

    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (time.time() - start_time) / len(dataloader.dataset)
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)

    if cfg.LOCAL_RANK != 0:
        return {}

    ret_dict = {}
    if dist_test:
        for key, val in metric[0].items():
            for k in range(1, world_size):
                metric[0][key] += metric[k][key]
        metric = metric[0]

    gt_num_cnt = metric['gt_num']
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        cur_roi_recall = metric['recall_roi_%s' % str(cur_thresh)] / max(gt_num_cnt, 1)
        cur_rcnn_recall = metric['recall_rcnn_%s' % str(cur_thresh)] / max(gt_num_cnt, 1)
        logger.info('recall_roi_%s: %f' % (cur_thresh, cur_roi_recall))
        logger.info('recall_rcnn_%s: %f' % (cur_thresh, cur_rcnn_recall))
        ret_dict['recall/roi_%s' % str(cur_thresh)] = cur_roi_recall
        ret_dict['recall/rcnn_%s' % str(cur_thresh)] = cur_rcnn_recall

    total_pred_objects = 0
    for anno in det_annos:
        total_pred_objects += anno['name'].__len__()
    logger.info('Average predicted number of objects(%d samples): %.3f'
                % (len(det_annos), total_pred_objects / max(1, len(det_annos))))

    with open(result_dir / 'result.pkl', 'wb') as f:
        pickle.dump(det_annos, f)

    result_str, result_dict = dataset.evaluation(
        det_annos, class_names,
        eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC,
        output_path=final_output_dir
    )

    logger.info(result_str)
    ret_dict.update(result_dict)

    logger.info('Result is saved to %s' % result_dir)
    logger.info('****************Evaluation done.*****************')
    return ret_dict

"""def eval_map_one_epoch(cfg, args, model, dataloader, epoch_id, logger, dist_test=False, result_dir=None):
    result_dir.mkdir(parents=True, exist_ok=True)

    final_output_dir = result_dir / 'final_result' / 'data'
    if args.save_to_file:
        final_output_dir.mkdir(parents=True, exist_ok=True)

    dataset = dataloader.dataset

    if getattr(args, 'infer_time', False):
        start_iter = int(len(dataloader) * 0.1)
        infer_time_meter = common_utils.AverageMeter()

    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)
    if dist_test:
        num_gpus = torch.cuda.device_count()
        local_rank = cfg.LOCAL_RANK % num_gpus
        model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                broadcast_buffers=False
        )
    model.eval()

    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=len(dataloader), leave=True, desc='eval', dynamic_ncols=True)
    start_time = time.time()
    all_preds_dict = []
    for i, batch_dict in enumerate(dataloader):
        load_data_to_gpu(batch_dict)

        if getattr(args, 'infer_time', False):
            start_time = time.time()

        with torch.no_grad():
            preds_dict = model(batch_dict)

        disp_dict = {}

        if getattr(args, 'infer_time', False):
            inference_time = time.time() - start_time
            infer_time_meter.update(inference_time * 1000)
            # use ms to measure inference time
            disp_dict['infer_time'] = f'{infer_time_meter.val:.2f}({infer_time_meter.avg:.2f})'
        all_preds_dict.extend(preds_dict)

        if cfg.LOCAL_RANK == 0:
            progress_bar.set_postfix(disp_dict)
            progress_bar.update()

    if cfg.LOCAL_RANK == 0:
        progress_bar.close()

    if dist_test:
        all_preds_dict = common_utils.merge_results_dist(all_preds_dict, len(dataset), tmpdir=result_dir / 'tmpdir')
    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (time.time() - start_time) / len(dataloader.dataset)
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)

    if cfg.LOCAL_RANK != 0:
        return {}

    metric = dataset.evaluation_map_segmentation(
        all_preds_dict
    )
    print(metric)
    logger.info('****************Evaluation done.*****************')
    return metric"""

def eval_map_one_epoch(cfg, args, model, dataloader, epoch_id, logger, dist_test=False, result_dir=None, max_samples=None):
    result_dir.mkdir(parents=True, exist_ok=True)
    final_output_dir = result_dir / 'final_result' / 'data'
    if args.save_to_file:
        final_output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = dataloader.dataset
    
    # Determinar quantas amostras processar
    total_samples = len(dataloader)
    if max_samples is not None:
        samples_to_process = min(max_samples, total_samples)
        logger.info(f'Avaliando apenas {samples_to_process} de {total_samples} amostras')
    else:
        samples_to_process = total_samples
        logger.info(f'Avaliando todas as {total_samples} amostras')
    
    if getattr(args, 'infer_time', False):
        start_iter = int(samples_to_process * 0.1)
        infer_time_meter = common_utils.AverageMeter()
    
    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)
    
    if dist_test:
        num_gpus = torch.cuda.device_count()
        local_rank = cfg.LOCAL_RANK % num_gpus
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            broadcast_buffers=False
        )
    
    model.eval()
    
    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=samples_to_process, leave=True, desc='eval', dynamic_ncols=True)
    
    start_time = time.time()
    all_preds_dict = []
    
    for i, batch_dict in enumerate(dataloader):
        # Parar quando atingir o número máximo de amostras
        if i >= samples_to_process:
            break
            
        load_data_to_gpu(batch_dict)
        
        if getattr(args, 'infer_time', False):
            start_time_iter = time.time()
        
        with torch.no_grad():
            preds_dict = model(batch_dict)
        
        disp_dict = {}
        
        if getattr(args, 'infer_time', False):
            inference_time = time.time() - start_time_iter
            infer_time_meter.update(inference_time * 1000)
            disp_dict['infer_time'] = f'{infer_time_meter.val:.2f}({infer_time_meter.avg:.2f})'
        
        all_preds_dict.extend(preds_dict)
        
        if cfg.LOCAL_RANK == 0:
            progress_bar.set_postfix(disp_dict)
            progress_bar.update()
    
    if cfg.LOCAL_RANK == 0:
        progress_bar.close()
    
    if dist_test:
        all_preds_dict = common_utils.merge_results_dist(all_preds_dict, samples_to_process, tmpdir=result_dir / 'tmpdir')
    
    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (time.time() - start_time) / samples_to_process
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)
    
    if cfg.LOCAL_RANK != 0:
        return {}

    if args.save_to_file:
        _save_map_predictions(all_preds_dict, final_output_dir)

    # Nota: Dependendo do dataset.evaluation_map_segmentation, pode ser necessário 
    # ajustar para trabalhar com um subconjunto dos dados
    metric = dataset.evaluation_map_segmentation(all_preds_dict)
    print(metric)
    logger.info('****************Evaluation done.*****************')
    return metric



if __name__ == '__main__':
    pass
