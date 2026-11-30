import _init_path
import argparse
import contextlib
import datetime
import glob
import io
import os
import re
from pathlib import Path
from test import repeat_eval_ckpt

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import train_model
from train_utils.loss_utils import save_epoch_history_csv, plot_epoch_losses
from train_utils.experiment_meta import write_experiment_meta


def load_pretrained_with_filters(model, filename, logger, to_cpu=False, ignore_regex_list=None):
    if not os.path.isfile(filename):
        raise FileNotFoundError(filename)

    logger.info('==> Loading pretrained parameters from %s to %s' % (filename, 'CPU' if to_cpu else 'GPU'))
    loc_type = torch.device('cpu') if to_cpu else None
    checkpoint = torch.load(filename, map_location=loc_type)

    if isinstance(checkpoint, dict):
        if 'model_state' in checkpoint:
            model_state_disk = checkpoint['model_state']
        elif 'state_dict' in checkpoint:
            model_state_disk = checkpoint['state_dict']
        else:
            model_state_disk = checkpoint
        version = checkpoint.get("version", None)
        if version is not None:
            logger.info('==> Pretrained checkpoint version: %s' % version)
    else:
        model_state_disk = checkpoint

    # Handle checkpoints saved from DDP wrappers.
    if len(model_state_disk) > 0 and all(k.startswith('module.') for k in model_state_disk.keys()):
        model_state_disk = {k[7:]: v for k, v in model_state_disk.items()}

    compiled_patterns = [re.compile(pat) for pat in (ignore_regex_list or [])]
    skipped_keys = []
    filtered_state = {}
    for key, val in model_state_disk.items():
        if any(p.search(key) for p in compiled_patterns):
            skipped_keys.append(key)
            continue
        filtered_state[key] = val

    if len(skipped_keys) > 0:
        logger.info('==> Ignored %d pretrained keys by filter patterns', len(skipped_keys))
        preview = 40
        for key in skipped_keys[:preview]:
            logger.info('  ignored: %s', key)
        if len(skipped_keys) > preview:
            logger.info('  ... (%d more ignored keys)', len(skipped_keys) - preview)

    with io.StringIO() as load_stdout, contextlib.redirect_stdout(load_stdout):
        state_dict, update_model_state = model._load_state_dict(filtered_state, strict=False)
        raw_load_logs = load_stdout.getvalue().strip().splitlines()

    if len(raw_load_logs) > 0:
        logger.info('==> Ignored %d raw loader messages from legacy checkpoint compatibility', len(raw_load_logs))
        preview = 20
        for msg in raw_load_logs[:preview]:
            logger.info('  loader: %s', msg)
        if len(raw_load_logs) > preview:
            logger.info('  ... (%d more loader messages)', len(raw_load_logs) - preview)

    logger.info('==> Done pretrained load (loaded %d/%d model tensors)',
                len(update_model_state), len(state_dict))


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='number of training epochs')
    parser.add_argument('--local_rank', type=int, default=0, help='local rank for distributed training')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='max number of saved checkpoint')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='max waiting minutes')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='number of checkpoints to be evaluated')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')
    
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False, help='if True, the intermediate losses will not be logged to file, only tqdm will be used')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='in terms of seconds')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='')
    parser.add_argument('--use_amp', action='store_true', help='use mix precision training')
    parser.add_argument('--eval_map', action='store_true', default=False, help='evaluate bev map segmentation')
    parser.add_argument('--skip_eval', action='store_true', default=False, help='skip evaluation after training')
    parser.add_argument('--pretrained_ignore_prefixes', type=str, default=None, nargs='*',
                        help='prefixes of pretrained keys to ignore during load')
    parser.add_argument('--pretrained_ignore_regex', type=str, default=None, nargs='*',
                        help='regex patterns of pretrained keys to ignore during load')
    parser.add_argument('--disable_loss_plot', action='store_true', default=False, help='disable generation of loss plot png')
    parser.add_argument('--loss_plot_keys', type=str, default=None, nargs='+',
                        help='keys from loss_history.csv to plot, e.g. loss loss_heatmap loss_bbox')

    

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    # Monta o grupo do experimento removendo o primeiro segmento ("tools"),
    # o último (.yaml) e qualquer segmento "cfgs" — assim o output fica em
    # output/<grupo>/<modelo>/<tag>/ em vez de output/cfgs/<grupo>/<modelo>/<tag>/
    _path_parts = args.cfg_file.split('/')
    cfg.EXP_GROUP_PATH = '/'.join(p for p in _path_parts[1:-1] if p != 'cfgs')
    
    args.use_amp = args.use_amp or cfg.OPTIMIZATION.get('USE_AMP', False)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    is_map_model = (
        cfg.MODEL.get('NAME', '') == 'UniTRMAP'
        or cfg.MODEL.get('DENSE_HEAD', {}).get('NAME', '') == 'BEVSegmentationHead'
    )
    if is_map_model and not args.eval_map:
        args.eval_map = True

    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')
    if cfg.LOCAL_RANK == 0:
        meta_path = write_experiment_meta(output_dir, args, cfg)
        logger.info(f'Experiment metadata saved to: {meta_path}')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('Training in distributed mode : total_batch_size: %d' % (total_gpus * args.batch_size))
    else:
        logger.info('Training with a single process')
        
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    logger.info("----------- Create dataloader & network & optimizer -----------")
    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # load checkpoint if it is possible
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        ignore_patterns = []
        if args.pretrained_ignore_prefixes is not None:
            ignore_patterns.extend([f'^{re.escape(prefix)}' for prefix in args.pretrained_ignore_prefixes])
        if args.pretrained_ignore_regex is not None:
            ignore_patterns.extend(args.pretrained_ignore_regex)

        if len(ignore_patterns) > 0:
            logger.info('Using pretrained ignore filters: %s', ignore_patterns)
            load_pretrained_with_filters(
                model=model,
                filename=args.pretrained_model,
                logger=logger,
                to_cpu=dist_train,
                ignore_regex_list=ignore_patterns
            )
        else:
            model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))
              
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    model.train()  # before wrap to DistributedDataParallel to support fixed some parameters
    if dist_train:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
    logger.info(f'----------- Model {cfg.MODEL.NAME} created, param count: {sum([m.numel() for m in model.parameters()])} -----------')
    logger.info(model)

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # -----------------------start training---------------------------
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    epoch_history = train_model(
        model,
        optimizer,
        train_loader,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch, 
        logger=logger, 
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record, 
        show_gpu_stat=not args.wo_gpu_stat,
        use_amp=args.use_amp,
        cfg=cfg
    )
    if cfg.LOCAL_RANK == 0:
        loss_csv_path = output_dir / 'loss_history.csv'
        saved_csv = save_epoch_history_csv(epoch_history, loss_csv_path)
        if saved_csv is not None:
            logger.info(f'Saved epoch loss history to: {saved_csv}')

            if not args.disable_loss_plot:
                loss_png_path = output_dir / 'loss_curves.png'
                plotted_path, plot_err = plot_epoch_losses(
                    csv_path=saved_csv,
                    output_png_path=loss_png_path,
                    keys=args.loss_plot_keys
                )
                if plotted_path is not None:
                    logger.info(f'Saved loss curves to: {plotted_path}')
                else:
                    logger.warning(f'Could not generate loss plot: {plot_err}')

    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    if args.skip_eval:
        logger.info('**********************Skip evaluation by --skip_eval**********************')
        return

    logger.info('**********************Start evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    if args.eval_map:
        logger.info('Using map segmentation evaluation for this run.')
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False
    )
    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)  # Only evaluate the last args.num_epochs_to_eval epochs

    repeat_eval_ckpt(
        model.module if dist_train else model,
        test_loader, args, eval_output_dir, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('**********************End evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
