"""离线评估脚本：加载模型 → 对数据集推理 → 可选 CC 后处理 → 输出 Dice/IoU

用法:
    # 评估（无后处理）
    python eval_with_cc.py --model checkpoints/checkpoint_epoch40.pth --bilinear

    # 评估 + CC 后处理（默认阈值）
    python eval_with_cc.py --model checkpoints/checkpoint_epoch40.pth --bilinear --cc

    # 评估 + 自定义 CC 阈值
    python eval_with_cc.py --model checkpoints/checkpoint_epoch40.pth --bilinear --cc --cc-min-areas 0 100 80 50

    # 只用前 N 个患者
    python eval_with_cc.py --model checkpoints/checkpoint_epoch40.pth --bilinear --cc --max-patients 50
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from unet import UNet
from utils.data_loading import BraTSDataset
from utils.dice_score import multiclass_dice_coeff, dice_coeff
from utils.utils import connected_component_cleanup

dir_img = BASE.parent / 'Task01_BrainTumour' / 'imagesTr_zscore_clahe' / 'slices'
dir_mask = BASE.parent / 'Task01_BrainTumour' / 'labelsTr_zscore_clahe' / 'slices'
dir_h5 = BASE.parent / 'Task01_BrainTumour' / 'braTS_all.h5'


def get_args():
    parser = argparse.ArgumentParser(description='Offline evaluation with optional CC post-processing')
    parser.add_argument('--model', '-m', required=True, help='Model checkpoint .pth file')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--attention', action='store_true', default=False, help='Attention gates')
    parser.add_argument('--se', action='store_true', default=False, help='SE channel attention')
    parser.add_argument('--gabor', action='store_true', default=False, help='Gabor dual-fusion input layer')
    parser.add_argument('--classes', '-c', type=int, default=4, help='Number of classes')
    parser.add_argument('--batch-size', '-b', type=int, default=1, help='Batch size for inference')
    parser.add_argument('--max-patients', type=int, default=None, help='Max patients to evaluate')
    parser.add_argument('--h5', type=str, default=None,
                        help='Path to HDF5 file (auto-detect if exists)')
    parser.add_argument('--cc', action='store_true', default=False,
                        help='Apply connected component post-processing')
    parser.add_argument('--cc-min-areas', type=int, nargs='+', default=[0, 50, 50, 30],
                        help='Min CC area per class (classes 0..3, default: 0 50 50 30)')
    parser.add_argument('--num-workers', '-w', type=int, default=0,
                        help='DataLoader workers')
    return parser.parse_args()


@torch.inference_mode()
def evaluate_with_cc(model, dataloader, device, n_classes, cc_min_areas=None):
    """跑一轮完整评估，可选 CC 后处理，返回 per-batch 累积结果。"""
    model.eval()
    num_batches = len(dataloader)
    dice_sum = 0.0
    per_class_dice_sum = [0.0] * (n_classes - 1)

    # 总体混淆矩阵的累加量（用于算 micro Dice）
    micro_intersect = [0.0] * n_classes
    micro_union = [0.0] * n_classes

    for batch in tqdm(dataloader, total=num_batches, desc='Evaluating', unit='batch'):
        image = batch['image'].to(device=device, dtype=torch.float32)
        mask_true = batch['mask'].to(device=device, dtype=torch.long)

        mask_pred = model(image)                              # (B, n_classes, H, W)
        mask_pred_idx = mask_pred.argmax(dim=1)               # (B, H, W)

        if cc_min_areas is not None:
            # 逐样本 CC 后处理
            arr = mask_pred_idx.cpu().numpy()
            cleaned = []
            for i in range(arr.shape[0]):
                cleaned.append(connected_component_cleanup(
                    arr[i], min_areas=cc_min_areas, n_classes=n_classes
                ))
            mask_pred_idx = torch.from_numpy(np.stack(cleaned)).to(device=device, dtype=torch.long)

        # one-hot
        mask_true_oh = torch.nn.functional.one_hot(mask_true, n_classes).permute(0, 3, 1, 2).float()
        mask_pred_oh = torch.nn.functional.one_hot(mask_pred_idx, n_classes).permute(0, 3, 1, 2).float()

        # 聚合 Dice（排除背景）
        dice_sum += multiclass_dice_coeff(
            mask_pred_oh[:, 1:], mask_true_oh[:, 1:], reduce_batch_first=False
        ).item()

        for c in range(1, n_classes):
            per_class_dice_sum[c - 1] += dice_coeff(
                mask_pred_oh[:, c], mask_true_oh[:, c], reduce_batch_first=False
            ).item()

        # 累积 micro 统计
        for c in range(n_classes):
            pred_c = mask_pred_oh[:, c]
            true_c = mask_true_oh[:, c]
            micro_intersect[c] += (pred_c.bool() & true_c.bool()).float().sum().item()
            micro_union[c] += (pred_c.bool() | true_c.bool()).float().sum().item()

    model.train()

    avg = dice_sum / num_batches if num_batches else 0.0
    per_class = [s / num_batches if num_batches else 0.0 for s in per_class_dice_sum]

    # micro Dice & IoU
    micro_dice = []
    micro_iou = []
    for c in range(n_classes):
        if micro_union[c] > 0:
            d = 2 * micro_intersect[c] / (micro_intersect[c] + micro_union[c])
        else:
            d = float('nan')
        micro_dice.append(d)
        micro_iou.append(micro_intersect[c] / micro_union[c] if micro_union[c] > 0 else float('nan'))

    # per-class IoU from per-class Dice (macro)
    per_class_iou = [d / (2 - d) if d > 0 else 0.0 for d in per_class]

    return avg, per_class, per_class_iou, micro_dice, micro_iou


def main():
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Device: {device}')

    # ---- 加载数据 ----
    h5_path = args.h5 if args.h5 else str(dir_h5) if dir_h5.exists() else None
    dataset = BraTSDataset(dir_img, dir_mask, max_patients=args.max_patients, h5_path=h5_path)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    logging.info(f'Dataset: {len(dataset)} slices')

    # ---- 加载模型 ----
    model = UNet(n_channels=4, n_classes=args.classes, bilinear=args.bilinear,
                 use_attention=args.attention, use_se=args.se, use_gabor=args.gabor)
    state_dict = torch.load(args.model, map_location=device)
    state_dict.pop('mask_values', None)
    model.load_state_dict(state_dict)
    model.to(device)
    logging.info(f'Model loaded from {args.model}')

    # ---- 评估 ----
    cc = tuple(args.cc_min_areas) if args.cc else None
    dice, per_dice, per_iou, micro_dice, micro_iou = evaluate_with_cc(
        model, loader, device, args.classes, cc_min_areas=cc
    )

    # ---- 输出 ----
    class_names = ['Bg', 'Edema', 'NET', 'ET']
    cc_label = ' (CC)' if cc else ''

    print(f'\n{"="*55}')
    print(f'  Evaluation Results{cc_label}')
    print(f'{"="*55}')
    print(f'  {"Metric":>8}    {"Bg":>8}  {"Edema":>8}  {"NET":>8}    {"ET":>8}    {"Avg*":>8}')
    print(f'  {"-"*55}')

    dice_row = '  {:>8}   '.format('Dice')
    for c in range(4):
        if c == 0:
            dice_row += f'{micro_dice[c]:>8.4f}  ' if not np.isnan(micro_dice[c]) else '      --  '
        else:
            dice_row += f'{per_dice[c-1]:>8.4f}  '
    dice_row += f'{dice:>8.4f}'
    print(dice_row)

    iou_row = '  {:>8}   '.format('IoU')
    for c in range(4):
        if c == 0:
            iou_row += f'{micro_iou[c]:>8.4f}  ' if not np.isnan(micro_iou[c]) else '      --  '
        else:
            iou_row += f'{per_iou[c-1]:>8.4f}  '
    # average IoU over non-bg classes
    avg_iou = sum(per_iou) / len(per_iou) if per_iou else 0.0
    iou_row += f'{avg_iou:>8.4f}'
    print(iou_row)

    print(f'  {"-"*55}')
    print(f'  * Avg: macro-average over Edema/NET/ET (excluding background)')
    print(f'  * Bg metrics use micro (global) calculation from accumulated pixels')
    print(f'{"="*55}\n')


if __name__ == '__main__':
    main()
