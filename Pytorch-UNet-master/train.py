import argparse
import logging
import os
import sys
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from evaluate import evaluate
from unet import UNet
from utils.data_loading import BasicDataset, CarvanaDataset, BraTSDataset
from utils.dice_score import weighted_dice_loss, categorical_focal_loss

BASE = Path(__file__).resolve().parent
dir_img = BASE.parent / 'Task01_BrainTumour' / 'imagesTr_zscore_clahe' / 'slices'
dir_mask = BASE.parent / 'Task01_BrainTumour' / 'labelsTr_zscore_clahe' / 'slices'
dir_h5 = BASE.parent / 'Task01_BrainTumour' / 'braTS_all.h5'
dir_checkpoint = BASE / 'checkpoints'


def _worker_init_fn(worker_id):
    """每个 DataLoader worker 初始化：限制 OpenBLAS/MKL 线程防止内存爆炸"""
    import os
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'


def train_model(
        model,
        device,
        epochs: int = 5,
        batch_size: int = 1,
        learning_rate: float = 5e-4,
        val_percent: float = 0.1,
        save_checkpoint: bool = True,
        img_scale: float = 0.5,
        amp: bool = False,
        weight_decay: float = 1e-8,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
        max_patients: int = None,
        num_workers: int = 0,
        h5_path: str = None,
        val_freq: int = 5,
):
    # 1. Create dataset
    dataset = BraTSDataset(dir_img, dir_mask, max_patients=max_patients,
                           h5_path=h5_path)

    # 2. Split into train / validation partitions
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(0))

    # 2.5 从整个数据集统计类别像素频率，计算类权重（背景权重压到 1/100）
    class_weights = dataset.class_weights
    tumor_weights = class_weights[1:] / class_weights[1:].sum() * 3  # 归一化使均值≈1

    # 3. Create data loaders
    # Windows: persistent_workers avoids re-spawning every epoch
    # _worker_init_fn limits OpenBLAS threads per worker to prevent memory explosion
    persistent = num_workers > 0

    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                       persistent_workers=persistent,
                       worker_init_fn=_worker_init_fn if persistent else None)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)

    logging.info(f'''Starting training:''')

    # 4. Set up the optimizer, the loss, the learning rate scheduler and the loss scaling for AMP
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)  # goal: maximize Dice score
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    global_step = 0

    # 记录每个 epoch 的平均 loss 和每个 batch 的 loss，用于训练结束后绘制曲线
    train_losses = []
    batch_losses = []
    val_dice_scores = []

    # 5. Begin training
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_val_score = None
        with tqdm(total=n_train, desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch['image'], batch['mask']

                assert images.shape[1] == model.n_channels, \
                    f'Network has been defined with {model.n_channels} input channels, ' \
                    f'but loaded images have {images.shape[1]} channels. Please check that ' \
                    'the images are loaded correctly.'

                images = images.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
                    masks_pred = model(images)
                    # 论文 Eq.(4): L_WD + β * L_CF  (β=0.5)
                    wd_loss = weighted_dice_loss(
                        F.softmax(masks_pred, dim=1).float()[:, 1:],
                        F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float()[:, 1:],
                        tumor_weights.to(device)
                    )
                    cf_loss = categorical_focal_loss(
                        masks_pred, true_masks, class_weights.to(device), gamma=2.0
                    )
                    loss = wd_loss + 0.5 * cf_loss

                optimizer.zero_grad(set_to_none=True)
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                grad_scaler.step(optimizer)
                grad_scaler.update()

                pbar.update(images.shape[0])
                global_step += 1
                epoch_loss += loss.item()
                batch_losses.append(loss.item())
                pbar.set_postfix(**{'loss (batch)': loss.item()})

                # 每 50 个 batch 打印一次详细 loss
                if global_step % 50 == 0:
                    logging.info(f'  Batch {global_step:5d} | loss = {loss.item():.6f}')

                # Evaluation round（val_freq 次/epoch，越大验证越频繁）
                division_step = (n_train // (val_freq * batch_size))
                if division_step > 0:
                    if global_step % division_step == 0:
                        val_score, per_class_dice, per_class_iou = evaluate(model, val_loader, device, amp)
                        scheduler.step(val_score)

                        logging.info('Validation Dice score: {}'.format(val_score))
                        logging.info('Per-class Dice (Edema/NET/ET): {:.4f} / {:.4f} / {:.4f}'.format(*per_class_dice))
                        logging.info('Per-class IoU  (Edema/NET/ET): {:.4f} / {:.4f} / {:.4f}'.format(*per_class_iou))

                        # 记录验证集 Dice（使用本 epoch 的最后一次验证结果）
                        epoch_val_score = val_score

        # 记录本 epoch 的平均 loss
        avg_epoch_loss = epoch_loss / max(n_train, 1)
        train_losses.append(avg_epoch_loss)
        logging.info(f'Epoch {epoch} average loss: {avg_epoch_loss:.6f}')

        # 记录验证集 Dice（如果本 epoch 有执行验证）
        if epoch_val_score is not None:
            val_dice_scores.append(epoch_val_score)
        else:
            # 如果没有验证（数据集太小），用 None 占位
            val_dice_scores.append(None)

        if save_checkpoint:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(dir_checkpoint / 'checkpoint_epoch{}.pth'.format(epoch)))
            logging.info(f'Checkpoint {epoch} saved!')

    # 训练完成后绘制 loss 曲线
    if train_losses:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 左1：每 epoch 平均 loss
        axes[0].plot(range(1, epochs + 1), train_losses, 'b-o', markersize=4)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Avg Loss')
        axes[0].set_title('Training Loss (per Epoch)')
        axes[0].grid(True, alpha=0.3)

        # 左2：每 batch loss（取最后 200 个 batch 以清晰显示）
        if batch_losses:
            plot_batches = batch_losses[-200:]
            axes[1].plot(range(len(plot_batches)), plot_batches, 'c-', linewidth=1, alpha=0.7)
            axes[1].set_xlabel('Batch (last 200)')
            axes[1].set_ylabel('Loss')
            axes[1].set_title('Training Loss (per Batch)')
            axes[1].grid(True, alpha=0.3)

        # 左3：验证 Dice
        valid_val_scores = [(i, score) for i, score in enumerate(val_dice_scores, start=1) if score is not None]
        if valid_val_scores:
            epochs_with_val, scores = zip(*valid_val_scores)
            axes[2].plot(epochs_with_val, scores, 'r-o', markersize=4)
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('Validation Dice')
            axes[2].set_title('Validation Dice Curve')
            axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(dir_checkpoint / 'loss_curve.png'), dpi=150)
        plt.close()
        logging.info(f'Loss curve saved to {dir_checkpoint / "loss_curve.png"}')


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=1, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=5e-4,
                    help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=1.0, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=4, help='Number of classes')
    parser.add_argument('--max-patients', type=int, default=None, help='Max number of patients to use')
    parser.add_argument('--num-workers', '-w', dest='num_workers', type=int, default=0,
                        help='DataLoader workers (0=safe on Windows, set >0 on Linux for speed)')
    parser.add_argument('--h5', type=str, default=None,
                        help='Path to packed HDF5 file (braTS_all.h5), eliminates small-file random read bottleneck')
    parser.add_argument('--attention', action='store_true', default=False,
                        help='Enable attention gates (Attention U-Net)')
    parser.add_argument('--se', action='store_true', default=False,
                        help='Enable Squeeze-and-Excitation channel attention in DoubleConv blocks')
    parser.add_argument('--gabor', action='store_true', default=False,
                        help='Enable Gabor dual-fusion input layer (Gabor + Conv branches, replaces first conv)')
    parser.add_argument('--val-freq', type=int, default=5,
                        help='Validation frequency per epoch (1=once, 2=twice, 5=5 times; less = faster training)')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    n_channels = 4
    model = UNet(n_channels=n_channels, n_classes=args.classes, bilinear=args.bilinear, use_attention=args.attention, use_se=args.se, use_gabor=args.gabor)

    logging.info(f'Network:\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output channels (classes)\n'
                 f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling\n'
                 f'\tAttention gates: {"ON" if model.use_attention else "OFF"} | SE channel attention: {"ON" if model.use_se else "OFF"} | Gabor fusion: {"ON" if model.use_gabor else "OFF"}')

    if args.load:
        state_dict = torch.load(args.load, map_location=device)
        state_dict.pop('mask_values', None)
        model.load_state_dict(state_dict)
        logging.info(f'Model loaded from {args.load}')

    model.to(device=device)
    h5_arg = args.h5 if args.h5 else str(dir_h5) if dir_h5.exists() else None
    try:
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            amp=args.amp,
            max_patients=args.max_patients,
            num_workers=args.num_workers,
            h5_path=h5_arg,
            val_freq=args.val_freq,
        )
    except torch.cuda.OutOfMemoryError:
        logging.error('Detected OutOfMemoryError! '
                      'Enabling checkpointing to reduce memory usage, but this slows down training. '
                      'Consider enabling AMP (--amp) for fast and memory efficient training')
        torch.cuda.empty_cache()
        model.use_checkpointing()
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            amp=args.amp,
            max_patients=args.max_patients,
            num_workers=args.num_workers,
            h5_path=h5_arg,
            val_freq=args.val_freq,
        )
