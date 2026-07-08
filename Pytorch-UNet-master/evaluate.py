import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.dice_score import multiclass_dice_coeff, dice_coeff


def iou_score(pred, target, num_classes, ignore_background=True):
    ious = []
    start_idx = 1 if ignore_background else 0
    
    for cls in range(start_idx, num_classes):
        if pred.dim() == 4:  # one-hot 格式
            pred_cls = pred[:, cls] if pred.shape[1] > 1 else pred.squeeze(1)
            target_cls = target[:, cls] if target.shape[1] > 1 else target.squeeze(1)
        else:  # 索引格式
            pred_cls = (pred == cls)
            target_cls = (target == cls)
        
        intersection = (pred_cls.bool() & target_cls.bool()).float().sum()
        union = (pred_cls.bool() | target_cls.bool()).float().sum()
        
        if union == 0:
            ious.append(torch.tensor(float('nan'), device=pred.device))
        else:
            ious.append((intersection / union))
    
    return torch.stack(ious).mean() if ious else torch.tensor(0.0)


@torch.inference_mode()
def evaluate(net, dataloader, device, amp):
    net.eval()
    num_val_batches = len(dataloader)
    dice_score = 0
    # per-class dice accumulators for classes 1..n_classes-1 (skip background)
    per_class_dice_scores = [0] * (net.n_classes - 1)

    # iterate over the validation set
    with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
        for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
            image, mask_true = batch['image'], batch['mask']

            # move images and labels to correct device and type
            image = image.to(device=device, dtype=torch.float32)
            mask_true = mask_true.to(device=device, dtype=torch.long)

            # predict the mask
            mask_pred = net(image)

            if net.n_classes == 1:
                assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
                mask_pred_binary = (F.sigmoid(mask_pred) > 0.5).float()
                # compute the Dice score
                dice_score += dice_coeff(mask_pred_binary, mask_true, reduce_batch_first=False)
            else:
                assert mask_true.min() >= 0 and mask_true.max() < net.n_classes, 'True mask indices should be in [0, n_classes['
                # convert to one-hot format
                mask_true_onehot = F.one_hot(mask_true, net.n_classes).permute(0, 3, 1, 2).float()
                mask_pred_onehot = F.one_hot(mask_pred.argmax(dim=1), net.n_classes).permute(0, 3, 1, 2).float()
                # compute the aggregated Dice score (all non-background classes), ignoring background
                dice_score += multiclass_dice_coeff(mask_pred_onehot[:, 1:], mask_true_onehot[:, 1:], reduce_batch_first=False)
                # compute per-class Dice for each non-background class
                for c in range(1, net.n_classes):
                    per_class_dice_scores[c - 1] += dice_coeff(
                        mask_pred_onehot[:, c], mask_true_onehot[:, c], reduce_batch_first=False
                    )

    net.train()
    avg_dice = (dice_score / max(num_val_batches, 1)).item()
    avg_per_class_dice = [(s / max(num_val_batches, 1)).item() for s in per_class_dice_scores]
    # IoU can be derived from Dice: IoU = Dice / (2 - Dice)
    avg_per_class_iou = [d / (2 - d) if d > 0 else 0.0 for d in avg_per_class_dice]
    return float(avg_dice), [float(x) for x in avg_per_class_dice], [float(x) for x in avg_per_class_iou]
