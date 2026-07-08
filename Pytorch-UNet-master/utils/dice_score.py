import torch
import torch.nn.functional as F
from torch import Tensor


def dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()
    assert input.dim() == 3 or not reduce_batch_first

    sum_dim = (-1, -2) if input.dim() == 2 or not reduce_batch_first else (-1, -2, -3)

    inter = 2 * (input * target).sum(dim=sum_dim)
    sets_sum = input.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)

    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()


def multiclass_dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False,
                          epsilon: float = 1e-6, class_weights: Tensor = None):
    # Weighted average of Dice coefficient across all classes
    # input: (B, C, H, W) softmax, target: (B, C, H, W) one-hot
    assert input.size() == target.size()

    n_classes = input.shape[1]
    per_class_dice = []
    for c in range(n_classes):
        d = dice_coeff(input[:, c], target[:, c], reduce_batch_first, epsilon)
        per_class_dice.append(d)
    per_class_dice = torch.stack(per_class_dice)  # (C,)

    if class_weights is not None:
        return (per_class_dice * class_weights).sum() / class_weights.sum()
    return per_class_dice.mean()


def dice_loss(input: Tensor, target: Tensor, multiclass: bool = False, class_weights: Tensor = None):
    # Dice loss (objective to minimize) between 0 and 1
    if multiclass:
        return 1 - multiclass_dice_coeff(input, target, reduce_batch_first=True, class_weights=class_weights)
    else:
        return 1 - dice_coeff(input, target, reduce_batch_first=True)


def weighted_dice_loss(pred: Tensor, target: Tensor, class_weights: Tensor, epsilon: float = 1e-6):
    """论文 Eq.(2): 逐类加权 Dice Loss（排除背景）
    pred:   (B, C, H, W) softmax 概率（不含背景，C = n_classes - 1）
    target: (B, C, H, W) one-hot 标签（不含背景）
    class_weights: (C,) 各类权重
    """
    C = pred.shape[1]
    numerator = 0.0
    denominator = 0.0
    for c in range(C):
        w = class_weights[c]
        p_sum = pred[:, c].sum()
        g_sum = target[:, c].sum()
        numerator += w * 2 * (pred[:, c] * target[:, c]).sum()
        denominator += w * (p_sum + g_sum)

    dice = (numerator + epsilon) / (denominator + epsilon)
    return 1 - dice


def categorical_focal_loss(pred: Tensor, target_idx: Tensor, class_weights: Tensor,
                           gamma: float = 2.0, epsilon: float = 1e-7):
    """论文 Eq.(3): Categorical Focal Loss（含背景，用类权重和难度加权）
    pred:       (B, n_classes, H, W) raw logits
    target_idx: (B, H, W) 类别索引
    class_weights: (n_classes,) 各类权重 α_c
    gamma: 聚焦参数，默认 2.0
    """
    # log_softmax → CE per-pixel
    logp = F.log_softmax(pred, dim=1)                     # (B, n_classes, H, W)
    logp = logp.transpose(1, -1)                           # (B, H, W, n_classes)
    nll = -logp.gather(-1, target_idx.unsqueeze(-1)).squeeze(-1)  # (B, H, W)

    # focal weight: (1 - p_t)^γ
    p_t = torch.exp(-nll)                                  # (B, H, W)
    focal_weight = (1 - p_t).pow(gamma)

    # class weight α_c
    alpha = class_weights.to(pred.device)[target_idx]      # (B, H, W)

    loss = alpha * focal_weight * nll
    # 论文乘了 1/2
    return 0.5 * loss.mean()
