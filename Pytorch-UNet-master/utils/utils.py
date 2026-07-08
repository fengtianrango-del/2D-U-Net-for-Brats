import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


def connected_component_cleanup(mask, min_areas=(0, 50, 50, 30), n_classes=4):
    """连通分量分析后处理：删除每个类别中过小的孤立碎片。

    对每个非背景类别，提取所有连通区域，仅保留大于 min_areas 的组件。
    特别适合消除 ET（增强肿瘤）预测中的零星噪声碎片。

    Args:
        mask: (H, W) 整数类别索引预测，范围 [0, n_classes-1]
        min_areas: 每类最小连通面积（像素数），索引对应类别 0..n_classes-1
                   背景（索引0）通常设为 0 表示不过滤
        n_classes: 类别总数

    Returns:
        cleaned_mask: (H, W) 清理后的预测
    """
    cleaned = mask.copy()
    for cls in range(1, n_classes):
        min_area = min_areas[cls] if cls < len(min_areas) else 50
        if min_area <= 0:
            continue
        cls_mask = (mask == cls)
        if cls_mask.sum() == 0:
            continue
        # 连通分量标记
        labeled, num_features = ndimage.label(cls_mask)
        for label_id in range(1, num_features + 1):
            component = (labeled == label_id)
            if component.sum() < min_area:
                cleaned[component] = 0  # 将小碎片重置为背景
    return cleaned


def plot_img_and_mask(img, mask):
    classes = mask.max() + 1
    fig, ax = plt.subplots(1, classes + 1, figsize=(12, 4))
    # img 是 (C, H, W) numpy，取第一个模态显示 (FLAIR)
    ax[0].set_title('Image (FLAIR)')
    ax[0].imshow(img[0] if img.ndim == 3 else img, cmap='gray')
    for i in range(classes):
        ax[i + 1].set_title(f'Class {i}')
        ax[i + 1].imshow(mask == i, cmap='gray')
    for a in ax:
        a.axis('off')
    plt.tight_layout()
    plt.show()
