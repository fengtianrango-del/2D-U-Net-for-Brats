"""
预处理脚本：对 BraTS 2D 切片数据做以下处理
  1. 中心裁切 128×128（仿论文裁边）
  2. Z-score 归一化（每患者每模态计算全局均值和标准差）
  3. CLAHE 对比度增强（每切片每模态独立处理）

输出目录结构：
  Task01_BrainTumour/
    imagesTr_zscore_clahe/slices/BRATS_XXX/slice_NNN.npy
    labelsTr_zscore_clahe/slices/BRATS_XXX/slice_NNN.npy
标签文件仅做中心裁切（最近邻插值），不做归一化和 CLAHE。
"""

import os
import sys
import numpy as np
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm

try:
    from skimage import exposure
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# ====== 配置 ======
SRC_IMG_DIR  = Path(r'd:\project\Task01_BrainTumour\imagesTr_processed\slices')
SRC_MASK_DIR = Path(r'd:\project\Task01_BrainTumour\labelsTr_processed\slices')
DST_IMG_DIR  = Path(r'd:\project\Task01_BrainTumour\imagesTr_zscore_clahe\slices')
DST_MASK_DIR = Path(r'd:\project\Task01_BrainTumour\labelsTr_zscore_clahe\slices')

CROP_SIZE = 128          # 裁切后尺寸
SKIP_PURE_BG = True      # 跳过纯背景切片（标签全 0），但保存为 all-black 以便索引一致
SAVE_BG_AS_ZERO = True   # 纯背景切片保存为全零

# CLAHE 参数
CLAHE_CLIP_LIMIT = 0.02  # 对比度限制阈值
CLAHE_NBINS = 256


def process_one_patient(patient_name: str):
    """处理单个患者的所有切片"""
    src_img_dir = SRC_IMG_DIR / patient_name
    src_mask_dir = SRC_MASK_DIR / patient_name
    dst_img_dir = DST_IMG_DIR / patient_name
    dst_mask_dir = DST_MASK_DIR / patient_name

    if not src_img_dir.is_dir() or not src_mask_dir.is_dir():
        return patient_name, 0, "skip"

    img_files = sorted(src_img_dir.glob('*.npy'))

    # ---- 第 1 步: 收集所有切片，计算每患者每模态的全局均值和标准差 ----
    all_images = []  # list of (C, H, W) arrays
    for f in img_files:
        arr = np.load(f).astype(np.float32)  # (C, 256, 256)
        all_images.append(arr)

    # 计算全局 Z-score 参数 (C,)
    # 将所有切片展平后拼接: list[(C,H,W)] → (C, total_pixels)
    all_pixels = np.concatenate([img.reshape(img.shape[0], -1) for img in all_images], axis=1)
    means = all_pixels.mean(axis=1)      # (C,)
    stds  = all_pixels.std(axis=1)       # (C,)
    stds = np.where(stds == 0, 1.0, stds)  # 防止除零

    # ---- 逐切片处理 ----
    count = 0
    for f in img_files:
        image = np.load(f).astype(np.float32)       # (C, 256, 256)
        mask = np.load(src_mask_dir / f.name)        # (H, W)

        H, W = image.shape[1], image.shape[2]

        # ---- 1. 中心裁切到 CROP_SIZE ----
        r_start = (H - CROP_SIZE) // 2
        c_start = (W - CROP_SIZE) // 2
        image = image[:, r_start:r_start+CROP_SIZE, c_start:c_start+CROP_SIZE]
        mask  = mask[r_start:r_start+CROP_SIZE, c_start:c_start+CROP_SIZE]

        # ---- 2. Z-score 归一化（使用患者全局统计量） ----
        for c in range(image.shape[0]):
            image[c] = (image[c] - means[c]) / stds[c]

        # ---- 3. CLAHE ----
        if HAS_SKIMAGE:
            for c in range(image.shape[0]):
                ch = image[c]
                # CLAHE 需要值在 [0, 1] 范围
                cmin, cmax = ch.min(), ch.max()
                if cmax > cmin:
                    ch_norm = (ch - cmin) / (cmax - cmin)
                else:
                    ch_norm = ch
                ch_eq = exposure.equalize_adapthist(
                    ch_norm, clip_limit=CLAHE_CLIP_LIMIT, nbins=CLAHE_NBINS
                )
                # 还原范围（不还原到原值域，保持增强后的归一化结果）
                image[c] = ch_eq

        # 保存
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_mask_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(dst_img_dir / f.name), image.astype(np.float32))
        np.save(str(dst_mask_dir / f.name), mask.astype(np.uint8))
        count += 1

    return patient_name, count, "ok"


def main():
    # 收集患者目录
    patient_dirs = sorted([d.name for d in SRC_IMG_DIR.iterdir() if d.is_dir()])
    print(f"找到 {len(patient_dirs)} 个患者目录")
    print(f"输出目录: {DST_IMG_DIR}")
    print(f"  裁切尺寸: {CROP_SIZE}×{CROP_SIZE}")
    print(f"  Z-score: 每患者每模态全局 μ/σ")
    print(f"  CLAHE: {'skimage.equalize_adapthist' if HAS_SKIMAGE else 'SKIPPED (未安装 skimage)'}")
    print(f"  clip_limit={CLAHE_CLIP_LIMIT}, nbins={CLAHE_NBINS}")
    print()

    total_slices = 0
    with Pool() as pool:
        results = list(tqdm(
            pool.imap_unordered(process_one_patient, patient_dirs),
            total=len(patient_dirs),
            desc="Processing patients"
        ))

    for name, count, status in results:
        if status == "skip":
            print(f"  [SKIP] {name}")
        else:
            total_slices += count

    print(f"\n完成! 共处理 {len(patient_dirs)} 个患者, {total_slices} 个切片")
    print(f"图像输出: {DST_IMG_DIR}")
    print(f"标签输出: {DST_MASK_DIR}")


if __name__ == '__main__':
    main()
