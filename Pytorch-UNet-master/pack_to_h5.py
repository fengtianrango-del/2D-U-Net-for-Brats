"""
将所有 .npy 切片打包成单个 HDF5 文件，消除 14 万个小文件带来的随机读瓶颈。

用法:
    python pack_to_h5.py

输出:
    braTS_all.h5 (与 Task01_BrainTumour 同级)

HDF5 内部结构:
    /images/<patient>/<slice_name>   float32 (C, H, W)
    /labels/<patient>/<slice_name>   uint8   (H, W)
"""

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def pack():
    base = Path(__file__).resolve().parent.parent
    img_slices_dir = base / 'Task01_BrainTumour' / 'imagesTr_zscore_clahe' / 'slices'
    mask_slices_dir = base / 'Task01_BrainTumour' / 'labelsTr_zscore_clahe' / 'slices'
    output_path = base / 'Task01_BrainTumour' / 'braTS_all.h5'

    if not img_slices_dir.exists():
        logging.error(f'图像切片目录不存在: {img_slices_dir}')
        return
    if not mask_slices_dir.exists():
        logging.error(f'标签切片目录不存在: {mask_slices_dir}')
        return

    # 收集所有需要打包的文件
    entries = []  # [(patient, slice_name, img_path, mask_path)]
    for patient_dir in sorted(img_slices_dir.iterdir()):
        if not patient_dir.is_dir():
            continue
        patient = patient_dir.name
        for img_file in sorted(patient_dir.glob('*.npy')):
            slice_name = img_file.name
            mask_file = mask_slices_dir / patient / slice_name
            if not mask_file.exists():
                continue
            # 跳过纯背景 mask
            mask = np.load(mask_file)
            if mask.max() == 0:
                continue
            entries.append((patient, slice_name, str(img_file), str(mask_file)))

    logging.info(f'共 {len(entries)} 个有效切片, 开始写入 {output_path}')

    with h5py.File(output_path, 'w') as h5:
        img_grp = h5.create_group('images')
        mask_grp = h5.create_group('labels')

        for patient, slice_name, img_path, mask_path in tqdm(entries, desc='Packing slices'):
            patient_img_grp = img_grp.require_group(patient)
            patient_mask_grp = mask_grp.require_group(patient)

            img = np.load(img_path).astype(np.float32)
            mask = np.load(mask_path)

            patient_img_grp.create_dataset(slice_name, data=img, compression='gzip', compression_opts=1)
            patient_mask_grp.create_dataset(slice_name, data=mask, compression='gzip', compression_opts=1)

    # 打印统计
    output_size_gb = output_path.stat().st_size / (1024 ** 3)
    logging.info(f'打包完成: {output_path}')
    logging.info(f'文件大小: {output_size_gb:.2f} GB')
    logging.info(f'总切片数: {len(entries)}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    pack()
