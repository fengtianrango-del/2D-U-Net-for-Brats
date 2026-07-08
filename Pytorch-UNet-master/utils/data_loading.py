import logging
import numpy as np
import torch
from PIL import Image
from functools import lru_cache
from functools import partial
from itertools import repeat
from multiprocessing import Pool
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset
from tqdm import tqdm


def load_image(filename):
    ext = splitext(filename)[1]
    if ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def unique_mask_values(idx, mask_dir, mask_suffix):
    mask_file = list(mask_dir.glob(idx + mask_suffix + '.*'))[0]
    mask = np.asarray(load_image(mask_file))
    if mask.ndim == 2:
        return np.unique(mask)
    elif mask.ndim == 3:
        mask = mask.reshape(-1, mask.shape[-1])
        return np.unique(mask, axis=0)
    else:
        raise ValueError(f'Loaded masks should have 2 or 3 dimensions, found {mask.ndim}')


class BasicDataset(Dataset):
    def __init__(self, images_dir: str, mask_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        self.ids = [splitext(file)[0] for file in listdir(images_dir) if isfile(join(images_dir, file)) and not file.startswith('.')]
        if not self.ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.ids)} examples')
        logging.info('Scanning mask files to determine unique values')
        with Pool() as p:
            unique = list(tqdm(
                p.imap(partial(unique_mask_values, mask_dir=self.mask_dir, mask_suffix=self.mask_suffix), self.ids),
                total=len(self.ids)
            ))

        self.mask_values = list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))
        logging.info(f'Unique mask values: {self.mask_values}')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img = np.asarray(pil_img)

        if is_mask:
            mask = np.zeros((newH, newW), dtype=np.int64)
            for i, v in enumerate(mask_values):
                if img.ndim == 2:
                    mask[img == v] = i
                else:
                    mask[(img == v).all(-1)] = i

            return mask

        else:
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            else:
                img = img.transpose((2, 0, 1))

            if (img > 1).any():
                img = img / 255.0

            return img

    def __getitem__(self, idx):
        name = self.ids[idx]
        mask_file = list(self.mask_dir.glob(name + self.mask_suffix + '.*'))
        img_file = list(self.images_dir.glob(name + '.*'))

        assert len(img_file) == 1, f'Either no image or multiple images found for the ID {name}: {img_file}'
        assert len(mask_file) == 1, f'Either no mask or multiple masks found for the ID {name}: {mask_file}'
        mask = load_image(mask_file[0])
        img = load_image(img_file[0])

        assert img.size == mask.size, \
            f'Image and mask {name} should be the same size, but are {img.size} and {mask.size}'

        img = self.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }


class CarvanaDataset(BasicDataset):
    def __init__(self, images_dir, mask_dir, scale=1):
        super().__init__(images_dir, mask_dir, scale, mask_suffix='_mask')


class BraTSDataset(Dataset):
    """BraTS 脑肿瘤数据集加载器，适配子目录 + .npy 切片格式

    也支持从打包后的 HDF5 文件读取，消除大量小文件随机读瓶颈。
    """

    def __init__(self, images_dir: str = None, mask_dir: str = None,
                 max_patients: int = None,
                 h5_path: str = None):
        """
        Args:
            images_dir: 图像切片目录，子目录为患者，内含 .npy 文件
            mask_dir: 标签切片目录，子目录为患者，内含 .npy 文件
            max_patients: 最多使用的患者数
            h5_path: 打包后的 HDF5 文件路径 (如果提供则优先使用，忽略 images_dir/mask_dir)
        """
        self.h5_path = h5_path
        self._h5 = None  # 每个 DataLoader worker 独立延迟打开

        if h5_path is not None:
            self._init_from_h5(h5_path, max_patients)
        else:
            self._init_from_dirs(images_dir, mask_dir, max_patients)

        if not self.samples:
            raise RuntimeError(f'No valid samples found')

    def _init_from_h5(self, h5_path: str, max_patients: int):
        """从 HDF5 文件构建样本索引"""
        import h5py
        self.h5_path = h5_path

        with h5py.File(h5_path, 'r') as h5:
            patient_names = sorted(h5['images'].keys())
            if max_patients is not None:
                patient_names = patient_names[:max_patients]

            total_count = 0
            skipped_count = 0
            class_pixel_counts = np.zeros(4, dtype=np.int64)
            self.patient_samples = {}

            for patient in patient_names:
                img_keys = sorted(h5['images'][patient].keys())
                files = []
                for key in img_keys:
                    total_count += 1
                    mask_val = h5['labels'][patient][key][()]
                    if mask_val.max() == 0:
                        skipped_count += 1
                        continue
                    for c in range(4):
                        class_pixel_counts[c] += (mask_val == c).sum()
                    files.append(key)  # 只存 slice_name，后续动态读取
                if files:
                    self.patient_samples[patient] = files

        self.samples = []
        for patient_name, files in self.patient_samples.items():
            n = len(files)
            for i in range(n):
                self.samples.append((patient_name, i))

        # 计算类权重：反比频率，背景权重压到 1/100
        total_pixels = class_pixel_counts.sum()
        raw_weights = total_pixels / (class_pixel_counts + 1)
        raw_weights[0] = raw_weights[0] * 0.01
        raw_weights = raw_weights / raw_weights.sum() * 4
        self._class_weights = torch.from_numpy(raw_weights.copy()).float()

        logging.info(f'BraTSDataset (HDF5): {len(self.samples)} slices from '
                     f'{len(self.patient_samples)} patients'
                     f' (filtered {skipped_count}/{total_count} pure background slices)'
                     f'  [source: {h5_path}]')
        logging.info(f'Class pixels: Bg={class_pixel_counts[0]}, Edema={class_pixel_counts[1]}, '
                     f'NET={class_pixel_counts[2]}, ET={class_pixel_counts[3]}')
        logging.info(f'Class weights: {[f"{w:.5f}" for w in raw_weights]}')

    def _init_from_dirs(self, images_dir: str, mask_dir: str, max_patients: int):
        """从切片目录构建样本索引"""
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)

        self.patient_samples = {}  # {patient_name: [(img_path, mask_path), ...]}
        total_count = 0
        skipped_count = 0
        class_pixel_counts = np.zeros(4, dtype=np.int64)
        patient_count = 0
        for patient_dir in sorted(self.images_dir.iterdir()):
            if not patient_dir.is_dir():
                continue
            if max_patients is not None and patient_count >= max_patients:
                break
            patient_count += 1
            files = []
            img_files = sorted(patient_dir.glob('*.npy'))
            for img_path in img_files:
                mask_path = self.mask_dir / patient_dir.name / img_path.name
                if mask_path.exists():
                    total_count += 1
                    mask = np.load(mask_path)
                    if mask.max() == 0:
                        skipped_count += 1
                        continue
                    for c in range(4):
                        class_pixel_counts[c] += (mask == c).sum()
                    files.append((str(img_path), str(mask_path)))
            if files:
                self.patient_samples[patient_dir.name] = files

        self.samples = []
        for patient_name, files in self.patient_samples.items():
            n = len(files)
            for i in range(n):
                self.samples.append((patient_name, i))

        # 计算类权重：反比频率，背景权重压到 1/100
        total_pixels = class_pixel_counts.sum()
        raw_weights = total_pixels / (class_pixel_counts + 1)
        raw_weights[0] = raw_weights[0] * 0.01
        raw_weights = raw_weights / raw_weights.sum() * 4
        self._class_weights = torch.from_numpy(raw_weights.copy()).float()

        logging.info(f'BraTSDataset: {len(self.samples)} slices from '
                     f'{len(self.patient_samples)} patients'
                     f' (filtered {skipped_count}/{total_count} pure background slices)')
        logging.info(f'Class pixels: Bg={class_pixel_counts[0]}, Edema={class_pixel_counts[1]}, '
                     f'NET={class_pixel_counts[2]}, ET={class_pixel_counts[3]}')
        logging.info(f'Class weights: {[f"{w:.5f}" for w in raw_weights]}')

    @property
    def h5(self):
        """每个 DataLoader worker 独立打开的 HDF5 句柄"""
        if self._h5 is None and self.h5_path is not None:
            import h5py
            self._h5 = h5py.File(self.h5_path, 'r')
        return self._h5

    @property
    def class_weights(self):
        return self._class_weights

    def _load_slice(self, img_path):
        """从 .npy 文件加载单张切片（数据已做 Z-score+CLAHE 预处理，无需再做归一化）"""
        return np.load(img_path).astype(np.float32)

    def _load_slice_h5(self, patient, slice_name):
        """从 HDF5 加载单张切片（数据已做 Z-score+CLAHE 预处理，无需再做归一化）"""
        return self.h5['images'][patient][slice_name][()].astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        patient_name, slice_idx = self.samples[idx]
        files = self.patient_samples[patient_name]

        if self.h5_path is not None:
            # HDF5 模式
            slice_name = files[slice_idx]
            image = self._load_slice_h5(patient_name, slice_name)
            mask = self.h5['labels'][patient_name][files[slice_idx]][()]
        else:
            # 目录模式
            img_path, mask_path = files[slice_idx]
            image = self._load_slice(img_path)
            mask = np.load(mask_path)

        return {
            'image': torch.from_numpy(image.copy()).float().contiguous(),
            'mask': torch.from_numpy(mask.copy()).long().contiguous()
        }
