#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
data_loader.py
Author he.cl
Date 2025-07-11
"""

import os
import glob
import json
import rasterio
import numpy as np
import albumentations as A
from tqdm import tqdm
from torch.utils.data import Dataset
from scipy.ndimage import distance_transform_edt
from PIL import Image
from src.config import save_config
from albumentations.pytorch import ToTensorV2
from src.utils.global_params import config


class MyDataLoader(Dataset):
    def __init__(self, data_dirs: list, num_classes: int, num_bands: int = 3, transform=None):
        self.image_dirs = [os.path.join(data_dir, "images") for data_dir in data_dirs]
        self.mask_dirs = [os.path.join(data_dir, "masks") for data_dir in data_dirs]
        self.num_classes = num_classes
        self.num_bands = num_bands
        self.transform = transform
        all_image_files = []
        for ext in ["*.tif", "*.png", "*.jpg", "*.jpeg", "*.tiff"]:
            for image_dir in self.image_dirs:
                all_image_files.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))
        if not all_image_files:
            print(f"警告: 在目录 '{self.image_dirs}' 中没有找到任何支持格式的图像文件。")
        self.image_files = []
        self.mask_files = []
        if config["loss"]["type"] == "ComboSurface":
            self.dist_files = []

        print("正在校验图像和掩码文件对...")
        for img_path in tqdm(sorted(all_image_files), desc="校验中："):
            found = False
            for i, image_dir in enumerate(self.image_dirs):
                if img_path.startswith(image_dir):
                    relative_path = os.path.relpath(img_path, image_dir)
                    base_mask_path = os.path.join(self.mask_dirs[i], os.path.splitext(relative_path)[0])
                    mask_path = None
                    for ext in [".png", ".tif", ".jpg", ".jpeg", ".tiff"]:
                        candidate = base_mask_path + ext
                        if os.path.exists(candidate):
                            mask_path = candidate
                            break
                    if mask_path:
                        self.image_files.append(img_path)
                        self.mask_files.append(mask_path)
                        found = True
                    break
            if not found:
                print(f"警告：找不到图像 '{img_path}' 对应的掩码，已从数据集中排除。")

        if config["loss"]["type"] == "ComboSurface":
            print("当前损失函数为 'ComboSurface'，正在确认是否存在距离变换图")
            for i, mask_dir in enumerate(self.mask_dirs):
                for mask_file in tqdm(self.mask_files, desc="正在确认是否存在距离变换图"):
                    mask_filename = os.path.splitext(os.path.basename(mask_file))[0]
                    distance_transform_dir = os.path.join(os.path.dirname(mask_dir), 'dist_map')
                    os.makedirs(distance_transform_dir, exist_ok=True)
                    distance_transform_path = os.path.join(distance_transform_dir, f'dist_{mask_filename}.tif')
                    if not os.path.exists(distance_transform_path):
                        def compute_dtm(targets):
                            fg_dist = distance_transform_edt(targets)  # 前景离背景的距离
                            bg_dist = distance_transform_edt(targets.max() - targets)  # 背景离前景的距离
                            dist_map = bg_dist - fg_dist  # 正负符号区分内外

                            dist_map = np.clip(dist_map, -25, 25)
                            dist_map = dist_map/25
                            return dist_map
                        if mask_file.endswith((".tif", ".tiff")):
                            with rasterio.open(mask_file) as src:
                                mask = src.read()

                                distance_map = compute_dtm(mask)
                                profile = src.profile
                                profile.update(dtype=np.float32)
                                with rasterio.open(distance_transform_path, 'w', **profile) as dst:
                                    dst.write(distance_map)
                                self.dist_files.append(distance_transform_path)
                        else:
                            mask = np.array(Image.open(mask_file).convert("L"))
                            distance_map = compute_dtm(mask)
                            np.save(distance_transform_path, distance_map)
                            self.dist_files.append(distance_transform_path)
                    else:
                        self.dist_files.append(distance_transform_path)

        self.indices = np.arange(len(self.image_files))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Use shuffled indices
        shuffled_idx = self.indices[idx]
        img_path = self.image_files[shuffled_idx]
        mask_path = self.mask_files[shuffled_idx]
        if config["loss"]["type"] == "ComboSurface":
            dist_path = self.dist_files[shuffled_idx]
        try:
            with rasterio.open(img_path) as src:
                if src.count != self.num_bands:
                    print(f"错误: 图像 '{img_path}' 的波段数 ({src.count}) 与预设 ({self.num_bands}) 不符。")
                    return None, None
                image = src.read().transpose((1, 2, 0))
            mask = np.array(Image.open(mask_path).convert("L"))
            if config["loss"]["type"] == "ComboSurface":
                with rasterio.open(dist_path) as src:
                    dist_map = src.read(1)
        except Exception as e:
            print(f"错误: 在索引 {shuffled_idx} 处加载图像或掩码失败: {e}")
            return None, None
        if self.num_classes == 1:
            mask[mask > 0] = 1
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            if config["loss"]["type"] == "ComboSurface":
                # 对距离图使用相同的空间变换，但不改变其数值
                dist_augmented = self.transform(image=dist_map, mask=dist_map)
                dist_map = dist_augmented["mask"]
        if self.num_classes == 1:
            if config["loss"]["type"] == "ComboSurface":
                return image, mask.unsqueeze(0).float(), dist_map.unsqueeze(0).float()
            else:
                return image, mask.unsqueeze(0).float()
        else:
            if config["loss"]["type"] == "ComboSurface":
                return image, mask.long(), dist_map.long()
            else:
                return image, mask.long()


class DatasetStatistics:
    def __init__(
        self,
        data_dirs: list,
        num_classes: int,
        num_bands: int = 3,
        cache_file: str = "dataset_stats.json",
    ):
        self.data_dirs = data_dirs
        self.num_classes = num_classes
        self.num_bands = num_bands
        self.image_dirs = [os.path.join(data_dir, "images") for data_dir in data_dirs]
        self.mask_dirs = [os.path.join(data_dir, "masks") for data_dir in data_dirs]
        self.cache_path = os.path.join(data_dirs[0], cache_file) if data_dirs else cache_file

    def _get_current_dataset_fingerprint(self):
        image_files = []
        for ext in ["*.tif", "*.png", "*.jpg", "*.jpeg", "*.tiff"]:
            for image_dir in self.image_dirs:
                imagename = os.path.join(image_dir, ext)
                imagefiles = glob.glob(imagename)
                image_files.extend(imagefiles)
        if not image_files:
            return None, []
        fingerprint = sorted([(p, os.path.getmtime(p)) for p in image_files])
        return image_files, fingerprint

    def get_stats(self):
        image_files, current_fingerprint = self._get_current_dataset_fingerprint()
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r") as f:
                stats = json.load(f)
            if (
                stats.get("num_bands") == self.num_bands
                and stats.get("fingerprint")
                and [(item[0], item[1]) for item in stats.get("fingerprint")] == current_fingerprint
            ):
                stats["mean"] = np.array(stats["mean"])
                stats["std"] = np.array(stats["std"])
                stats["class_weights"] = np.array(stats["class_weights"])
                return stats
        return self._calculate_and_save_stats(image_files, current_fingerprint)

    def _calculate_and_save_stats(self, image_files, fingerprint):
        if not image_files:
            raise FileNotFoundError(f"错误: 在 {self.image_dirs} 中没有找到任何训练集文件！")

        channel_sum = np.zeros(self.num_bands, dtype=np.float64)
        channel_sum_sq = np.zeros(self.num_bands, dtype=np.float64)
        pixel_count = 0
        for img_path in tqdm(image_files, desc="计算 Mean/Std"):
            try:
                with rasterio.open(img_path) as src:
                    if src.count != self.num_bands:
                        continue
                    img_np = src.read().transpose((1, 2, 0))
                h, w, _ = img_np.shape
                pixel_count += h * w
                channel_sum += np.sum(img_np, axis=(0, 1))
                channel_sum_sq += np.sum(np.square(img_np.astype(np.float64)), axis=(0, 1))
            except Exception as e:
                print(f"警告: 读取或处理图像 '{img_path}' 失败: {e}")
                continue

        raw_mean = channel_sum / pixel_count
        raw_std = np.sqrt(channel_sum_sq / pixel_count - np.square(raw_mean))

        scaled_mean = raw_mean / 255.0
        scaled_std = raw_std / 255.0

        class_pixel_counts = np.zeros(self.num_classes, dtype=np.int64)
        for img_path in tqdm(image_files, desc="计算 Class Weights"):
            # Find which image_dir this img_path belongs to
            found = False
            for i, image_dir in enumerate(self.image_dirs):
                if img_path.startswith(image_dir):
                    relative_path = os.path.relpath(img_path, image_dir)
                    mask_filename = os.path.splitext(relative_path)[0]
                    mask_path = None
                    for ext in [".png", ".tif", ".jpg", ".tiff"]:
                        potential_path = os.path.join(self.mask_dirs[i], mask_filename + ext)
                        if os.path.exists(potential_path):
                            mask_path = potential_path
                            break
                    if not mask_path:
                        continue
                    try:
                        mask = Image.open(mask_path).convert("L")
                        mask_np = np.array(mask)
                        mask_np[mask_np == 255] = 1
                        for j in range(self.num_classes):
                            class_pixel_counts[j] += np.sum(mask_np == j)
                        found = True
                    except Exception as e:
                        print(f"警告: 读取或处理掩码 '{mask_path}' 失败: {e}")
                        continue
                    break
            if not found:
                continue

        total_pixels = np.sum(class_pixel_counts)
        class_frequencies = class_pixel_counts / total_pixels
        class_weights = 1 / np.log(1.02 + class_frequencies)

        stats = {
            "num_bands": self.num_bands,
            "mean": scaled_mean.tolist(),
            "std": scaled_std.tolist(),
            "class_weights": class_weights.tolist(),
            "fingerprint": [[p, m] for p, m in fingerprint],
        }

        print(f"计算完成，结果已保存到 '{self.cache_path}'")
        with open(self.cache_path, "w") as f:
            json.dump(stats, f, indent=4)

        save_config(
            {
                "dataloader": {
                    "mean": scaled_mean.tolist(),
                    "std": scaled_std.tolist(),
                    "class_weights": class_weights.tolist(),
                }
            }
        )
        stats["mean"] = scaled_mean
        stats["std"] = scaled_std
        stats["class_weights"] = class_weights
        return stats


def get_train_transforms(config):
    image_resize = config["dataloader"].get("image_resize", [512, 512])
    return A.Compose(
        [
            A.Resize(image_resize[0], image_resize[1]),  # 调整图像尺寸
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=config["dataloader"]["mean"], std=config["dataloader"]["std"]),
            ToTensorV2(),
        ]
    )


def get_val_transforms(config):
    image_resize = config["dataloader"].get("image_resize", [512, 512])
    return A.Compose(
        [
            A.Resize(image_resize[0], image_resize[1]),  # 调整图像尺寸
            A.Normalize(mean=config["dataloader"]["mean"], std=config["dataloader"]["std"]),
            ToTensorV2(),
        ]
    )
