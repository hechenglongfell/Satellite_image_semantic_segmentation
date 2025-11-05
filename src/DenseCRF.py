import os
import gc
import cv2
import sys
import time
import logging
import tempfile

# 防止GDAL_DATA路径警告
gdal_data_path = os.path.join(os.path.dirname(sys.executable), "Library", "share", "gdal")
os.environ["GDAL_DATA"] = gdal_data_path
import rasterio
import numpy as np
import pydensecrf.densecrf as dcrf
from tqdm import tqdm
from datetime import datetime
from rasterio.windows import Window
from pydensecrf.utils import unary_from_softmax

# 设置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DenseCRFProcessor:
    """
    DenseCRF 推理类

    Attributes:
        block_size: 分块处理影像时分块的大小
        overlap: 分块间的重叠大小
        sxy_gauss: 高斯核的空间标准差，决定了空间距离的权重衰减速度，高值鼓励更远空间上接近的像素具有相同标签
        compat_gauss: 高斯核的兼容性系数，决定了当相邻像素被分配不同标签时的惩罚程度，高值鼓励相邻像素具有相同标签
        sxy_bilat: 双边核的空间标准差，决定基于空间位置和颜色差异的成对势，高值鼓励更远空间上接近且颜色相似的像素具有相同标签
        srgb: 双边核的颜色标准差，决定了颜色差异的权重衰减速度，高值允许认为颜色差异较大的像素是相同标签
        compat_bilat: 双边核的兼容性系数，决定了基于颜色和空间差异的标签惩罚强度，高值鼓励颜色和空间上相似的像素具有相同标签
        iterations: 迭代次数，高值更平滑
    """

    def __init__(
        self,
        block_size=1024,
        overlap=128,
        sxy_gauss=3,
        compat_gauss=3,
        sxy_bilat=80,
        srgb=13,
        compat_bilat=10,
        iterations=10,
    ):
        self.block_size = block_size
        self.overlap = overlap
        self.sxy_gauss = sxy_gauss
        self.compat_gauss = compat_gauss
        self.sxy_bilat = sxy_bilat
        self.srgb = srgb
        self.compat_bilat = compat_bilat
        self.iterations = iterations

    def read_geotiff_block(self, file_path, window):
        """读取GeoTIFF分块"""
        try:
            with rasterio.open(file_path) as src:
                block = src.read(window=window, boundless=True)
                profile = src.profile
                transform = src.window_transform(window)
                shape = src.shape
                nodata = src.nodata
                if nodata is not None:
                    # 记录nodata比例
                    nodata_mask = block == nodata
                    nodata_ratio = np.mean(nodata_mask)
                    logger.debug(f"块nodata比例: {nodata_ratio:.2%}")
                    # 仅当nodata比例不过高时替换
                    if nodata_ratio < 0.99:  # 可调阈值
                        block = np.where(nodata_mask, 0, block)  # 用0替换nodata
                        # block = np.clip(block, 0.0, 1.0)  # 归一化
                    else:
                        logger.warning("块nodata比例过高，跳过")
                        return None, None, None, None
                return block, profile, transform, shape
        except Exception as e:
            logger.error(f"读取GeoTIFF块失败 ({file_path}): {e}")
            return None, None, None, None

    def normalize_probabilities(self, prob_foreground):
        """标准化前景概率到[0,1]"""
        if prob_foreground.dtype == np.uint8:
            prob_foreground = prob_foreground.astype(np.float32) / 255.0
        else:
            prob_foreground = prob_foreground.astype(np.float32)
        prob_foreground = np.clip(prob_foreground, 0.0, 1.0)
        # 检查NaN
        nan_ratio = np.isnan(prob_foreground).mean()
        if nan_ratio > 0.9:
            logger.warning("概率图NaN比例过高，跳过")
            return None
        if nan_ratio > 0:
            prob_foreground = np.nan_to_num(prob_foreground, nan=0.0)
        return prob_foreground

    def apply_densecrf_block(self, image_block, prob_block):
        """对单个块应用DenseCRF"""
        if image_block is None or prob_block is None:
            raise ValueError("输入块无效")

        # 维度检查和重塑
        if image_block.ndim == 2:
            # 单波段图像，扩展为3D
            image_block = image_block[np.newaxis, ...]
        elif image_block.ndim == 3:
            # 多波段图像，需要确保是(H, W, C)格式，rasterio默认形状是(C, H, W)，需要转换为(H, W, C)
            image_block = np.transpose(image_block, (1, 2, 0))
        elif image_block.ndim != 3:
            raise ValueError(f"image_block 维度错误: {image_block.shape}")

        if prob_block.ndim != 2:
            raise ValueError(f"prob_block 维度错误: {prob_block.shape}")

        H, W = image_block.shape[:2]
        num_classes = 2

        # 标准化概率
        P_f = self.normalize_probabilities(prob_block)
        if P_f is None:
            raise ValueError("概率图无效")
        P_b = 1.0 - P_f
        prob_map = np.stack([P_b, P_f], axis=-1)
        prob_map = np.ascontiguousarray(prob_map)

        # 确保影像块为uint8 [0,255]并转换为正确的形状
        if image_block.dtype != np.uint8:
            # 先转换数据类型
            image_block = np.clip(image_block, 0, 255).astype(np.uint8)

        # 确保是C连续的(H, W, C)格式
        image_block = np.ascontiguousarray(image_block)

        # 检查最终形状是否符合DenseCRF要求
        if image_block.shape[:2] != (H, W):
            raise ValueError(f"图像块形状 {image_block.shape} 与期望的 {(H, W)} 不匹配")
        if image_block.shape[2] != 3:
            logger.warning(f"图像块波段数 {image_block.shape[2]} 不是期望的 3")

        # 初始化DenseCRF
        d = dcrf.DenseCRF2D(W, H, num_classes)
        unary = unary_from_softmax(np.transpose(prob_map, (2, 0, 1))).copy(order="C")
        d.setUnaryEnergy(unary)

        # 成对势 - 确保image_block是(H, W, 3)格式
        d.addPairwiseGaussian(sxy=self.sxy_gauss, compat=self.compat_gauss)
        d.addPairwiseBilateral(sxy=self.sxy_bilat, srgb=self.srgb, rgbim=image_block, compat=self.compat_bilat)

        # 推理
        Q = d.inference(self.iterations)
        result = np.argmax(Q, axis=0).reshape((H, W)).astype(np.uint8)
        return result

    def process_large_image(self, image_path, prob_path, output_path, image_bands=(1, 2, 3), prob_band=1):
        """
        处理大尺度影像。若影像很大，处理中会产生数GB的中间文件

        Args:
            image_path: 原始影像路径 (GeoTIFF)
            prob_path: 概率图路径 (GeoTIFF)
            output_path: 输出二值图路径
            image_bands: 使用的影像波段 (RGB: (1,2,3))
            prob_band: 概率图波段索引
        """
        logger.info("开始分块处理...")

        # 检查影像
        try:
            with rasterio.open(image_path) as src_img:
                img_height, img_width = src_img.shape
                img_bands = src_img.count
                img_profile = src_img.profile
                logger.info(f"影像尺寸: {img_width} x {img_height}, 波段数: {img_bands}")
                # 验证波段索引
                if max(image_bands) > img_bands:
                    raise ValueError(f"波段索引 {image_bands} 超出影像波段数 {img_bands}")
        except Exception as e:
            logger.error(f"无法打开影像文件 {image_path}: {e}")
            raise

        # 检查概率图
        try:
            with rasterio.open(prob_path) as src_prob:
                prob_height, prob_width = src_prob.shape
                prob_bands = src_prob.count
                logger.info(f"概率图尺寸: {prob_width} x {prob_height}, 波段数: {prob_bands}")
                assert img_height == prob_height and img_width == prob_width, "影像和概率图尺寸不匹配"
                if prob_band > prob_bands:
                    raise ValueError(f"概率图波段索引 {prob_band} 超出波段数 {prob_bands}")
        except Exception as e:
            logger.error(f"无法打开概率图文件 {prob_path}: {e}")
            raise

        # 分块
        step = self.block_size - self.overlap
        num_blocks_row = (img_height - self.overlap - 1) // step + 1
        num_blocks_col = (img_width - self.overlap - 1) // step + 1
        logger.info(f"分块数量: {num_blocks_row} x {num_blocks_col}")
        logger.info(f"块大小: {self.block_size}x{self.block_size}, 重叠: {self.overlap}")

        # 创建临时中间文件，避免大数组常驻内存
        result_memmap_path = tempfile.mktemp(suffix="_result.dat")
        count_memmap_path = tempfile.mktemp(suffix="_count.dat")

        result = np.memmap(result_memmap_path, dtype=np.float32, mode="w+", shape=(img_height, img_width))
        count_map = np.memmap(count_memmap_path, dtype=np.float32, mode="w+", shape=(img_height, img_width))
        result[:] = 0
        count_map[:] = 0

        try:
            for row_idx in tqdm(range(num_blocks_row), desc="处理行"):
                for col_idx in range(num_blocks_col):
                    row_start = row_idx * step
                    col_start = col_idx * step
                    row_end = min(row_start + self.block_size, img_height)
                    col_end = min(col_start + self.block_size, img_width)
                    window = Window(col_start, row_start, col_end - col_start, row_end - row_start)

                    # 读取影像块
                    image_block, _, _, _ = self.read_geotiff_block(image_path, window)
                    if image_block is None:
                        logger.warning(f"跳过块 ({row_idx}, {col_idx}): 影像无效值过多或读取失败")
                        continue

                    # 选择波段
                    if len(image_block.shape) == 3:
                        try:
                            image_block = image_block[[b - 1 for b in image_bands]]
                            image_block = np.ascontiguousarray(image_block)
                            logger.debug(f"块 ({row_idx}, {col_idx}) 影像形状: {image_block.shape}")
                        except IndexError as e:
                            logger.error(f"波段索引错误 ({image_bands}): {e}")
                            continue
                    else:
                        image_block = image_block[np.newaxis, ...]
                        image_block = np.ascontiguousarray(image_block)
                        logger.debug(f"块 ({row_idx}, {col_idx}) 单波段扩展: {image_block.shape}")

                    # 读取概率块
                    prob_block_full, _, _, _ = self.read_geotiff_block(prob_path, window)
                    if prob_block_full is None:
                        logger.warning(f"跳过块 ({row_idx}, {col_idx}): 概率图读取失败")
                        continue

                    try:
                        prob_block = prob_block_full[prob_band - 1]
                        logger.debug(f"块 ({row_idx}, {col_idx}) 概率图形状: {prob_block.shape}")
                    except IndexError as e:
                        logger.error(f"概率图波段索引错误 ({prob_band}): {e}")
                        continue

                    # 调整尺寸
                    min_h = min(image_block.shape[1], prob_block.shape[0])
                    min_w = min(image_block.shape[2], prob_block.shape[1])
                    image_block = image_block[..., :min_h, :min_w]
                    prob_block = prob_block[:min_h, :min_w]

                    # 应用DenseCRF
                    try:
                        binary_block = self.apply_densecrf_block(image_block, prob_block)
                    except Exception as e:
                        logger.warning(f"块 ({row_idx}, {col_idx}) 处理失败: {e}")
                        continue

                    # 计算权重
                    block_h, block_w = binary_block.shape
                    row_end = row_start + block_h
                    col_end = col_start + block_w
                    if self.overlap > 0:
                        row_weights = np.ones(block_h, dtype=np.float32)
                        col_weights = np.ones(block_w, dtype=np.float32)
                        if row_start > 0:
                            row_weights[: self.overlap] = np.linspace(0, 1, self.overlap)
                        if col_start > 0:
                            col_weights[: self.overlap] = np.linspace(0, 1, self.overlap)
                        if row_end < img_height:
                            row_weights[-self.overlap :] = np.linspace(1, 0, self.overlap)
                        if col_end < img_width:
                            col_weights[-self.overlap :] = np.linspace(1, 0, self.overlap)
                        weights = np.outer(row_weights, col_weights)
                    else:
                        weights = np.ones((block_h, block_w), dtype=np.float32)

                    # 融合到memmap
                    result[row_start:row_end, col_start:col_end] += binary_block * weights
                    count_map[row_start:row_end, col_start:col_end] += weights

                    del image_block, prob_block, prob_block_full, binary_block, weights
                    gc.collect()

            # 分块归一化并写入GeoTIFF
            img_profile.update({"count": 1, "dtype": "uint8", "compress": "lzw"})
            with rasterio.open(output_path, "w", **img_profile) as dst:
                block_size = 1024
                for row_start in range(0, img_height, block_size):
                    for col_start in range(0, img_width, block_size):
                        row_end = min(row_start + block_size, img_height)
                        col_end = min(col_start + block_size, img_width)

                        res_block = result[row_start:row_end, col_start:col_end]
                        cnt_block = count_map[row_start:row_end, col_start:col_end]

                        mask = cnt_block > 0
                        out_block = np.zeros_like(res_block, dtype=np.uint8)
                        out_block[mask] = (res_block[mask] / cnt_block[mask]).round().astype(np.uint8)

                        out_block = np.squeeze(out_block)
                        if out_block.ndim != 2:
                            logger.error(f"out_block 形状异常: {out_block.shape}")
                            raise ValueError(f"out_block 维度异常: {out_block.shape}")

                        dst.write(
                            out_block,
                            1,
                            window=Window(col_start, row_start, col_end - col_start, row_end - row_start),
                        )
        finally:
            result._mmap.close()
            count_map._mmap.close()

            del result, count_map
            gc.collect()
            time.sleep(0.5)  # 等待文件关闭

            def safe_remove(path):
                retries = 5
                for i in range(retries):
                    try:
                        if os.path.exists(path):
                            os.remove(path)
                            logger.info(f"成功删除临时文件: {path}")
                        return
                    except Exception as e:
                        logger.warning(f"删除失败 (尝试 {i+1}/{retries}): {e}")
                        time.sleep(1)  # 等待1秒重试
                logger.error(f"最终无法删除临时文件: {path}")

            safe_remove(result_memmap_path)
            safe_remove(count_memmap_path)

        logger.info(f"结果保存至: {output_path}")
        return output_path


def main():
    processor = DenseCRFProcessor(
        block_size=1024, overlap=128, sxy_gauss=2, compat_gauss=3, sxy_bilat=10, srgb=8, compat_bilat=10, iterations=5
    )

    image_path = r"data/test/images/xunsi.tif"
    prob_path = r"outputs/prediction_results/xunsi_pred_by_best_model_unetplusplus_resnext101_32x4d_20251017_015629_20251017_113148_alldata.tif"

    prob_name = os.path.basename(prob_path)
    cur_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"densecrf_{cur_time}_{prob_name.split('by_')[1]}"

    output_path = rf"outputs/densecrf_results/{out_name}"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        result = processor.process_large_image(
            image_path=image_path, prob_path=prob_path, output_path=output_path, image_bands=(1, 2, 3), prob_band=1
        )
        logger.info("处理完成！")
    except Exception as e:
        logger.error(f"处理失败: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
