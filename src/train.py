#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
train.py

模型训练入口
"""

import torch
import os
import torch.optim as optim
from torch.utils.data import DataLoader
from datetime import datetime
import argparse
from tqdm import tqdm

from segmentation_models_pytorch.utils.metrics import IoU, Fscore
from torch.optim.lr_scheduler import ReduceLROnPlateau, PolynomialLR, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler

from config import load_config
from src.utils.logger import setup_logger
from src.utils.data_loader import MyDataLoader, DatasetStatistics, get_train_transforms, get_val_transforms
from src.networks.SMP import build_model
from src.networks.HRNet import HighResolutionNet
from src.networks.DBBANet.model import DBBANet
from src.loss import build_loss_fn
from src.predict import remove_module_prefix

logger = setup_logger(__name__, "train.log")


# -------------------------
# 针对不同模型的训练封装
# -------------------------
def train_smp_model(config):
    """用于 Unet 和 Deeplabv3+"""
    device = torch.device(config["device"])
    architecture = config["arch"]["network"]
    encoder = config["arch"]["encoder"]
    encoder_weights = config["arch"]["encoder_weights"]

    batch_size = config["train"]["batch_size"]
    epochs = config["train"]["epochs"]
    early_stopping_patience = config["train"].get("early_stopping_patience", 15)
    num_classes = config["train"]["num_classes"]
    checkpoint = config["train"].get("checkpoint", None)
    freeze_encoder = config["train"].get("freeze_encoder", False) if checkpoint else False

    mean = config["dataloader"]["mean"]
    std = config["dataloader"]["std"]
    class_weights = config["dataloader"].get("class_weights", None)

    lr_scheduler = config["lr_scheduler"]["type"]
    learning_rate = config["optimizer"]["learning_rate"]
    decoder_lr = config["optimizer"].get("decoder_lr", 0.0001)
    optimizer_type = config["optimizer"]["type"]
    momentum = config["optimizer"].get("momentum", 0.9)
    weight_decay = config["optimizer"].get("weight_decay", 0.0001)

    loss_type = config["loss"]["type"]

    stats_calculator = DatasetStatistics(
        data_dirs=config["dataloader"]["train_dir"],
        num_classes=num_classes,
        num_bands=config["dataloader"]["num_bands"],
    )
    # 更新到配置字典。
    config["dataloader"].update(stats_calculator.get_stats())

    # 记录本次训练超参数配置
    logger.info("--- 训练超参数配置 ---")
    logger.info(f"计算设备: {device}")
    logger.info(f"模型架构: {architecture}")
    logger.info(f"骨干网络: {encoder}")
    logger.info(f"骨干预训练权重: {encoder_weights}")
    logger.info(f"批次大小: {batch_size}")
    logger.info(f"训练轮次: {epochs}")
    logger.info(f"是否冻结骨干网络: {freeze_encoder}")
    logger.info(f"任务类型(num_classes): {num_classes}")
    logger.info(f"均值(Mean): {mean}")
    logger.info(f"标准差(Std): {std}")
    logger.info(f"类别权重(class_weights): {class_weights}")
    logger.info(f"优化器: {optimizer_type}")
    logger.info(f"学习率调度器: {lr_scheduler}")
    logger.info(f"初始学习率: {learning_rate}")
    logger.info(f"损失函数: {loss_type}")
    logger.info("------------------------------------------------")

    # 数据
    train_dataset = MyDataLoader(
        data_dirs=config["dataloader"]["train_dir"],
        num_bands=config["dataloader"]["num_bands"],
        num_classes=num_classes,
        transform=get_train_transforms(config),
    )
    val_dataset = MyDataLoader(
        data_dirs=config["dataloader"]["val_dir"],
        num_bands=config["dataloader"]["num_bands"],
        num_classes=num_classes,
        transform=get_val_transforms(config),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=config["train"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["train"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True
    )

    # 模型
    model = build_model(config)

    # loss
    loss_fn = build_loss_fn(config)

    scaler = GradScaler()

    if checkpoint is not None:
        logger.info(f"从 {checkpoint} 加载权重进行微调训练...")

        raw_ckpt = torch.load(checkpoint, map_location=device)

        if isinstance(raw_ckpt, dict):
            if "state_dict" in raw_ckpt:
                state_dict = raw_ckpt["state_dict"]
            elif "model_state_dict" in raw_ckpt:
                state_dict = raw_ckpt["model_state_dict"]
            else:
                state_dict = raw_ckpt
        else:
            state_dict = raw_ckpt

        state_dict = remove_module_prefix(state_dict)

        try:
            model.load_state_dict(state_dict)
        except Exception as e:
            logger.warning(f"加载权重失败: {checkpoint};")
            raise e

        # 冻结 encoder 的权重
        if freeze_encoder:
            logger.info(f"已冻结 encoder 的权重")
            for param in model.encoder.parameters():
                param.requires_grad = False

        # 微调时设置decoder的学习率
        if optimizer_type == "adam":
            optimizer = torch.optim.Adam(

                [
                    {"params": model.encoder.parameters(), "lr": learning_rate},           # encoder
                    {"params": model.decoder.parameters(), "lr": decoder_lr},              # decoder
                    {"params": model.segmentation_head.parameters(), "lr": decoder_lr},    # head
                ],
                weight_decay=weight_decay
            )
        elif optimizer_type == "sgd":
            optimizer = torch.optim.SGD(
                [
                    {"params": model.encoder.parameters(), "lr": learning_rate},            # encoder
                    {"params": model.decoder.parameters(), "lr": decoder_lr},               # decoder
                    {"params": model.segmentation_head.parameters(), "lr": decoder_lr},     # head
                ],
                momentum=momentum,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"未知优化器类型: {optimizer_type}")
    else:
        logger.info(f"未指定权重文件，将使用{encoder_weights}权重进行训练...")

        # 优化器
        if optimizer_type == "adam":
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_type == "sgd":
            optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"未知优化器类型: {optimizer_type}")

    # 学习率调度器
    if lr_scheduler == "poly":
        scheduler = PolynomialLR(optimizer, total_iters=epochs, power=0.9)
    elif lr_scheduler == "reduce":
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    elif lr_scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        raise ValueError(f"未知学习率调度器类型: {lr_scheduler}")

    metrics = [IoU(threshold=0.8, name="IoU"), Fscore(threshold=0.8, name="Fscore")]

    # 保存路径等
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{config['arch']['network']}_{config['arch']['encoder']}"
    save_dir = config["train"]["output_dir"]
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{model_name}_{timestamp_str}.pth")
    tensorboard_log_dir = os.path.join(config["log_dir"], "tensorboard_runs", f"{model_name}_{timestamp_str}")
    writer = SummaryWriter(log_dir=tensorboard_log_dir)

    logger.info(f"TensorBoard 日志将保存在: {tensorboard_log_dir}")

    best_iou_score = 0.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        import src.utils.global_params as gp
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"--- 开始第 {epoch + 1}/{epochs} epoch 训练！ 当前学习率为：{current_lr:.6f}---")

        # ----------------- 训练 -----------------
        model.train()
        train_loss_total = 0
        metric_sums = {m.__class__.__name__: 0.0 for m in metrics}
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training", unit="batch"):
            imgs, masks = batch[0].to(device), batch[1].to(device)
            if loss_type == "ComboSurface":
                dist_map = batch[2].to(device)
            optimizer.zero_grad()
            out = model(imgs)

            # 加权损失
            with autocast():
                if loss_type == "ComboSurface":
                    loss = loss_fn(out, masks, dist_map, gp.val_iou)
                else:
                    loss = loss_fn(out, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_total += loss.item() * imgs.size(0)

            # 计算指标
            out_pred = torch.sigmoid(out) if num_classes == 1 else torch.softmax(out, dim=1)
            for m in metrics:
                batch_metric = m(out_pred, masks).item()
                metric_sums[m.__class__.__name__] += batch_metric * imgs.size(0)

        train_loss_avg = train_loss_total / len(train_loader.dataset)
        train_metrics_avg = {k: v / len(train_loader.dataset) for k, v in metric_sums.items()}

        # ----------------- 验证 -----------------
        model.eval()
        val_loss_total = 0
        metric_sums = {m.__class__.__name__: 0.0 for m in metrics}
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} - Validation", unit="batch"):
                imgs, masks = batch[0].to(device), batch[1].to(device)
                if loss_type == "ComboSurface":
                    dist_map = batch[2].to(device)

                out = model(imgs)
                if loss_type == "ComboSurface":
                    # 确保在验证阶段也使用相同的损失计算方式
                    with autocast():
                        loss = loss_fn(out, masks, dist_map, gp.val_iou)
                else:
                    loss = loss_fn(out, masks)

                val_loss_total += loss.item() * imgs.size(0)

                # 指标
                out_pred = torch.sigmoid(out) if num_classes == 1 else torch.softmax(out, dim=1)
                for m in metrics:
                    metric_sums[m.__class__.__name__] += m(out_pred, masks).item() * imgs.size(0)

        val_loss_avg = val_loss_total / len(val_loader.dataset)
        val_metrics_avg = {k: v / len(val_loader.dataset) for k, v in metric_sums.items()}

        # ----------------- 日志 -----------------
        logger.info(
            f"第 {epoch + 1} epoch 结束. "
            f"Train Loss: {train_loss_avg:.4f}, "
            f"Val Loss: {val_loss_avg:.4f}, "
            f"Val IoU: {val_metrics_avg['IoU']:.4f}, "
            f"Val Dice: {val_metrics_avg['Fscore']:.4f}"
        )

        gp.val_iou = val_metrics_avg['IoU']

        # ----------------- TensorBoard -----------------
        writer.add_scalar("Loss/train", train_loss_avg, epoch)
        writer.add_scalar("Loss/validation", val_loss_avg, epoch)
        writer.add_scalar("IoU/validation", val_metrics_avg["IoU"], epoch)
        writer.add_scalar("Dice/validation", val_metrics_avg["Fscore"], epoch)
        writer.add_scalar("Learning_Rate", current_lr, epoch)

        # ----------------- 保存模型 -----------------
        if val_metrics_avg["IoU"] > best_iou_score:
            best_iou_score = val_metrics_avg["IoU"]
            torch.save(model.state_dict(), save_path)
            logger.info(f"验证集 IoU 提升至: {best_iou_score:.4f}。保存当前最佳模型至: {save_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            logger.info(f"验证集 IoU 未提升。早停计数: {epochs_no_improve}/{early_stopping_patience}")

        # ----------------- 调整学习率 -----------------
        if lr_scheduler == "reduce":
            scheduler.step(val_metrics_avg["IoU"])
        else:
            scheduler.step()

        # ----------------- 早停 -----------------
        if epochs_no_improve >= early_stopping_patience:
            logger.info(f"验证集 IoU 已连续 {early_stopping_patience} 个 epoch 未提升，触发早停。")
            break

    writer.close()
    logger.info(f"训练结束! 最终模型保存在：{save_path}")


def train_hrnet_model(config):
    """用于 HRNet OCR 分割"""
    device = torch.device(config["device"])
    num_classes = config["train"]["num_classes"]
    architecture = config["arch"]["network"]
    num_channels = config["arch"]["num_channels"]
    learning_rate = config["optimizer"]["learning_rate"]
    batch_size = config["train"]["batch_size"]
    epochs = config["train"]["epochs"]
    mean = config["dataloader"]["mean"]
    std = config["dataloader"]["std"]
    class_weights = config["dataloader"].get("class_weights", None)
    optimizer_type = config["optimizer"]["type"]
    weight_decay = config["optimizer"].get("weight_decay", 0.0001)
    lr_scheduler = config["lr_scheduler"]["type"]
    early_stopping_patience = config["train"].get("early_stopping_patience", 15)
    momentum = config["optimizer"].get("momentum", 0.9)
    loss_type = config["loss"]["type"]

    # 记录本次训练超参数配置
    logger.info("--- 训练超参数配置 ---")
    logger.info(f"计算设备: {device}")
    logger.info(f"模型架构: {architecture}")
    logger.info(f"分支通道数: {num_channels}")
    logger.info(f"批次大小: {batch_size}")
    logger.info(f"训练轮次: {epochs}")
    logger.info(f"任务类型(num_classes): {num_classes}")
    logger.info(f"均值(Mean): {mean}")
    logger.info(f"标准差(Std): {std}")
    logger.info(f"类别权重(class_weights): {class_weights}")
    logger.info(f"优化器: {optimizer_type}")
    logger.info(f"学习率调度器: {lr_scheduler}")
    logger.info(f"初始学习率: {learning_rate}")
    logger.info(f"损失函数: {loss_type}")
    logger.info("------------------------------------------------")

    # 数据
    train_dataset = MyDataLoader(
        data_dirs=config["dataloader"]["train_dir"],
        num_bands=config["dataloader"]["num_bands"],
        num_classes=num_classes,
        transform=get_train_transforms(config),
    )
    val_dataset = MyDataLoader(
        data_dirs=config["dataloader"]["val_dir"],
        num_bands=config["dataloader"]["num_bands"],
        num_classes=num_classes,
        transform=get_val_transforms(config),
    )

    total_sample_num = len(train_dataset) + len(val_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=config["train"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["train"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True
    )

    model = HighResolutionNet(config)
    model.to(device)

    # loss
    loss_fn = build_loss_fn(config)

    sclaer = GradScaler()

    # 优化器
    if optimizer_type == "adam":
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_type == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"未知优化器类型: {optimizer_type}")

    # 学习率调度器
    if lr_scheduler == "poly":
        scheduler = PolynomialLR(optimizer, total_iters=epochs, power=0.9)
    elif lr_scheduler == "reduce":
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    elif lr_scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        raise ValueError(f"未知学习率调度器类型: {lr_scheduler}")

    metrics = [IoU(threshold=0.8, name="IoU"), Fscore(threshold=0.8, name="Fscore")]

    # 保存路径等
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_name = f"{config['arch']['network']}_{config['arch']['num_channels']}"

    save_dir = config["train"]["output_dir"]
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"{model_name}_{total_sample_num}_{timestamp_str}.pth")

    tensorboard_log_dir = os.path.join(config["log_dir"], "tensorboard_runs", f"{model_name}_{timestamp_str}")
    writer = SummaryWriter(log_dir=tensorboard_log_dir)

    logger.info(f"TensorBoard 日志将保存在: {tensorboard_log_dir}")

    best_iou_score = 0.0
    epochs_no_improve = 0
    for epoch in range(epochs):
        import src.utils.global_params as gp
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"--- 开始第 {epoch + 1}/{epochs} epoch 训练！ 当前学习率为：{current_lr:.6f} ---")

        # ----------------- 训练 -----------------
        model.train()
        train_loss_total = 0
        metric_sums = {m.__class__.__name__: 0.0 for m in metrics}
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training", unit="batch"):
            imgs, masks = batch[0].to(device), batch[1].to(device)
            if loss_type == "ComboSurface":
                dist_maps = batch[2].to(device)
            optimizer.zero_grad()
            out, out_aux = model(imgs)

            # 加权损失
            with autocast():
                if loss_type == "ComboSurface":
                    loss_out = loss_fn(out, masks, dist_maps, gp.val_iou)
                    loss_aux = loss_fn(out_aux, masks, dist_maps, gp.val_iou)
                else:
                    loss_out = loss_fn(out, masks)
                    loss_aux = loss_fn(out_aux, masks)
                loss = 0.7 * loss_out + 0.3 * loss_aux

            sclaer.scale(loss).backward()
            sclaer.step(optimizer)
            sclaer.update()

            train_loss_total += loss.item() * imgs.size(0)

            # 计算指标
            out_pred = torch.sigmoid(out) if num_classes == 1 else torch.softmax(out, dim=1)
            for m in metrics:
                batch_metric = m(out_pred, masks).item()
                metric_sums[m.__class__.__name__] += batch_metric * imgs.size(0)

        train_loss_avg = train_loss_total / len(train_loader.dataset)
        train_metrics_avg = {k: v / len(train_loader.dataset) for k, v in metric_sums.items()}

        # ----------------- 验证 -----------------
        model.eval()
        val_loss_total = 0
        metric_sums = {m.__class__.__name__: 0.0 for m in metrics}
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation", unit="batch"):
                imgs, masks = batch[0].to(device), batch[1].to(device)
                if loss_type == "ComboSurface":
                    dist_maps = batch[2].to(device)

                out, out_aux = model(imgs)

                with autocast():
                    if loss_type == "ComboSurface":
                        loss_out = loss_fn(out, masks, dist_maps, gp.val_iou)
                        loss_aux = loss_fn(out_aux, masks, dist_maps, gp.val_iou)
                    else:
                        loss_out = loss_fn(out, masks)
                        loss_aux = loss_fn(out_aux, masks)
                loss = loss_out + 0.4 * loss_aux
                val_loss_total += loss.item() * imgs.size(0)

                # 指标
                out_pred = torch.sigmoid(out) if num_classes == 1 else torch.softmax(out, dim=1)
                for m in metrics:
                    metric_sums[m.__class__.__name__] += m(out_pred, masks).item() * imgs.size(0)

        val_loss_avg = val_loss_total / len(val_loader.dataset)
        val_metrics_avg = {k: v / len(val_loader.dataset) for k, v in metric_sums.items()}

        # ----------------- 日志 -----------------
        logger.info(
            f"第 {epoch + 1} epoch 结束. "
            f"Train Loss: {train_loss_avg:.4f}, "
            f"Val Loss: {val_loss_avg:.4f}, "
            f"Val IoU: {val_metrics_avg['IoU']:.4f}, "
            f"Val Dice: {val_metrics_avg['Fscore']:.4f}"
        )

        gp.val_iou = val_metrics_avg["IoU"]

        # ----------------- TensorBoard -----------------
        writer.add_scalar("Loss/train", train_loss_avg, epoch)
        writer.add_scalar("Loss/validation", val_loss_avg, epoch)
        writer.add_scalar("IoU/validation", val_metrics_avg["IoU"], epoch)
        writer.add_scalar("Dice/validation", val_metrics_avg["Fscore"], epoch)
        writer.add_scalar("Learning_Rate", current_lr, epoch)

        # ----------------- 保存模型 -----------------
        if val_metrics_avg["IoU"] > best_iou_score:
            best_iou_score = val_metrics_avg["IoU"]
            torch.save(model.state_dict(), save_path)
            logger.info(f"验证集 IoU 提升至: {best_iou_score:.4f}。保存当前最佳模型至: {save_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            logger.info(f"验证集 IoU 未提升。早停计数: {epochs_no_improve}/{early_stopping_patience}")

        # ----------------- 调整学习率 -----------------
        if lr_scheduler == "reduce":
            scheduler.step(val_metrics_avg["IoU"])
        else:
            scheduler.step()

        # ----------------- 早停 -----------------
        if epochs_no_improve >= early_stopping_patience:
            logger.info(f"验证集 IoU 已连续 {early_stopping_patience} 个 epoch 未提升，触发早停。")
            break

    writer.close()
    logger.info(f"训练结束! 最终模型保存在：{save_path}")


# -------------------------
# 主函数
# -------------------------
def main(config):
    arch = config["arch"]["network"]
    if arch == "hrnet":
        train_hrnet_model(config)
    else:
        train_smp_model(config)


def get_args():
    parser = argparse.ArgumentParser(description="训练语义分割模型训练...")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件的路径")
    parser.add_argument("--lr", type=float, help="学习率")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--epochs", type=int, help="训练轮次")
    parser.add_argument("--device", type=str, help="计算设备 (例如 'cuda' 或 'cpu')")
    parser.add_argument("--num_classes", type=int, help="类别数")
    parser.add_argument("--num_bands", type=int, help="影像波段数")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    config = load_config(args.config)

    if args.lr:
        config["optimizer"]["learning_rate"] = args.lr
    if args.batch_size:
        config["train"]["batch_size"] = args.batch_size
    if args.epochs:
        config["train"]["epochs"] = args.epochs
    if args.device:
        config["device"] = args.device
    if args.num_classes:
        config["train"]["num_classes"] = args.num_classes
    if args.num_bands:
        config["dataloader"]["num_bands"] = args.num_bands

    main(config)
