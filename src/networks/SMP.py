#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SMP.py
模型构建函数,利用 segmentation_models_pytorch 库快速构建模型

Author he.cl
Date 2025-06-25
"""

import torch
import segmentation_models_pytorch as smp
import os
import sys

backbones = {
    "res18": "resnet18",
    "res34": "resnet34",
    "res50": "resnet50",
    "res101": "resnet101",
    "resx101x4": "resnext101_32x4d",
    "resx101x8": "resnext101_32x8d",
    "resx101x16": "resnext101_32x16d",
    "effi-b5": "efficientnet-b5",
    "effi-b6": "efficientnet-b6",
    "effi-b7": "efficientnet-b7",
}

def build_model(config):

    arch = config["arch"]["network"]

    if arch == "unet":
        return unet(config)
    elif arch == "unetpp":
        return unetplusplus(config)
    elif arch == "dplbv3p":
        return deeplabv3plus(config)
    else:
        raise ValueError(f"未知网络: {arch}")


def unet(config):
    """
    创建 U-Net 模型

    Args:
        config: 模型参数

    Returns:
        torch.nn.Module: 创建好的模型
    """
    # 模型配置参数
    model = smp.Unet(
        encoder_name=backbones[config["arch"]["encoder"]],
        encoder_weights=config["arch"]["encoder_weights"],
        in_channels=config["arch"]["in_channels"],
        classes=config["train"]["num_classes"],
        activation=config["arch"].get("activation", None),
        decoder_dropout=config["arch"].get("decoder_dropout", None),
    )

    # 将模型移动到指定设备 (CPU or GPU)
    model.to(config["device"])

    return model


def unetplusplus(config):
    """
    创建 U-Net++ 模型

    Args:
        config: 模型参数

    Returns:
        torch.nn.Module: 创建好的模型
    """
    # 模型配置参数
    model = smp.UnetPlusPlus(
        encoder_name=backbones[config["arch"]["encoder"]],
        encoder_weights=config["arch"]["encoder_weights"],
        in_channels=config["arch"]["in_channels"],
        classes=config["train"]["num_classes"],
        activation=config["arch"].get("activation", None),  # 使用 .get() 增加灵活性
        decoder_dropout=config["arch"].get("decoder_dropout", None),
    )

    model.to(config["device"])

    return model


def deeplabv3plus(config):
    """
    创建 DeepLabV3Plus 模型

    Args:
        config: 模型参数

    Returns:
        torch.nn.Module: 创建好的模型
    """
    model = smp.DeepLabV3Plus(
        encoder_name=backbones[config["arch"]["encoder"]],
        encoder_weights=config["arch"]["encoder_weights"],
        in_channels=config["arch"]["in_channels"],
        classes=config["train"]["num_classes"],
        activation=config["arch"].get("activation", None),
        decoder_dropout=config["arch"].get("decoder_dropout", None),
    )

    model.to(config["device"])

    return model
