#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
loss.py

Description: 复合损失函数。
- BoundaryLoss: 提升边界预测准确率。
- ExpertComboLoss: 组合FocalLoss, LovaszLoss,  BoundaryLoss

Author he.cl
Date 2025-09-19
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss, LovaszLoss, SoftBCEWithLogitsLoss


class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.__name__ = "cross_entropy_loss"
        self.ceriterion = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        return self.ceriterion(logits, targets)


class ExpertComboLoss(nn.Module):

    def __init__(self, alpha=0.1, beta=0.2, gamma=0.7, mode="binary"):
        """
        初始化复合损失函数。
        如果发现地块的整体形状（例如，大面积区域的完整性）不佳，可以适当增加 beta (LovaszLoss 的权重)。
        如果地块的形状很好，但边缘仍然模糊或不精确，可以增加 gamma (BoundaryLoss 的权重)。
        Args:
            alpha (float): FocalLoss 的权重。
            beta (float): LovaszLoss 的权重。
            gamma (float): BoundaryLoss 的权重。
            mode (str): 分割模式, 'binary' 或 'multiclass'。
        """
        super().__init__()
        self.__name__ = "expert_combo_loss"
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mode = mode

        # 初始化各个损失函数
        self.focal = FocalLoss(mode=mode)
        self.lovasz = LovaszLoss(mode=mode)
        self.boundary = SurfaceLoss()

        print(f"ExpertComboLoss 已初始化，模式: {self.mode}")
        print(f"权重 -> Focal: {self.alpha}, Lovasz: {self.beta}, Boundary: {self.gamma}")

    def forward(self, logits, targets):
        """
        计算总损失。
        logits: 模型的原始输出 (N, C, H, W)
        targets: 真值标签 (N, H, W) or (N, 1, H, W)
        """
        # 计算各个损失分量
        focal_loss = self.focal(logits, targets)
        lovasz_loss = self.lovasz(logits, targets)
        boundary_loss = self.boundary(logits, targets)

        # 加权求和
        total_loss = self.alpha * focal_loss + self.beta * lovasz_loss + self.gamma * boundary_loss

        return total_loss


class ComboLoss(torch.nn.Module):
    def __init__(self, mode, alpha=0.5, beta=0.5, class_weights=None):
        super(ComboLoss, self).__init__()
        self.__name__ = "combo_loss"
        self.alpha = alpha
        self.beta = beta
        self.dice = DiceLoss(mode=mode)
        if mode == "binary":
            self.ce = SoftBCEWithLogitsLoss()
        else:
            self.ce = torch.nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits, targets):
        dice_loss = self.dice(logits, targets)
        ce_loss = self.ce(logits, targets)
        return self.alpha * dice_loss + self.beta * ce_loss


class SurfaceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, dist_maps):
        probs = F.softmax(logits, dim=1)

        pc = probs.type(torch.float32)  # NCHW
        dc = dist_maps.type(torch.float32)

        multipled = einsum("bkwh,bkwh->bkwh", pc, dc)

        loss = multipled.mean()

        return loss


class ComboSurfaceLoss(nn.Module):
    def __init__(self, mode='binary'):
        super().__init__()
        self.dice_loss = DiceLoss(mode=mode)
        self.focal_loss = FocalLoss(alpha=0.25, mode=mode)
        self.lovasz_loss = LovaszLoss(mode=mode)
        self.surface_loss = SurfaceLoss()

    def forward(self, logits, targets, dist_maps, val_iou):
        if val_iou <= 0.6:
            alpha = 0.3
            beta = 0.7
            gamma = 0
            delta = 0
        elif 0.6 < val_iou <= 0.7:
            alpha = 0.1
            beta = 0.3
            gamma = 0.4
            delta = 0.3
        else:
            alpha = 0.1
            beta = 0.1
            gamma = 0.3
            delta = 0.5

        dice_loss = self.dice_loss(logits, targets)
        focal_loss = self.focal_loss(logits, targets)
        surface_loss = self.surface_loss(logits, dist_maps)
        lovasz_loss = self.lovasz_loss(logits, targets)

        loss = alpha * dice_loss + beta * focal_loss + gamma * lovasz_loss + delta * surface_loss
        return loss



def build_loss_fn(config):
    device = config["device"]
    loss_type = config["loss"]["type"]
    mode = config["loss"]["mode"]

    if loss_type == "CE":
        return CrossEntropyLoss()
    elif loss_type == "Focal":
        return FocalLoss(
            mode=mode,
            alpha=None,
            gamma=2.0,
            ignore_index=None,
            reduction='mean',
            normalized=False,
            reduced_threshold=None
        )
    elif loss_type == "Dice":
        return DiceLoss(
            mode=mode,
            classes=None,
            log_loss=False,
            from_logits=True,
            smooth=0.0,
            ignore_index=None,
            eps=1e-7,
        )
    elif loss_type == "Expert":
        return ExpertComboLoss(mode=mode)
    elif loss_type == "Combo":
        class_weights = config["dataloader"]["class_weights"]
        class_weights = torch.tensor(class_weights, device=device).float() if class_weights else None
        return ComboLoss(mode=mode, class_weights=class_weights)
    elif loss_type == "Surface":
        return SurfaceLoss()
    elif loss_type == "ComboSurface":
        return ComboSurfaceLoss(mode=mode)
    else:
        raise ValueError(f"不支持的损失类型: {loss_type}")
