import torch
import torch.nn as nn
import numpy as np
from torch.nn import functional as F

# 新增：全局变量存储类别权重（仅CHBMIT使用，不影响其他数据集）
_CLASS_WEIGHTS = None

# 新增：设置权重的函数（供外部调用）
def set_loss_weights(weights):
    global _CLASS_WEIGHTS
    _CLASS_WEIGHTS = weights

def get_loss_module():
    # 核心修改：如果设置了权重，就传入权重；否则保留原有逻辑
    if _CLASS_WEIGHTS is not None:
        return NoFussCrossEntropyLoss(weight=_CLASS_WEIGHTS, reduction='none')
    else:
        return NoFussCrossEntropyLoss(reduction='none')  # 原有逻辑不变


def l2_reg_loss(model):
    """Returns the squared L2 norm of output layer of given model"""
    for name, param in model.named_parameters():
        if name == 'output_layer.weight':
            return torch.sum(torch.square(param))

  # VICReg 正则（防止表征坍缩，强烈推荐）
def vicreg(z1, z2):
    std_loss = (torch.std(z1, dim=0).mean() + torch.std(z2, dim=0).mean()) / 2
    cov_loss = (off_diagonal(torch.cov(z1.T)).pow(2).mean() + 
                off_diagonal(torch.cov(z2.T)).pow(2).mean()) / 2
    return 0.01 * (2 - std_loss + cov_loss)
def off_diagonal(x):
    """返回矩阵的非对角线元素"""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

class NoFussCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    pytorch's CrossEntropyLoss is fussy: 1) needs Long (int64) targets only, and 2) only 1D.
    This function satisfies these requirements
    新增：支持传入类别权重（解决CHBMIT类别不平衡）
    """

    def __init__(self, weight=None, ignore_index=-100, reduction='mean'):
        # 调用父类初始化，传入权重参数
        super().__init__(weight=weight, ignore_index=ignore_index, reduction=reduction)

    def forward(self, inp, target):
        # 原有逻辑：确保target是long类型，适配CrossEntropyLoss
        return F.cross_entropy(inp, target.long(), weight=self.weight,
                               ignore_index=self.ignore_index, reduction=self.reduction)
    
  