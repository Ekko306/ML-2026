"""基础张量类：所有层计算的基石。

来源：guide.md『一、4. 统一的张量操作底层』。
基础运算的数学出处：PPT 第22页 神经元前向 z = w^T x + b 的矩阵形式，
以及 第23页 多神经元向量化 z[1] = W[1] x + b[1]（矩阵乘法 + 逐元素加偏置）。

要点：
    - 内部包含 data 与 grad 两个属性
    - 实现基础的矩阵乘法、逐元素加法、转置等数学运算

设计考虑（RNN 复用）：
    Tensor 只做"数值 + 梯度容器"，不做自动微分。
    CNN 的四维卷积核 [out_c, in_c, kh, kw] 与 RNN 的二维权重矩阵
    [hidden, features] 都能用同一个 Tensor 承载；层内部直接用
    ndarray 计算保证效率，Tensor 负责统一的参数/梯度管理。
"""

import numpy as np


class Tensor:
    """最小张量：data 保存数值，grad 保存反向传播累加的梯度。"""

    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None

    # ---------- 基础属性 ----------
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def zero_grad(self):
        """梯度清零（每个 batch 训练前调用）"""
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        else:
            self.grad[...] = 0.0

    def accumulate_grad(self, g):
        """反向传播时累加梯度。

        来源：guide.md『二、3. RNN 的 BPTT：权重在时间步上共享，
        W_hh 的梯度是所有时间步梯度的累加』。
        梯度形状与参数不一致时（如 bias 因广播被放大），沿广播方向求和回缩。
        """
        if not self.requires_grad:
            return
        g = np.asarray(g, dtype=np.float64)
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        if g.shape != self.data.shape:
            g = _sum_to_shape(g, self.data.shape)
        self.grad += g

    # ---------- 基础运算 ----------
    def matmul(self, other):
        """矩阵乘法 X @ W —— PPT 第22页 z = w^T x + b / 第23页 z[1] = W[1]x + b[1] 的核心运算；RNN 递推公式 h_t = W_xh·x_t + W_hh·h_{t-1} + b 复用"""
        other_data = other.data if isinstance(other, Tensor) else np.asarray(other)
        return Tensor(np.matmul(self.data, other_data))

    def add(self, other):
        """逐元素加法 X + b（含广播）"""
        other_data = other.data if isinstance(other, Tensor) else np.asarray(other)
        return Tensor(self.data + other_data)

    def transpose(self, *axes):
        """转置（卷积 im2col、RNN 按时间步切分时使用）"""
        return Tensor(np.transpose(self.data, axes))

    def reshape(self, *shape):
        return Tensor(self.data.reshape(shape))

    # ---------- 便捷运算符 ----------
    def __add__(self, other):
        return self.add(other)

    def __matmul__(self, other):
        return self.matmul(other)

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"


def _sum_to_shape(g, shape):
    """将梯度 g 沿广播方向求和，回缩到参数形状（处理 bias 广播）"""
    while g.ndim > len(shape):            # 去掉多余的前导维度
        g = g.sum(axis=0)
    for i, dim in enumerate(shape):        # 对被广播的维度求和
        if dim == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g
