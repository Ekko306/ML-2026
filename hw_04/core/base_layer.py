"""抽象基类 BaseLayer：统一层接口。

来源：guide.md『一、1. 统一的层接口（Layer Interface）』。

PPT 第21页 BP 算法过程：由信号的正向传播与误差反向传播两个过程组成；
PPT 第22页 BP 算法公式：
    前向:  z = W^T x + b,  a = g(z)      （本层 forward 内完成）
    反向:  dL/dz = dL/da * g'(z)         （链式法则，backward 内完成）
    更新:  w := w - alpha * dw            （update_params 内完成）

RNN 复用设计：
    参数统一放在 self.params 字典（名字 -> ndarray）：
        全连接层:  {"W": ..., "b": ...}
        RNNCell:   {"W_xh": ..., "W_hh": ..., "b_h": ...}
    梯度统一放在 self.grads（与 params 同 key，backward 中累加写入）。
    这样 SGD/Adam 等优化器无需关心层类型，遍历字典即可统一更新，
    CNN 与 RNN 的差异只体现在 forward/backward 的内部实现上。
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseLayer(ABC):

    def __init__(self):
        self.params = {}   # 可学习参数：名字 -> ndarray
        self.grads = {}    # 对应梯度：名字 -> ndarray
        self.training = True

    # ---------- 必须由子类实现的两个方法 ----------
    @abstractmethod
    def forward(self, x):
        """前向传播：计算输出并缓存中间状态。

        来源：guide.md『forward(input): 接收输入，返回输出，并缓存中间状态』；
        PPT 第21页『输入样本从输入层传入，经过各隐层逐层处理后传向输出层』；
        PPT 第24页图示：反向计算 dW[2]/db[2] 时需复用正向的 a[1]、z[1]，故必须缓存。
        """

    @abstractmethod
    def backward(self, dout):
        """反向传播：返回下游梯度 dL/dx；参数梯度累加写入 self.grads。

        来源：guide.md『backward(grad_output): 接收上游梯度，计算本层参数的梯度和下游梯度』；
        PPT 第21页『误差反向传播…将误差分摊给各层的所有单元，从而获得各层的误差信号，
        此误差信号即作为修正单元权值的依据』；
        PPT 第22页链式法则 dL/dz = dL/da * da/dz，dW = dL/dz * x，db = dL/dz。
        """

    # ---------- 统一的参数管理 ----------
    def init_param(self, name, value):
        """注册一个可学习参数，并分配同形状的梯度空间"""
        value = np.asarray(value, dtype=np.float64)
        self.params[name] = value
        self.grads[name] = np.zeros_like(value)
        return value

    def update_params(self, learning_rate):
        """用梯度更新权重：w := w - lr * dw（PPT 第22页更新规则）"""
        for name in self.params:
            self.params[name] -= learning_rate * self.grads[name]

    def zero_grad(self):
        """所有参数梯度清零（每个 batch 开始前调用）"""
        for name in self.params:
            self.grads[name][...] = 0.0

    def train(self):
        self.training = True

    def eval(self):
        self.training = False
