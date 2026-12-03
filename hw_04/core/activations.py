"""激活函数层：独立于网络结构的数学操作，CNN 与 RNN 直接复用。

来源：guide.md『一、2. 统一的激活函数与损失函数…可以被封装为独立的类，在CNN和RNN中复用』。

PPT 第16页 激励函数清单（4 个）：sigmoid、tanh、ReLU、Leaky ReLU
各函数的公式与曲线图所在页：
    sigmoid:    第17页（神经元模型中 sigmoid 公式另见第7页）
    tanh:       第18页
    ReLU:       第19页
    Leaky ReLU: 第20页

导数（PPT 第18/20页 + 第22页反向传播链式求导要用）：
    sigmoid:  g(z) = 1/(1+e^-z)，       g'(z) = a(1-a)
    tanh:     g(z) = (e^z - e^-z)/(e^z + e^-z)，g'(z) = 1 - a^2
    ReLU:     g(z) = max(0, z)，        g'(z) = 1 if z>0 else 0
    LeakyReLU: g(z) = max(0,z) + alpha*min(0,z)，g'(z) = 1 if z>0 else alpha

激活层无可学习参数，backward 只做逐元素乘导数。
"""

import numpy as np

from .base_layer import BaseLayer


class Sigmoid(BaseLayer):
    """Sigmoid: g(z) = 1/(1+e^-z) —— 来源：PPT 第16页(清单)、第17页(曲线)、第7页(神经元模型 f)"""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        # 数值稳定写法：z>=0 用 1/(1+e^-z)；z<0 用 e^z/(1+e^z)
        self.out = np.where(
            x >= 0,
            1.0 / (1.0 + np.exp(-np.clip(x, -500, None))),
            np.exp(np.clip(x, None, 500)) / (1.0 + np.exp(np.clip(x, None, 500))),
        )
        return self.out

    def backward(self, dout):
        return dout * self.out * (1.0 - self.out)


class Tanh(BaseLayer):
    """tanh: g(z) = (e^z-e^-z)/(e^z+e^-z) —— 来源：PPT 第16页(清单)、第18页(公式与导数 1-g^2)"""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.out = np.tanh(x)
        return self.out

    def backward(self, dout):
        return dout * (1.0 - self.out ** 2)


class ReLU(BaseLayer):
    """ReLU: g(z) = max(0, z) —— 来源：PPT 第16页(清单)、第19页(曲线)"""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mask = x > 0                # 缓存正区间位置
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class LeakyReLU(BaseLayer):
    """Leaky ReLU: g(z) = max(0,z) + alpha*min(0,z) —— 来源：PPT 第16页(清单)、第20页(导数 z<=0 时为 alpha)"""

    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mask = x > 0
        return np.where(self.mask, x, self.alpha * x)

    def backward(self, dout):
        return dout * np.where(self.mask, 1.0, self.alpha)
