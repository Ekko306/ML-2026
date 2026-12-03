"""SimpleCNN：LeNet-5 风格的猫狗二分类模型（继承 BaseLayer，组合层数组）。

组装方式来源：guide.md『simple_cnn怎么方便的搭建网络结构？用数组吗？』
    - 所有层按顺序放入列表 self.layers，像搭积木；
    - 前向传播：正序遍历（『极简的前向传播』只需一个 for 循环）；
    - 反向传播：逆序遍历（『优雅的反向传播』，对称于前向）；
    - 增删层（如 BatchNorm/Dropout）只需在列表中插一行，不动核心逻辑。

猫狗二分类的三处调整（guide.md 三条调整原文落实）：
    调整一（输出层大小）：FullConnect(84, num_classes=2) —— 猫/狗两类；
    调整二（损失函数）：  CrossEntropyLoss 内部已含 Softmax，
                         网络最后一层直接输出 logits，不加 Softmax；
    调整三（输入通道）：  彩色图 in_channels=3（RGB）。

PPT 依据：
    - 第30页 CNN 三大组件：卷积层（特征提取）、采样层/池化层（亚采样）、
      全连接层（传统神经网络完成识别）—— 本模型结构即按此三段组装；
    - 第40页 选用卷积的原因：局部感知、参数共享、多核；多层卷积层数越高
      提取到的特征越全局化（故用两层卷积）；
    - 第44页 通常使用多层卷积层来得到更深层次的特征图；
    - 第47-48页 LeNet-5 结构图：6/16 通道、5x5 卷积核、2x2 池化、
      全连接 120-84-输出 —— 本模型通道数与核尺寸与之保持一致；
    - 第14页 神经网络：input Layer / hidden Layer / output Layer
      （全连接段对应隐藏层+输出层）。

默认结构（输入 [B, 3, 64, 64] 彩色猫狗图）：
    Conv2D(3→6, 5x5) -> ReLU -> MaxPool(2x2)    64→60→30，第一层卷积提取局部特征
    Conv2D(6→16, 5x5) -> ReLU -> MaxPool(2x2)   30→26→13，第二层卷积特征更全局化
    Flatten                                      16*13*13 = 2704
    FullConnect(2704→120) -> ReLU
    FullConnect(120→84) -> ReLU
    FullConnect(84→2)                           猫狗二分类 logits
"""

import numpy as np

from core.base_layer import BaseLayer
from core.activations import ReLU
from layers.cnn_layers import Conv2D, MaxPool2D, Flatten, FullConnect


def _conv_out(size, k, stride=1, padding=0):
    """卷积输出尺寸：oh = (H + 2p - k)//s + 1"""
    return (size + 2 * padding - k) // stride + 1


def _pool_out(size, k=2, stride=2):
    """池化输出尺寸：oh = (H - k)//s + 1"""
    return (size - k) // stride + 1


class SimpleCNN(BaseLayer):
    """层数组组装的 LeNet-5 风格 CNN（guide.md：用数组搭建网络结构）。

    参数:
        num_classes: 分类数，猫狗二分类默认 2（guide.md 调整一）
        input_size:  输入图像边长（正方形），默认 64
        in_channels: 输入通道数，彩色图 3 / 灰度图 1（guide.md 调整三）
    Flatten 维度由两次卷积+池化自动推算，避免手算出错。
    """

    def __init__(self, num_classes=2, input_size=64, in_channels=3):
        super().__init__()
        # 自动推算卷积+池化后的空间尺寸 -> Flatten 维度
        s = _conv_out(input_size, 5)
        s = _pool_out(s)
        s = _conv_out(s, 5)
        s = _pool_out(s)
        flatten_dim = 16 * s * s

        # 层数组（guide.md：使用列表方便地搭建网络结构，像搭积木）
        self.layers = [
            # ---- 卷积段 + 采样段 x2（PPT 第30页组件一、二；第47-48页 LeNet-5）----
            Conv2D(in_channels, 6, kernel_size=5, stride=1, padding=0),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Conv2D(6, 16, kernel_size=5, stride=1, padding=0),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            # ---- 全连接段（PPT 第30页组件三；LeNet-5 的 120-84-输出）----
            Flatten(),
            FullConnect(flatten_dim, 120),
            ReLU(),
            FullConnect(120, 84),
            ReLU(),
            FullConnect(84, num_classes),   # 猫狗二分类 logits（guide.md 调整一）
        ]

    def forward(self, x):
        """前向：正序遍历层数组（guide.md『极简的前向传播』）。

        返回 logits [B, num_classes] —— 不加 Softmax（guide.md 调整二：
        交叉熵损失内部已含 Softmax）。
        """
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        """反向：逆序遍历层数组（guide.md『优雅的反向传播』，与前向对称）。

        与 guide.md 示例的差别：不在此区分层类型收集 (dW, db) 元组，
        各参数层在自身 backward 内把梯度写入自己的 grads 字典，
        供 core 的 SGD/Adam 统一遍历更新 —— backward 只返回下游梯度。
        """
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    # ---------- 参数管理：委托给各子层 ----------
    def parameters(self):
        """返回所有含可学习参数的子层（供 SGD/Adam 构造：SGD(model.parameters())）"""
        return [l for l in self.layers if l.params]

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def update_params(self, learning_rate):
        for layer in self.layers:
            layer.update_params(learning_rate)

    def train(self):
        self.training = True
        for layer in self.layers:
            layer.train()

    def eval(self):
        self.training = False
        for layer in self.layers:
            layer.eval()

    def predict(self, x):
        """分类结果 = logits 最大值的位置。

        guide.md：『通过计算哪个位置的置信度最大，就能得出最终的分类结果』。
        """
        return np.argmax(self.forward(x), axis=1)
