"""CNN 差异化网络层：空间滑动与梯度实现（Conv2D / MaxPool2D / Flatten / FullConnect）。

来源：guide.md『二、区分差异的地方（核心实现层）』：
    - 权重设计：多维卷积核 [out_channels, in_channels, kernel_h, kernel_w]
    - 参数共享：同一卷积核在输入特征图的空间维度 (H, W) 上滑动，参数与输入尺寸无关
    - 前向：局部感受野的互相关运算（本质是稀疏矩阵乘法）
    - 数据流：输入 [B, C_in, H, W] -> 卷积核滑动 -> 输出 [B, C_out, H', W']
    - 反向：梯度沿空间维度流动，同一层内并行计算，无长程依赖问题
    - FullConnect：guide.md『simple_cnn 组装示例』中与 Conv2D/ReLU/Flatten 搭配使用

PPT 依据（CNN 章节，PDF 第30-48页）：
    - 第30页 CNN 三大组件：卷积层（卷积滤波器提取特征）、采样层/池化层
      （基于局部相关性原理进行亚采样，减少数据量的同时保留有用信息）、
      全连接层（每个神经元全互连接上一层，本质就是传统的神经网络，
      完成识别任务）
    - 第31-39页 卷积层特征提取系列图示（卷积核滑动窗口计算特征图）
    - 第40页 选用卷积的原因：局部感知 / 参数共享 / 多核；多层卷积层数越高
      提取到的特征越全局化
    - 第41-43页 卷积运算图示（滑动窗口对应元素相乘求和）
    - 第44页 通常使用多层卷积层来得到更深层次的特征图
    - 第45-46页 池化层：压缩特征图、简化网络计算复杂度、提取主要特征
    - 第47-48页 LeNet-5 结构图（供第三步 models/simple_cnn.py 组装参考）
"""

import numpy as np

from core.base_layer import BaseLayer


# ============================================================
# Conv2D 的两个辅助函数：im2col / col2im
# guide.md：互相关『本质是稀疏矩阵乘法』—— 把每个感受野展平成矩阵的一行，
# 卷积运算就变成了普通矩阵乘法，forward/backward 均基于此实现。
# ============================================================
def _im2col(x, kh, kw, stride, pad):
    """[B, C, H, W] -> [B*oh*ow, C*kh*kw]。

    每行是输出一个位置所需感受野（含所有输入通道）的展平，
    行顺序为 b*oh*ow + y*ow + x（batch、空间位置依次展开）。
    """
    B, C, H, W = x.shape
    oh = (H + 2 * pad - kh) // stride + 1
    ow = (W + 2 * pad - kw) // stride + 1
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((B, oh, ow, C, kh, kw))
    for y in range(oh):                      # 卷积核在空间维度上滑动（PPT 第41页图示）
        for xx in range(ow):
            cols[:, y, xx] = x[:, :,
                               y * stride:y * stride + kh,
                               xx * stride:xx * stride + kw]
    return cols.reshape(B * oh * ow, -1)


def _col2im(dcols, x_shape, kh, kw, stride, pad):
    """im2col 的逆操作（散射累加）：[B*oh*ow, C*kh*kw] -> [B, C, H, W]。

    重叠的感受野梯度用 += 累加；最后裁掉 padding 区域（其梯度丢弃）。
    """
    B, C, H, W = x_shape
    oh = (H + 2 * pad - kh) // stride + 1
    ow = (W + 2 * pad - kw) // stride + 1
    dcols = dcols.reshape(B, oh, ow, C, kh, kw)
    img = np.zeros((B, C, H + 2 * pad, W + 2 * pad))
    for y in range(oh):
        for xx in range(ow):
            img[:, :,
                y * stride:y * stride + kh,
                xx * stride:xx * stride + kw] += dcols[:, y, xx]
    if pad > 0:
        img = img[:, :, pad:pad + H, pad:pad + W]
    return img


class Conv2D(BaseLayer):
    """二维卷积层（互相关实现，与 PPT 第41-43页滑动求和图示一致）。

    PPT 第30页：每个特征映射通过一种卷积滤波器提取输入的一种特征
              （多核 -> 输出多个特征映射）。
    PPT 第40页选用卷积的三原因在本类的体现：
        局部感知 —— 卷积核 (kh, kw) 一般远小于输入图像 (H, W)；
        参数共享 —— 卷积核在 (H, W) 上滑动，参数量与输入尺寸无关
                    （im2col 中同一个 W_mat 与所有感受野行相乘）；
        多核     —— out_channels 个卷积核并行提取多种特征。
    guide.md：权重形状 [out_channels, in_channels, kernel_h, kernel_w]。
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding

        # 初始化为不同的小随机数（PPT 第27页），He 缩放适配 ReLU 网络
        fan_in = in_channels * self.kh * self.kw
        W = (np.random.randn(out_channels, in_channels, self.kh, self.kw)
             * np.sqrt(2.0 / fan_in))
        self.init_param("W", W)
        self.init_param("b", np.zeros(out_channels))

    def forward(self, x):
        """前向：感受野展平矩阵 @ 卷积核展平矩阵（guide.md『本质是稀疏矩阵乘法』）。

        输出尺寸公式：oh = (H + 2*pad - kh)//stride + 1（ow 同理）。
        """
        x = np.asarray(x, dtype=np.float64)
        self.x_shape = x.shape
        B, C, H, W = x.shape
        s, p = self.stride, self.padding
        self.oh = (H + 2 * p - self.kh) // s + 1
        self.ow = (W + 2 * p - self.kw) // s + 1

        self.cols = _im2col(x, self.kh, self.kw, s, p)       # 缓存供 backward 用
        W_mat = self.params["W"].reshape(self.out_channels, -1)
        out = self.cols @ W_mat.T + self.params["b"]          # [B*oh*ow, C_out]
        # 还原为 [B, C_out, oh, ow]
        return (out.reshape(B, self.oh, self.ow, self.out_channels)
                   .transpose(0, 3, 1, 2))

    def backward(self, dout):
        """反向（guide.md：梯度沿空间维度流动，同层并行计算）。

        dW = dout^T @ cols —— PPT 第22页 dW = dL/dz * x 的批量矩阵形式
        db = dout 沿样本求和 —— PPT 第22页 db = dL/dz
        dx = col2im(dout @ W) —— guide.md『与卷积核本身进行卷积得到输入的梯度』
        """
        dout = np.asarray(dout, dtype=np.float64)
        # [B, C_out, oh, ow] -> [B*oh*ow, C_out]（与 im2col 行顺序一致）
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)

        self.grads["W"] += (dout_flat.T @ self.cols).reshape(self.params["W"].shape)
        self.grads["b"] += dout_flat.sum(axis=0)

        dcols = dout_flat @ self.params["W"].reshape(self.out_channels, -1)
        return _col2im(dcols, self.x_shape, self.kh, self.kw,
                       self.stride, self.padding)


class MaxPool2D(BaseLayer):
    """最大池化层（亚采样）。

    PPT 第30页：采样层基于局部相关性原理进行亚采样，
              减少数据量的同时保留有用信息。
    PPT 第45页：对输入的特征图进行压缩，一方面使特征图变小、简化网络
              计算复杂度；一方面进行特征压缩、提取主要特征。
    PPT 第46页：MaxPool 图示（每个窗口取最大值）。

    无可学习参数；backward 时梯度只回传给每个窗口的最大值位置。
    """

    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        # stride 缺省等于 kernel_size（典型 2x2/stride2，无重叠，guide.md 示例）
        self.stride = stride if stride is not None else self.kh

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.x_shape = x.shape
        B, C, H, W = x.shape
        kh, kw, s = self.kh, self.kw, self.stride
        oh, ow = (H - kh) // s + 1, (W - kw) // s + 1

        windows = np.empty((B, C, oh, ow, kh * kw))
        for y in range(oh):
            for xx in range(ow):
                windows[:, :, y, xx] = x[:, :,
                                         y * s:y * s + kh,
                                         xx * s:xx * s + kw].reshape(B, C, -1)
        self.argmax = windows.argmax(axis=-1)        # 缓存最大值位置 [B, C, oh, ow]
        return windows.max(axis=-1)

    def backward(self, dout):
        dout = np.asarray(dout, dtype=np.float64)
        B, C, H, W = self.x_shape
        kh, kw, s = self.kh, self.kw, self.stride
        oh, ow = dout.shape[2], dout.shape[3]

        # 梯度只放到前向记录的最大值位置
        dwin = np.zeros((B, C, oh, ow, kh * kw))
        np.put_along_axis(dwin, self.argmax[..., None],
                          dout[..., None], axis=-1)
        # 散射回输入（窗口有重叠时 += 累加）
        dx = np.zeros((B, C, H, W))
        for y in range(oh):
            for xx in range(ow):
                dx[:, :, y * s:y * s + kh,
                   xx * s:xx * s + kw] += dwin[:, :, y, xx].reshape(B, C, kh, kw)
        return dx


class Flatten(BaseLayer):
    """展平层：[B, C, H, W] -> [B, C*H*W]。

    衔接 PPT 第30页的卷积/采样部分与全连接部分（LeNet-5 第47-48页中
    池化输出接入全连接层前的维度转换）；guide.md 层数组示例中的 Flatten。
    """

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return np.asarray(dout).reshape(self.x_shape)


class FullConnect(BaseLayer):
    """全连接层：每个神经元全互连接到上一层每个神经元。

    PPT 第30页：全连接层本质就是传统的神经网络，通过连接层和输出层
              的连接完成识别任务。
    前向数学：PPT 第22页 z = w^T x + b（单样本）、第23页向量化
              z[1] = W[1]x + b[1]、第26页批量 Z = XW + b。
    反向数学：PPT 第22页 dW = dL/dz * x、db = dL/dz（批量为沿样本求和）。
    guide.md：simple_cnn 组装示例 FullConnect(input_dim, output_dim)。
    """

    def __init__(self, input_dim, output_dim):
        super().__init__()
        # 初始化为不同的小随机数（PPT 第27页），He 缩放适配 ReLU 网络
        W = (np.random.randn(input_dim, output_dim)
             * np.sqrt(2.0 / input_dim))
        self.init_param("W", W)
        self.init_param("b", np.zeros(output_dim))

    def forward(self, x):
        """批量前向：X @ W + b（PPT 第26页 Z = XW + b 的矩阵形式）"""
        self.x = np.asarray(x, dtype=np.float64)
        return self.x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        dout = np.asarray(dout, dtype=np.float64)
        self.grads["W"] += self.x.T @ dout            # dW = x^T @ dL/dz（PPT 第22页）
        self.grads["b"] += dout.sum(axis=0)           # db = dL/dz 沿样本求和
        return dout @ self.params["W"].T              # dL/dx = dL/dz @ W^T（链式法则）
