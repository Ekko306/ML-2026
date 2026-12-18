# 实验报告（五）：卷积层与池化层 —— 课件依据、设计与实现

> 代码位置：`layers/cnn_layers.py`（Conv2D / MaxPool2D / Flatten / FullConnect）；组装见 `models/simple_cnn.py`
> 依据：PPT 第30-48页 CNN 章节；guide.md『二、区分差异的地方（核心实现层）』
> （各层 backward 的数学原理与手算例子见报告四第 4 节，本报告聚焦课件依据与工程实现）

## 1. 课件依据

### 1.1 CNN 三大组件（第30页）→ 四个类

| 课件定义（第30页） | 本项目对应类 | 一句话职责 |
|---|---|---|
| 卷积层：通过卷积滤波器提取输入的一种特征 | `Conv2D` | 滑动窗口加权求和，输出特征图 |
| 采样层/池化层：基于局部相关性原理进行亚采样，减少数据量的同时保留有用信息 | `MaxPool2D` | 窗口内取最大值压缩特征图 |
| 全连接层：每个神经元全互连上一层，本质就是传统的神经网络，完成识别任务 | `FullConnect` | `Z = XW + b`（第22/23/26页公式） |
| （第47-48页 LeNet-5 中池化输出接入全连接前的维度转换） | `Flatten` | `[B,C,H,W] → [B,C·H·W]` |

### 1.2 为什么用卷积（第40页）——三条理由在代码中的落点

| 课件理由 | 代码落点 | 实测数据（见第 5 节） |
|---|---|---|
| **局部感知**：每个神经元只看局部小窗口，而非整图 | 卷积核 5×5 ≪ 输入 64×64；im2col 每行仅展平一个 75 维感受野 | Conv1 每个输出位置只连 5×5×3=75 个输入 |
| **参数共享**：同一卷积核在全部空间位置滑动复用 | 权重 `[out_c,in_c,kh,kw]` 与输入尺寸无关；forward 中同一个 `W_mat` 乘所有感受野行 | Conv1+Conv2 仅 2872 参数；不用卷积需 147 万（513 倍） |
| **多核**：多个滤波器并行提取多种特征 | `out_channels` 个核 → 输出多通道特征图（6 通道、16 通道） | 6+16 个滤波器 |
| 多层卷积特征更全局化（第40页、第44页） | 两级"卷积→池化"：第一层看 5×5 邻域，第二层（池化后）等效感受野已扩大 | 见 5.1 感受野推演 |

### 1.3 卷积运算怎么算（第41-43页）→ 互相关实现

课件图示：卷积核在输入上**滑动**，每个位置取感受野与核**对应元素相乘再求和**得到输出。代码实现的是同一运算（深度学习惯例：不翻转核的互相关版本，数值上与图示一致）：

```
out[o, y, x] = Σ_{c,u,v} W[o,c,u,v] · x[c, y·s+u, x·s+v] + b[o]     （第41-43页滑动求和）
输出尺寸：oh = (H + 2p − k) // s + 1                                  （卷积输出公式）
```

### 1.4 池化层（第45-46页）

- 第45页：对特征图**压缩**——使特征图变小、简化计算复杂度；特征压缩、提取主要特征；
- 第46页：MaxPool 图示——每个 2×2 窗口取最大值；
- 代码选 MaxPool：2×2 窗口、stride=2（与第47-48页 LeNet-5 的采样层一致），**无可学习参数**——亚采样是固定运算而非学习运算。

### 1.5 结构蓝本（第47-48页 LeNet-5）

通道数与核尺寸全部沿用课件结构：6/16 通道、5×5 卷积核、2×2 池化、全连接 120-84-输出。与课件的两处差异及理由见报告六（模型组装）：输入 3 通道彩色（guide.md 调整三）、输出 2 类（调整一）。

## 2. Conv2D：设计与实现

### 2.1 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 权重形状 | `[out_c, in_c, kh, kw]` | guide.md 指定；多核（第40页）→ out_c 个滤波器 |
| 卷积实现方式 | **互相关 + im2col 矩阵乘** | guide.md『互相关本质是稀疏矩阵乘法』；六重循环改两级矩阵乘，向量化提速（第23页向量化思想的空间版） |
| 参数初始化 | He 缩放 `√(2/fan_in)` 的小随机数 | 第27页"不同的小随机数"；fan_in=in_c·kh·kw 适配 ReLU |
| stride / padding | 参数化（默认 stride=1, padding=0） | 输出尺寸公式 oh=(H+2p−k)//s+1；本实验无 padding（LeNet 原版） |
| forward 缓存 | `self.cols`、`self.x_shape` | 第24页：反向需复用正向中间量（报告四 4.1） |

### 2.2 forward：感受野展平 → 矩阵乘

```python
def _im2col(x, kh, kw, stride, pad):
    """[B,C,H,W] -> [B*oh*ow, C*kh*kw]：每个输出位置的感受野展平成一行"""
    for y in range(oh):                     # 卷积核在空间维度上滑动（第41页图示）
        for xx in range(ow):
            cols[:, y, xx] = x[:, :, y*stride:y*stride+kh,
                               xx*stride:xx*stride+kw]
    return cols.reshape(B * oh * ow, -1)

def forward(self, x):
    self.cols = _im2col(x, self.kh, self.kw, s, p)      # 缓存供 backward（第24页）
    W_mat = self.params["W"].reshape(self.out_channels, -1)
    out = self.cols @ W_mat.T + self.params["b"]        # [B*oh*ow, C_out]
    return out.reshape(B, self.oh, self.ow, self.out_channels).transpose(0, 3, 1, 2)
```

一步矩阵乘完成全部 3600 个位置的滑动求和；**同一个 `W_mat` 与所有行相乘——这就是"参数共享"的字面实现**。

### 2.3 backward：三步全部矩阵化

```python
dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
self.grads["W"] += (dout_flat.T @ self.cols).reshape(self.params["W"].shape)  # dW
self.grads["b"] += dout_flat.sum(axis=0)                                      # db
dcols = dout_flat @ self.params["W"].reshape(self.out_channels, -1)           # dx 前半
return _col2im(dcols, self.x_shape, self.kh, self.kw, self.stride, self.padding)
```

与报告四 4.3 手算例子的逐项对应：`dW = doutᵀ@cols` 是"dW = dout × 感受野"对全部位置的批量求和；`_col2im` 散射累加——一个输入像素落在最多 25 个感受野（5×5 核），其梯度是各处回传值之和，这正是"参数共享"在反向的代价（`+=` 累加 + 每 batch `zero_grad()` 清零配套）。

## 3. MaxPool2D：设计与实现

### 3.1 forward：滑窗收集 + argmax 缓存

```python
windows = np.empty((B, C, oh, ow, kh * kw))
for y in range(oh):                          # 窗口滑动（第46页图示）
    for xx in range(ow):
        windows[:, :, y, xx] = x[:, :, y*s:y*s+kh, xx*s:xx*s+kw].reshape(B, C, -1)
self.argmax = windows.argmax(axis=-1)        # 缓存最大值位置（第24页缓存思想）
return windows.max(axis=-1)                  # 每个窗口取最大（第46页 MaxPool）
```

### 3.2 backward：梯度只回传给最大值位置

Max 不可导（取最大是选择运算），可微化方案：**把上游梯度原封不动放在前向记录的最大值位置，其余位置梯度为 0**——这是第45页"提取主要特征"在反向的自然对应：只有"被选中的主要特征"参与梯度流。

```python
dwin = np.zeros((B, C, oh, ow, kh * kw))
np.put_along_axis(dwin, self.argmax[..., None], dout[..., None], axis=-1)  # 散射到 argmax
dx = np.zeros((B, C, H, W))
for y in range(oh):                          # 窗口有重叠时 += 累加（stride<kernel 时）
    for xx in range(ow):
        dx[:, :, y*s:y*s+kh, xx*s:xx*s+kw] += dwin[:, :, y, xx].reshape(B, C, kh, kw)
```

无参数 → `params` 为空字典，优化器自动跳过（报告三实现模式一节）。

## 4. Flatten 与 FullConnect：桥接层

- **Flatten**：卷积/采样段（空间数据 `[B,C,H,W]`）→ 全连接段（向量数据）的维度桥。forward 记录 `x_shape`，backward 一行 reshape 精确还原——实测 round-trip `backward(forward(x)) == x` 完全一致。
- **FullConnect**：第30页"本质就是传统的神经网络"——`Z = XW + b`（第26页批量矩阵形式）；backward 即第22页 dW/db 公式（手算全过程见报告四 5.1 的 Linear 精简版）。

## 5. 组装推演与参数量（实测）

### 5.1 前向形状链（脚本实测，输入 [2,3,64,64]）

| 层 | 输出形状 | 尺寸计算 | 感受野 |
|---|---|---|---|
| Conv2D(3→6, 5×5) | [2, 6, **60**, 60] | 64−5+1=60 | 每位置看输入 5×5 |
| ReLU → MaxPool(2×2) | [2, 6, **30**, 30] | 60/2=30 | 10×10 |
| Conv2D(6→16, 5×5) | [2, 16, **26**, 26] | 30−5+1=26 | 14×14 |
| ReLU → MaxPool(2×2) | [2, 16, **13**, 13] | 26/2=13 | 28×28 |
| Flatten | [2, **2704**] | 16×13×13 | — |
| FC(2704→120)→ReLU→FC(120→84)→ReLU→FC(84→2) | [2, 2] | logits（不加 Softmax） | 全图 |

第40页"层数越高特征越全局化"的量化体现：第二级输出的等效感受野 28×28 ≈ 输入的一半，已接近全局。

### 5.2 参数量统计（脚本实测）

| 层 | 参数 | 数量 |
|---|---|---|
| Conv1 (3→6, 5×5) | W[6,3,5,5]+b[6] | 450+6 = **456** |
| Conv2 (6→16, 5×5) | W[16,6,5,5]+b[16] | 2400+16 = **2416** |
| FC1 (2704→120) | W+b | 324 600 |
| FC2 (120→84) | W+b | 10 164 |
| FC3 (84→2) | W+b | 170 |
| **总计** | | **337 806**（卷积段仅占 0.85%） |

**反事实对比**：若不用卷积、把 3×64×64=12288 维展平直接接 120 个 FC 神经元，需 1 474 680 参数——是整个卷积段（2872）的 **513 倍**。这就是第40页"局部感知 + 参数共享"省参数的直接证据。

## 6. 验证（脚本实测）

**数值梯度检查**（中心差分，随机输入，固定上游梯度投影）：

| 层 | 检查项 | 最大误差 |
|---|---|---|
| Conv2D(3→4, 3×3, pad=1) | dW / db / dx | 5.2e-9 / 3.1e-9 / 3.8e-9 |
| MaxPool2D(2×2) | dx | 8.9e-10 |
| FullConnect(5→4) | dW / db / dx | 4.1e-10 / 1.4e-10 / 7.3e-10 |
| Flatten | round-trip 还原 | 精确一致 |

数值梯度（扰动求差）与手写 backward 解析式误差在 1e-9 量级（float64 舍入水平），证明各层反向公式正确实现——梯度检查是手写反向传播路线最关键的正确性防线。

## 7. 小结

卷积层与池化层完全按课件第30-48页设计：Conv2D 以 im2col 把第41-43页的滑动求和变成矩阵乘，forward 缓存感受野、backward 三步矩阵化；MaxPool2D 按第46页取窗口最大值、梯度只流向最大值位置；Flatten/FullConnect 完成从空间特征到识别输出的桥接。第40页三条理由（局部感知/参数共享/多核）均有实测数据支撑（513 倍参数差、多层感受野扩大）。全部反向公式经中心差分数值梯度检查验证（误差 ~1e-9）。
