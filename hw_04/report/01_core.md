# 实验报告（一）：core 层 —— 统一基础组件

> 依据：`guide.md`『统一架构设计』 + 《第四章 神经网络》PPT（标注页码来源）
> 代码位置：`hw_04/core/`，全部纯 NumPy 实现，不依赖任何深度学习框架

## 1. 定位

core 层是整个项目的**公共底座**：把与"网络结构无关"的部分（张量、层接口、激活函数、损失函数、优化器）抽成独立组件，CNN（第一轮猫狗分类）与 RNN（第二轮文本翻译）**直接复用**，差异只体现在 layers/models 的内部实现上。

```
core/                    统一底座（本轮实验对象）
├── __init__.py          包导出（10 个公开类/函数）
├── tensor.py            张量类
├── base_layer.py        层抽象基类
├── activations.py       激活函数
├── losses.py            损失函数
└── optimizers.py        优化器 + 梯度裁剪
```

## 2. 各模块功能

### 2.1 tensor.py —— Tensor 张量类

| 项 | 说明 |
|---|---|
| 功能 | 所有层计算的基石：`data` 保存数值、`grad` 保存梯度 |
| 核心方法 | `matmul / add / transpose / reshape`（PPT 第22页 z = w^T x + b、第23页向量化矩阵运算） |
| 关键设计 | `accumulate_grad()`：反向传播梯度**累加**，形状不一致时沿广播方向求和回缩（`_sum_to_shape` 处理 bias 广播） |
| 复用考虑 | 只做"数值 + 梯度容器"，**不做自动微分**——CNN 的四维卷积核 [out_c,in_c,kh,kw] 与 RNN 的二维权重 [hidden,features] 用同一 Tensor 承载 |

**实际使用情况（如实说明）**：Tensor 为 guide.md『统一的张量操作底层』的架构预留件，已通过单元测试；但本项目采用**手写反向传播**路线——梯度由各层 `backward()` 显式写入 `params/grads` 双字典，无需计算图，因此 layers/models/trains 的实际数据流全部使用裸 `numpy.ndarray`（少一层对象包装，计算更直接）。若升级为自动微分（PyTorch 路线：运算自动记录计算图、Tensor 自带 `.grad`），此底座为现成起点。

### 2.2 base_layer.py —— BaseLayer 抽象基类

| 项 | 说明 |
|---|---|
| 功能 | 统一层接口：`forward(x)` / `backward(dout)` 两个抽象方法（PPT 第21-22页 BP 算法：正向传播 + 误差反向传播） |
| 参数管理 | `self.params` / `self.grads` 两个字典（名字 → ndarray），`init_param()` 注册参数时自动分配同形状梯度空间 |
| 统一更新 | `update_params(lr)`：w := w − lr·dw（PPT 第22页更新规则） |
| 设计意义 | 参数放字典后，**优化器无需知道层类型**，遍历字典即可统一更新——这是 CNN/RNN 共用同一套训练循环的关键 |

### 2.3 activations.py —— 激活函数（PPT 第16页清单：4 个）

| 类 | 公式 | 导数 | PPT 来源 |
|---|---|---|---|
| `Sigmoid` | g(z) = 1/(1+e^−z) | a(1−a) | 第16页清单、第17页曲线、第7页神经元模型 |
| `Tanh` | (e^z−e^−z)/(e^z+e^−z) | 1−a² | 第16页、第18页 |
| `ReLU` | max(0, z) | z>0 时 1，否则 0 | 第16页、第19页 |
| `LeakyReLU` | max(0,z)+α·min(0,z) | z>0 时 1，否则 α | 第16页、第20页 |

要点：激活层**无可学习参数**，backward 只做逐元素乘导数；Sigmoid 采用数值稳定写法（正负区间分段）防溢出。

### 2.4 losses.py —— 损失函数

| 类 | 公式/要点 | 来源 |
|---|---|---|
| `MSELoss` | L = mean((pred−target)²)，回归任务 | guide.md 指定组件 |
| `BinaryCrossEntropyLoss` | L = −(y log a + (1−y)log(1−a)) | PPT 第22页（二分类交叉熵） |
| `CrossEntropyLoss` | **内部含 Softmax**，输入直接是 logits；数值稳定（减最大值再 exp）；反向 dL/dz = (softmax(z)−onehot(y))/batch | guide.md『调整二』+ PPT 第22页推广、第26页批量平均 |

CNN 猫狗分类与 RNN 翻译均使用 `CrossEntropyLoss`（第26页 E(W,b) = (1/m)ΣL 的 batch 平均形式）。

### 2.5 optimizers.py —— 优化器与梯度裁剪

| 项 | 公式/功能 | 来源 |
|---|---|---|
| `SGD` | w := w − lr·dw | PPT 第22页更新规则、第27页按 batch 更新（SGD） |
| `Adam` | 一阶/二阶矩自适应学习率 + 偏差修正 | guide.md 指定组件（PPT 未涉及，对 BPTT 稀疏梯度更稳） |
| `clip_grad_norm(layers, max_norm)` | 全局梯度 L2 范数裁剪：超阈值时按比例缩放全部梯度 | guide.md『BPTT 连乘效应引发梯度爆炸的标准对策』 |

两个优化器构造时接收"层列表"，`step()` 遍历每层 `params/grads` 字典统一更新——与 BaseLayer 的字典设计配套。

## 3. 模块协作：统一训练循环

core 层组合出 guide.md『一、3』的统一训练循环，CNN/RNN 训练脚本完全同构：

```
for epoch:                       # PPT 第26页：批量训练
    for batch:
        logits = model.forward(x)          # BaseLayer.forward
        loss   = loss_fn(logits, y)        # losses.py
        opt.zero_grad()
        model.backward(loss_fn.backward()) # BaseLayer.backward（梯度写入各层 grads）
        clip_grad_norm(layers, 5.0)        # RNN 用（BPTT 爆炸对策）
        opt.step()                         # optimizers.py（遍历字典更新）
```

## 4. 验证

core 层单元测试 **10/10 通过**（数值梯度校验 forward/backward、各损失/优化器与解析解对照），测试脚本随各层开发同步编写运行。

## 5. 小结

core 层回答了 guide.md 的核心问题——**"CNN 和 RNN 如何复用代码"**：接口统一（BaseLayer）、参数管理统一（params/grads 字典）、更新规则统一（优化器遍历字典）。后续 CNN 的 Conv2D/MaxPool2D/FullConnect 与 RNN 的 VanillaRNN/LSTMCell 都只需继承 BaseLayer、实现自己的 forward/backward，即可无缝接入同一套训练循环。
