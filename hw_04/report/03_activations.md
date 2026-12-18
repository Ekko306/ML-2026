# 实验报告（三）：激活函数的实现与选用

> 代码位置：`core/activations.py`（4 个激活函数类）；使用处：`models/simple_cnn.py`（ReLU）、`layers/rnn_layers.py`（tanh 内联）
> 依据：PPT 第16页激励函数清单、第7/17/18/19/20页各函数公式曲线、第22页反向传播链式法则

## 1. 实现模式

每个激活函数都是**继承 `BaseLayer` 的独立类**，只实现 `forward(x) / backward(dout)` 两个方法，作为一层插入网络的层数组（如 SimpleCNN 的 `self.layers`）。三个共同设计点：

| 设计点 | 说明 |
|---|---|
| 无可学习参数 | 不调用 `init_param()`，`params` 字典为空 → 优化器遍历字典时自动跳过，`update_params` 空转，无需特殊处理 |
| forward 缓存中间量 | backward 只需"乘本层导数"，而导数可用前向缓存的中间量直接表达，不必重算 z |
| backward = dout × 导数 | 逐元素相乘后原样返回传给下游——即 PPT 第22页链式法则链上的局部导数项 |

## 2. 四个激活函数的实现（PPT 第16页清单）

### 2.1 Sigmoid（第17页公式曲线；第7页神经元模型 f）

```
forward:  out = np.where(x >= 0, 1/(1+e^-x), e^x/(1+e^x))   # 缓存 out
backward: dout * out * (1 - out)                            # 导数 a(1-a)
```

数值稳定处理：正区间用 `1/(1+e^-z)`、负区间等价变形为 `e^z/(1+e^z)`，配合 `clip` 截断，避免 z 很大/很小时 `exp` 溢出。导数直接由缓存的输出 `a` 表达为 `a(1-a)`。

### 2.2 Tanh（第18页公式与导数 1−g²）

```
forward:  out = np.tanh(x)                                  # 缓存 out
backward: dout * (1 - out**2)                               # 导数 1-a²
```

### 2.3 ReLU（第19页曲线）

```
forward:  mask = x > 0        out = x * mask                # 缓存 mask
backward: dout * mask                                       # 正区 1 / 负区 0
```

布尔 mask 一举两得：前向既是输出选择器，反向就是导数本身。

### 2.4 LeakyReLU（第20页公式，z≤0 时导数为 α）

```
forward:  mask = x > 0        out = np.where(mask, x, alpha * x)
backward: dout * np.where(mask, 1.0, alpha)                 # 正区 1 / 负区 α
```

`alpha=0.01`：负区不归零，保留小斜坡，避免"死 ReLU"（神经元永不激活、梯度恒 0）。

## 3. 课件页码对照

| 页码 | 内容 |
|---|---|
| 第16页 | 激励函数清单（4 个）：sigmoid、tanh、ReLU、Leaky ReLU —— 本模块定义 4 个的来源 |
| 第7页 | 神经元模型 z=wᵀx+b 后接 f（sigmoid） |
| 第17页 | sigmoid 公式与曲线（分段稳定写法的数学依据） |
| 第18页 | tanh 公式与导数 1−g² |
| 第19页 | ReLU 曲线 |
| 第20页 | Leaky ReLU 公式（z≤0 时导数为 α） |
| 第22页 | 反向传播链式法则 —— backward"乘导数"的依据 |

## 4. 定义 4 个、实际运行用 2 个

实际参与训练的只有 **ReLU 与 tanh**（tanh 还不是以类的形式）：

| 类 | 实际使用情况 |
|---|---|
| **ReLU** | ✅ CNN 全部 4 处非线性（`models/simple_cnn.py` L75/78/83/85）：Conv1 后、Conv2 后、FC 2704→120 后、FC 120→84 后。选它（第19页）的原因：正区梯度恒为 1、缓解梯度消失、计算最简单；且 Conv2D 权重初始化用 He 缩放专门适配 ReLU 网络 |
| **Tanh** | ✅ RNN 递推非线性，但**以内联形式**：VanillaRNN 的 `h_t = np.tanh(x@W_xh + h@W_hh + b)`（PPT 第51页 a<t> = g(W_ax·x<t> + W_aa·a<t-1> + b_a) 中的 g），BPTT 反向内联 `1−h²` 导数（第18页）。guide.md『组合RNNCell, Tanh』中的激活在 VanillaRNN 内部实现——因门控/递推需逐时间步内联计算，不必拆成独立层；**core.Tanh 类本身未被模型实例化** |
| **Sigmoid** | ❌ core.Sigmoid 类未被任何模型使用。其数学以模块内函数 `_sigmoid` 形式存在于 `layers/rnn_layers.py`，仅供 LSTMCell 门控使用——而最简化 seq2seq 用的是 VanillaRNN，LSTMCell 为备用组件（经单元测试验证） |
| **LeakyReLU** | ❌ 仅定义 + 导出 + 单测覆盖，无模型使用——完整落实第16页清单的备选项 |

## 5. 讨论：为什么定义 4 个只用 2 个

1. **忠实实现课件清单**：PPT 第16页列出的 4 个激励函数全部实现并经单元测试验证（数值梯度校验），保证实现的完整性与正确性。
2. **统一架构的备选意义**：guide.md 要求激活函数封装为独立类、供 CNN/RNN 复用。激活的选择只是结构决策——换激活只需在层数组里改一个类名（`ReLU()` → `LeakyReLU()` 一行），不动任何训练逻辑。
3. **两轮任务的自然选择**：CNN 特征提取用 ReLU（稀疏激活、梯度不衰减）；RNN 隐状态递推用 tanh（输出有界 (−1,1)，防止隐藏状态幅值随时间步发散，是第51页递推公式 g 的标准取法）。

## 6. 小结

激活函数以"独立类 + 缓存中间量 + backward 乘导数"的统一模式实现，共 4 个（对应第16页清单）；实际训练中 CNN 全程使用 ReLU（4 处）、RNN 递推使用内联 tanh，Sigmoid 与 LeakyReLU 作为经过验证的备选组件待换用——体现了 core 层"封装一次、随取随用"的设计目标。
