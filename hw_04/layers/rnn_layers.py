"""RNN 差异化网络层：时间步递推与 BPTT（VanillaRNN / LSTMCell）。

来源：guide.md『二、区分差异的地方（核心实现层）』RNN 部分：
    - 权重设计：二维矩阵 W_xh（输入到隐藏）、W_hh（隐藏到隐藏）
    - 参数共享：同一组权重矩阵在时间步（Time Steps）上共享，序列多长参数量恒定
    - 前向：状态递推 h_t = tanh(W_xh·x_t + W_hh·h_{t-1} + b)
            数据流 [B, Seq_Len, Features] -> 逐时间步读取 -> [B, Seq_Len, Hidden]
    - 有状态性：必须维护隐藏状态 h_t，当前步严格依赖上一步（串行计算）
    - 反向（BPTT）：梯度沿时间轴反传；权重在时间上共享 -> W_hh 梯度是
      所有时间步梯度的累加；连乘效应易引发梯度消失/爆炸

PPT 依据（RNN 章节，PDF 第49-53页）：
    - 第49页 RNN 应用：自然语言处理（语音识别、语言建模、机器翻译）与
      时间序列预报 —— 本项目第二轮做最简化的文本翻译
    - 第50页 RNN 结构图（循环单元按时间展开）
    - 第51页 前向公式（Ng 记号）：
        a<t> = g(W_ax·x<t> + W_aa·a<t-1> + b_a)     隐藏状态递推
        yhat<t> = g(W_ya·a<t> + b_y)                 输出投影
      与 guide.md 记号等价：W_xh ≡ W_ax，W_hh ≡ W_aa，b_h ≡ b_a；
      输出投影 W_ya·a<t> + b_y 由全连接层（FullConnect）承担，
      在 models/simple_rnn.py 中组合（guide.md 组合式设计）
    - 第52-53页 双向RNN / 深层双向RNN：最简化版实现单向单层
      （principle.md『最简化项目，只求抛出基本的功能』），双向留作扩展
    - LSTM 不在 PPT 第49-53页展开，来源为 principle.md『rnn_layers.py #
      VanillaRNN, LSTMCell（实现时间步递推与BPTT）』与 guide.md 架构清单

core 复用（第一轮第一步的设计落地）：
    - 继承 core.BaseLayer，参数放入 params/grads 字典 -> SGD/Adam 直接复用
    - 激活函数数学（tanh / sigmoid 导数）复用 core/activations 的公式
      （PPT 第17-18页），因门控需逐元素内联计算，此处以模块内函数实现
"""

import numpy as np

from core.base_layer import BaseLayer


def _sigmoid(z):
    """数值稳定 sigmoid：g(z) = 1/(1+e^-z)（PPT 第17页；与 core.Sigmoid 同数学）。"""
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class VanillaRNN(BaseLayer):
    """标准（vanilla）循环网络层：时间步递推 + BPTT。

    递推公式（PPT 第51页 a<t> = g(W_ax·x<t> + W_aa·a<t-1> + b_a)，
    guide.md 记号）：
        h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
    参数共享：同一组 (W_xh, W_hh, b_h) 用于所有时间步，参数量与序列长度无关。
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # 小随机数初始化（PPT 第27页），Xavier 缩放
        W_xh = np.random.randn(input_dim, hidden_dim) / np.sqrt(input_dim)
        W_hh = np.random.randn(hidden_dim, hidden_dim) / np.sqrt(hidden_dim)
        self.init_param("W_xh", W_xh)     # 输入 -> 隐藏（PPT 第51页 W_ax）
        self.init_param("W_hh", W_hh)     # 隐藏 -> 隐藏（PPT 第51页 W_aa）
        self.init_param("b_h", np.zeros(hidden_dim))

    # ---------- 前向 ----------
    def step(self, x_t, h_prev):
        """单步递推 h_t = tanh(x_t@W_xh + h_prev@W_hh + b_h)。

        供 forward 内部与解码器逐步推理（models/simple_rnn.py 贪心解码）共用。
        """
        a = (x_t @ self.params["W_xh"]
             + h_prev @ self.params["W_hh"]
             + self.params["b_h"])
        return np.tanh(a)

    def forward(self, x, h0=None):
        """整段序列前向：逐时间步串行递推（guide.md『有状态性：串行计算』）。

        x:  [B, T, D] 输入序列
        h0: [B, H] 初始隐藏状态（默认全零；seq2seq 中为编码器末状态）
        返回 outputs: [B, T, H] —— 每个时间步的隐藏状态 h_1..h_T
        """
        x = np.asarray(x, dtype=np.float64)
        B, T, _ = x.shape
        H = self.hidden_dim
        h = np.zeros((B, H)) if h0 is None else np.asarray(h0, dtype=np.float64)

        self.x = x
        self.h0 = h.copy()
        self.hs = np.zeros((B, T, H))       # 缓存各时间步 h_t（BPTT 用，PPT 第24页思想）
        for t in range(T):
            h = self.step(x[:, t], h)       # 当前步依赖上一步隐藏状态
            self.hs[:, t] = h
        return self.hs

    # ---------- 反向（BPTT）----------
    def backward(self, douts):
        """沿时间轴反向传播（guide.md『梯度沿时间轴从 t 反传到 t-1, t-2…』）。

        douts: [B, T, H] 各时间步 h_t 的上游梯度
        返回 dx: [B, T, D]
        关键点（guide.md）：权重在时间上共享，故 dW_xh/dW_hh/db_h 是
        所有时间步梯度的累加；dh_next 沿时间逐步回传体现连乘效应。
        梯度对初始状态 h0 存入 self.dh0（seq2seq 编码器-解码器衔接用）。
        """
        douts = np.asarray(douts, dtype=np.float64)
        B, T, H = douts.shape
        D = self.input_dim
        dx = np.zeros((B, T, D))
        dh_next = np.zeros((B, H))          # 来自未来时间步的梯度
        W_xh, W_hh = self.params["W_xh"], self.params["W_hh"]

        for t in range(T - 1, -1, -1):      # t = T-1, T-2, ..., 0
            h_t = self.hs[:, t]
            h_prev = self.h0 if t == 0 else self.hs[:, t - 1]
            dh_t = douts[:, t] + dh_next    # 当前步总梯度 = 上游 + 未来回传
            da_t = dh_t * (1.0 - h_t ** 2)  # tanh 导数 1-h^2（PPT 第18页）
            self.grads["W_xh"] += self.x[:, t].T @ da_t
            self.grads["W_hh"] += h_prev.T @ da_t
            self.grads["b_h"] += da_t.sum(axis=0)
            dx[:, t] = da_t @ W_xh.T
            dh_next = da_t @ W_hh.T         # 回传给 t-1
        self.dh0 = dh_next                  # dL/dh0（给编码器反向用）
        return dx


class LSTMCell(BaseLayer):
    """LSTM 层：门控记忆单元 + BPTT（时间步递推的进阶形态）。

    来源：principle.md/guide.md 架构清单（PPT 第49-53页未展开 LSTM）。
    动机：guide.md『（BPTT）连乘效应极易引发梯度消失或爆炸』——LSTM
    引入细胞状态 c_t，梯度经 c_t 传递时乘子近似为遗忘门 f（可学习的
    近常数），缓解长程依赖的梯度消失。

    单步公式（i/f/o/g 分别为输入门、遗忘门、输出门、候选记忆）：
        z   = x_t @ W_x + h_{t-1} @ W_h + b        [B, 4H]（四门合并计算）
        i,f,o = sigmoid(z 的对应分段),  g = tanh(z 的候选段)
        c_t = f * c_{t-1} + i * g                   记忆更新
        h_t = o * tanh(c_t)                         隐藏输出
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        H = hidden_dim
        # 小随机数初始化（PPT 第27页）；四门沿最后一维合并为 4H
        W_x = np.random.randn(input_dim, 4 * H) / np.sqrt(input_dim)
        W_h = np.random.randn(H, 4 * H) / np.sqrt(H)
        b = np.zeros(4 * H)
        b[H:2 * H] = 1.0        # 遗忘门偏置置 1：训练初期更倾向保留记忆（常用技巧）
        self.init_param("W_x", W_x)
        self.init_param("W_h", W_h)
        self.init_param("b", b)

    # ---------- 前向 ----------
    def _step_full(self, x_t, h_prev, c_prev):
        """单步递推的完整计算，返回 (h_t, c_t, i, f, o, g, tanh_c_t)。

        step() 与 forward() 共用此实现（单一事实来源，保证一致）。
        """
        H = self.hidden_dim
        z = x_t @ self.params["W_x"] + h_prev @ self.params["W_h"] + self.params["b"]
        i = _sigmoid(z[:, :H])               # 输入门
        f = _sigmoid(z[:, H:2 * H])          # 遗忘门
        o = _sigmoid(z[:, 2 * H:3 * H])      # 输出门
        g = np.tanh(z[:, 3 * H:])            # 候选记忆
        c_t = f * c_prev + i * g
        tanh_c = np.tanh(c_t)
        h_t = o * tanh_c
        return h_t, c_t, i, f, o, g, tanh_c

    def step(self, x_t, state):
        """单步递推，state=(h_prev, c_prev)，返回 (h_t, c_t)。"""
        h_t, c_t, *_ = self._step_full(x_t, state[0], state[1])
        return h_t, c_t

    def forward(self, x, state=None):
        """整段序列前向：逐时间步递推并缓存门控值（BPTT 用）。

        x: [B, T, D];  state=(h0, c0) 默认全零
        返回 outputs: [B, T, H]（各时间步 h_t）
        """
        x = np.asarray(x, dtype=np.float64)
        B, T, _ = x.shape
        H = self.hidden_dim
        h = np.zeros((B, H)) if state is None else np.asarray(state[0], dtype=np.float64)
        c = np.zeros((B, H)) if state is None else np.asarray(state[1], dtype=np.float64)

        self.x = x
        self.h0, self.c0 = h.copy(), c.copy()
        # 缓存：各步 h_prev/c_prev、四门 [i|f|o|g]、tanh(c_t)（反向公式所需）
        self.h_prevs = np.zeros((B, T, H))
        self.c_prevs = np.zeros((B, T, H))
        self.gs = np.zeros((B, T, 4 * H))
        self.tanh_cs = np.zeros((B, T, H))
        self.hs = np.zeros((B, T, H))

        for t in range(T):
            self.h_prevs[:, t] = h
            self.c_prevs[:, t] = c
            h, c, i, f, o, g, tanh_c = self._step_full(x[:, t], h, c)
            self.gs[:, t, :H] = i
            self.gs[:, t, H:2 * H] = f
            self.gs[:, t, 2 * H:3 * H] = o
            self.gs[:, t, 3 * H:] = g
            self.tanh_cs[:, t] = tanh_c
            self.hs[:, t] = h
        return self.hs

    # ---------- 反向（BPTT）----------
    def backward(self, douts):
        """沿时间轴 BPTT：h 梯度与 c 梯度各沿一条链回传。

        douts: [B, T, H] 各时间步 h_t 的上游梯度
        返回 dx: [B, T, D]
        dL/dh0、dL/dc0 存入 self.dh0 / self.dc0（编码器-解码器衔接用）。
        """
        douts = np.asarray(douts, dtype=np.float64)
        B, T, H = douts.shape
        D = self.input_dim
        dx = np.zeros((B, T, D))
        dh_next = np.zeros((B, H))
        dc_next = np.zeros((B, H))
        W_x, W_h = self.params["W_x"], self.params["W_h"]

        for t in range(T - 1, -1, -1):
            dh_t = douts[:, t] + dh_next
            i = self.gs[:, t, :H]
            f = self.gs[:, t, H:2 * H]
            o = self.gs[:, t, 2 * H:3 * H]
            g = self.gs[:, t, 3 * H:]
            c_prev = self.c_prevs[:, t]
            tanh_c = self.tanh_cs[:, t]

            do = dh_t * tanh_c                       # dL/do
            dc_t = dc_next + dh_t * o * (1.0 - tanh_c ** 2)   # dL/dc_t（两条链汇合）
            df = dc_t * c_prev
            di = dc_t * g
            dg = dc_t * i
            dz = np.concatenate([                    # 各门导数回乘激活导数
                di * i * (1.0 - i),                  # sigmoid' = s(1-s)（PPT 第17页）
                df * f * (1.0 - f),
                do * o * (1.0 - o),
                dg * (1.0 - g ** 2),                 # tanh' = 1-g^2（PPT 第18页）
            ], axis=1)                               # [B, 4H]
            self.grads["W_x"] += self.x[:, t].T @ dz
            self.grads["W_h"] += self.h_prevs[:, t].T @ dz
            self.grads["b"] += dz.sum(axis=0)
            dx[:, t] = dz @ W_x.T
            dh_next = dz @ W_h.T                     # h 链回传
            dc_next = dc_t * f                       # c 链回传（近似常数乘子）
        self.dh0 = dh_next
        self.dc0 = dc_next
        return dx
