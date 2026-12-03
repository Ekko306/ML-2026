"""SimpleSeq2Seq：最简化 encoder-decoder 文本翻译模型（继承 BaseLayer）。

来源：principle.md『simple_rnn.py # 继承BaseLayer，组合RNNCell, Tanh』
     『第二轮：实现RNN的文本翻译任务（最简化）』；
     guide.md『RNN 的应用：机器翻译——将一种语言的序列转换为另一种语言的序列
     （如早期的机器翻译模型）』——早期机器翻译模型即 encoder-decoder（seq2seq）。

组件（全部复用已有实现，统一架构的落地）：
    encoder: VanillaRNN(src_vocab -> hidden)  读完源语言序列，末状态浓缩句义
    decoder: VanillaRNN(tgt_vocab -> hidden)  以编码器末状态为初始隐藏状态逐词生成
    fc:      FullConnect(hidden -> tgt_vocab) 输出投影（PPT 第51页 yhat<t> = W_ya·a<t> + b_y）

PPT 依据：
    - 第49页 机器翻译是 RNN 的 NLP 应用之一
    - 第50页 RNN 展开结构（编码器/解码器各自按时间步展开）
    - 第51页 隐藏递推 a<t> = g(W_ax·x<t> + W_aa·a<t-1> + b_a)（VanillaRNN 内实现，
      Tanh 即 guide.md 所说『组合RNNCell, Tanh』中的激活）；输出投影由本模型 fc 承担
    - 第22页 全连接层的 dW = dL/dz·x、db = dL/dz（fc.backward 内实现）

梯度衔接（seq2seq 端到端训练的关键）：
    解码器 BPTT 得到 dL/dh0（decoder.dh0，第二步设计的接口）->
    注入编码器最后时间步（h_Ts = encoder.hs[:, -1]）-> 编码器 BPTT。

最简化取舍（principle.md『只求抛出基本的功能』）：
    - 词嵌入用 one-hot 查表（不引入 Embedding 层，架构清单中无此组件）
    - 训练用 teacher forcing（解码器喂真实上一词），推理用贪心 argmax
    - 单向单层（PPT 第52-53页双向/深层双向 RNN 为扩展方向）
"""

import numpy as np

from core.base_layer import BaseLayer
from layers.cnn_layers import FullConnect
from layers.rnn_layers import VanillaRNN


class SimpleSeq2Seq(BaseLayer):
    """encoder-decoder 翻译模型。

    参数:
        src_vocab_size: 源语言词表大小（含特殊符号 <pad>/<bos>/<eos>）
        tgt_vocab_size: 目标语言词表大小
        hidden_dim:     RNN 隐藏维度（编码器与解码器相同）
    """

    def __init__(self, src_vocab_size, tgt_vocab_size, hidden_dim):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.hidden_dim = hidden_dim

        self.encoder = VanillaRNN(src_vocab_size, hidden_dim)
        self.decoder = VanillaRNN(tgt_vocab_size, hidden_dim)
        self.fc = FullConnect(hidden_dim, tgt_vocab_size)   # 输出投影（PPT 第51页 W_ya）
        # one-hot 查表 = 最简化的词嵌入
        self.src_onehot = np.eye(src_vocab_size)
        self.tgt_onehot = np.eye(tgt_vocab_size)

    # ---------- 训练前向（teacher forcing）----------
    def forward(self, src_ids, dec_in_ids):
        """前向：编码 -> 解码 -> 逐词投影。

        src_ids:    [B, Ts] 源语言词 id 序列
        dec_in_ids: [B, Td] 解码器输入 id 序列（= [<bos>, y_1, ..., y_{Td-1}]）
        返回 logits: [B, Td, tgt_vocab_size]（每步目标词的得分，不加 Softmax）
        """
        src_ids = np.atleast_2d(np.asarray(src_ids, dtype=np.int64))
        dec_in_ids = np.atleast_2d(np.asarray(dec_in_ids, dtype=np.int64))
        B, Td = dec_in_ids.shape

        # 编码器：读完整句，末状态作为"句义"上下文向量
        h_enc_seq = self.encoder.forward(self.src_onehot[src_ids])   # [B, Ts, H]
        h_ctx = h_enc_seq[:, -1]                                      # [B, H]

        # 解码器：以 h_ctx 为初始隐藏状态，逐时间步递推（teacher forcing 输入）
        dec_h = self.decoder.forward(self.tgt_onehot[dec_in_ids], h0=h_ctx)  # [B, Td, H]

        # 输出投影：所有时间步共享同一个 fc（时间维参数共享）
        logits = self.fc.forward(dec_h.reshape(B * Td, self.hidden_dim))
        return logits.reshape(B, Td, self.tgt_vocab_size)

    # ---------- 端到端反向 ----------
    def backward(self, dlogits):
        """反向：输出投影 -> 解码器 BPTT -> dh0 回传编码器末状态 -> 编码器 BPTT。

        dlogits: [B, Td, V] 各时间步 logits 的上游梯度。
        输入是词 id（离散），无可求导的输入梯度，返回 None。
        """
        dlogits = np.asarray(dlogits, dtype=np.float64)
        B, Td, V = dlogits.shape

        # 1) 输出投影反向（fc.grads 累加）
        ddec = self.fc.backward(dlogits.reshape(B * Td, V))
        ddec = ddec.reshape(B, Td, self.hidden_dim)

        # 2) 解码器 BPTT（decoder.grads 累加；dh0 = dL/dh_ctx）
        self.decoder.backward(ddec)
        dh0 = self.decoder.dh0

        # 3) 编码器 BPTT：把 dL/dh_ctx 注入最后时间步（h_Ts = hs[:, -1]）
        d_enc = np.zeros_like(self.encoder.hs)
        d_enc[:, -1] = dh0
        self.encoder.backward(d_enc)          # encoder.grads 累加
        return None

    # ---------- 推理：贪心解码 ----------
    def translate(self, src_ids, bos_id, eos_id, max_len=20):
        """贪心解码：编码后逐步取 argmax 生成目标词，直到 <eos> 或 max_len。

        src_ids: [Ts] 或 [B, Ts]
        返回:    [<=max_len] 或 [B, <=max_len] 的生成词 id 序列
                 （已结束的序列后续位置强制为 <eos>，保持 batch 对齐）
        """
        single = np.asarray(src_ids).ndim == 1
        src_ids = np.atleast_2d(np.asarray(src_ids, dtype=np.int64))
        B = src_ids.shape[0]

        h = self.encoder.forward(self.src_onehot[src_ids])[:, -1]   # [B, H]
        tokens = np.full((B,), bos_id, dtype=np.int64)
        finished = np.zeros(B, dtype=bool)
        out = []

        for _ in range(max_len):
            h = self.decoder.step(self.tgt_onehot[tokens], h)        # 单步递推
            logits = self.fc.forward(h)                              # [B, V]
            tokens = logits.argmax(axis=1)                           # 贪心取最大
            tokens[finished] = eos_id                                # 已结束的强制 <eos>
            finished |= tokens == eos_id
            out.append(tokens.copy())
            if finished.all():
                break

        out = np.stack(out, axis=1)                                  # [B, T]
        return out[0] if single else out

    # ---------- 参数管理：委托给三个子层 ----------
    def parameters(self):
        """含可学习参数的子层（供 SGD/Adam 构造）"""
        return [self.encoder, self.decoder, self.fc]

    def zero_grad(self):
        for layer in self.parameters():
            layer.zero_grad()

    def update_params(self, learning_rate):
        for layer in self.parameters():
            layer.update_params(learning_rate)

    def train(self):
        self.training = True
        for layer in self.parameters():
            layer.train()

    def eval(self):
        self.training = False
        for layer in self.parameters():
            layer.eval()
