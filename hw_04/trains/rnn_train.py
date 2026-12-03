"""RNN 文本翻译训练脚本（第二轮第四步：训练集训练 + 权重保存）。

数据集: datasets/rnn_translation/cmn.txt（Tatoeba 英中平行语料，23444 行）
    格式: 英文 \\t 中文 \\t 版权信息（取前两列）
    任务方向: 英文 -> 中文（源=英文词级 token，目标=中文字符级 token）

预处理（最简化口径）:
    - 英文: 转小写、去标点、按空格切词
    - 中文: 仅保留汉字（\\u4e00-\\u9fff），逐字切分
    - 过滤: 英文 1~6 词、中文 1~8 字的短句；按 (英文, 中文) 完全去重
    - 词表: 源/目标各自按词频取前 MAX_VOCAB(800) 个 token，其余 -> <unk>
      （特殊符号 <pad>=0 <unk>=1 <bos>=2 <eos>=3）
    - 定长补齐: 源补 <pad> 到 SRC_LEN=6；目标补 <eos> 到 TGT_LEN=9
      （第三步验证的教训：训练与推理的编码器输入分布必须一致）
    - 划分: 固定种子打乱后 80% 训练 / 20% 测试（与 cnn_train.py 同法）

训练循环（与 cnn_train.py 完全同一范式；principle.md: Epoch -> Batch ->
Forward -> Backward -> Step；guide.md『一、3. 统一的优化器与训练循环』）：
    前向: logits = model.forward(src_ids, dec_in_ids)      # teacher forcing
    损失: loss   = CE(logits, tgt_ids)                     # 逐词交叉熵
    反向: grad   = CE.backward() -> model.backward(grad)   # 解码器/编码器 BPTT
    更新: clip_grad_norm -> optimizer.step()               # 梯度裁剪防 BPTT 爆炸

PPT 依据：
    - 第49页 机器翻译为 RNN 的 NLP 应用
    - 第51页 逐词递推与输出投影公式
    - 第26页 批量平均损失 / 第27页 按 batch 更新、过拟合早停
权重保存: weights/rnn.npz（各组件参数 + 词表 + 结构元信息，
          始终保存测试集 token 精度最高的一版）。

运行（在 hw_04 目录下）:
    python trains/rnn_train.py                        # 完整训练（默认 3000 对 / 25 epochs）
    python trains/rnn_train.py --pairs 80 --epochs 2  # 小样本快速自检
"""

import argparse
import os
import re
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import CrossEntropyLoss, Adam, clip_grad_norm   # noqa: E402
from models import SimpleSeq2Seq                          # noqa: E402

DATA_PATH = os.path.join(ROOT, "datasets", "rnn_translation", "cmn.txt")
WEIGHTS_PATH = os.path.join(ROOT, "weights", "rnn.npz")

# ---------- 词表与结构常量 ----------
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

SRC_LEN, TGT_LEN = 6, 9          # 源最多 6 词；目标最多 8 字 + <eos>
HIDDEN_DIM = 64
MAX_VOCAB = 800                  # 每侧词表上限（含 4 个特殊符号）
SEED = 42


# ============================================================
# 1. 数据加载与预处理
# ============================================================
def clean_english(s):
    """英文清洗：小写、去标点、按空格切词。"""
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    return [t for t in s.split() if t]


def clean_chinese(s):
    """中文清洗：仅保留汉字，逐字切分（免分词的最简化方案）。"""
    return [ch for ch in s if "\u4e00" <= ch <= "\u9fff"]


def load_pairs(max_pairs=3000, seed=SEED):
    """cmn.txt -> 清洗 -> 长度过滤 -> 去重 -> 固定种子打乱取前 max_pairs 对。"""
    pairs, seen = [], set()
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            en, cn = clean_english(parts[0]), clean_chinese(parts[1])
            if not (1 <= len(en) <= SRC_LEN and 1 <= len(cn) <= TGT_LEN - 1):
                continue
            key = (" ".join(en), "".join(cn))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((en, cn))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    return [pairs[i] for i in order[:max_pairs]]


def build_vocab(pairs):
    """源/目标各自按频率建词表（前 MAX_VOCAB-4 个 token + 4 个特殊符号）。

    返回 (SRC_VOCAB, SRC_ENC, TGT_VOCAB, TGT_ENC)。
    """
    def build(counter):
        words = [w for w, _ in counter.most_common(MAX_VOCAB - 4)]
        vocab = [PAD, UNK, BOS, EOS] + words
        return vocab, {w: i for i, w in enumerate(vocab)}

    src_vocab, src_enc = build(Counter(w for s, _ in pairs for w in s))
    tgt_vocab, tgt_enc = build(Counter(w for _, t in pairs for w in t))
    return src_vocab, src_enc, tgt_vocab, tgt_enc


def encode(tokens, vocab_enc):
    """词 -> id，未登录词映射为 <unk>。"""
    return [vocab_enc.get(w, UNK_ID) for w in tokens]


def make_batch(batch_pairs, src_enc, tgt_enc):
    """平行语料批 -> 定长 id 数组（源补 <pad>，目标补 <eos>，teacher forcing 输入）。"""
    B = len(batch_pairs)
    src_ids = np.full((B, SRC_LEN), PAD_ID, dtype=np.int64)
    tgt_ids = np.full((B, TGT_LEN), EOS_ID, dtype=np.int64)
    for i, (s, t) in enumerate(batch_pairs):
        src_ids[i, :len(s)] = encode(s, src_enc)
        row = encode(t, tgt_enc) + [EOS_ID]
        tgt_ids[i, :len(row)] = row
    dec_in = np.concatenate([np.full((B, 1), BOS_ID), tgt_ids[:, :-1]], axis=1)
    return src_ids, tgt_ids, dec_in


# ============================================================
# 2. 训练集 / 测试集划分（固定种子，评估脚本可复现同一测试集）
# ============================================================
def split_train_test(pairs, test_ratio=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    k = int(len(pairs) * test_ratio)
    return [pairs[i] for i in idx[k:]], [pairs[i] for i in idx[:k]]


# ============================================================
# 3. 评估与权重保存
# ============================================================
def cut_at_eos(ids):
    """截到第一个 <eos>（含）。"""
    ids = list(ids)
    return ids[:ids.index(EOS_ID) + 1] if EOS_ID in ids else ids


def evaluate(model, test_pairs, src_enc, tgt_enc):
    """返回 (整句精确率, token 级精度)。

    贪心翻译后与目标逐句比较：整句精确率=完全一致比例；
    token 精度=逐位置对齐的正确 token 比例（对翻译任务更宽容）。
    """
    model.eval()
    src_ids, tgt_ids, _ = make_batch(test_pairs, src_enc, tgt_enc)
    pred = model.translate(src_ids, BOS_ID, EOS_ID, max_len=TGT_LEN)
    exact, tok_ok, tok_total = 0, 0, 0
    for p, t in zip(pred, tgt_ids):
        p, t = cut_at_eos(p), cut_at_eos(t)
        exact += int(p == t)
        tok_total += len(t)
        tok_ok += sum(a == b for a, b in zip(p, t))
    n = len(test_pairs)
    return exact / n, tok_ok / max(tok_total, 1)


def save_weights(model, path, src_vocab, tgt_vocab):
    """各组件参数 + 元信息（词表、结构）保存，供评估脚本加载。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {
        "src_vocab": np.array(src_vocab),
        "tgt_vocab": np.array(tgt_vocab),
        "hidden_dim": np.array(HIDDEN_DIM),
        "src_len": np.array(SRC_LEN),
        "tgt_len": np.array(TGT_LEN),
    }
    for comp in ("encoder", "decoder", "fc"):
        layer = getattr(model, comp)
        for name, p in layer.params.items():
            arrays[f"{comp}_{type(layer).__name__}_{name}"] = p
    np.savez(path, **arrays)


def load_weights(model, path):
    """把 npz 中的参数装回同结构模型（评估脚本用）。"""
    data = np.load(path)
    for comp in ("encoder", "decoder", "fc"):
        layer = getattr(model, comp)
        for name in layer.params:
            layer.params[name] = data[f"{comp}_{type(layer).__name__}_{name}"]
    return model


# ============================================================
# 4. 统一训练循环（Epoch -> Batch -> Forward -> Backward -> Step）
# ============================================================
def train(model, train_pairs, test_pairs, src_enc, tgt_enc, src_vocab, tgt_vocab,
          epochs, batch_size, lr):
    loss_fn = CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(SEED)
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train_pairs))
        total_loss = 0.0

        for start in range(0, len(train_pairs), batch_size):
            batch = [train_pairs[i] for i in order[start:start + batch_size]]
            src_ids, tgt_ids, dec_in = make_batch(batch, src_enc, tgt_enc)

            # ---- Forward -> Backward -> Step（统一训练循环）----
            logits = model.forward(src_ids, dec_in)            # teacher forcing
            loss = loss_fn.forward(
                logits.reshape(-1, logits.shape[-1]), tgt_ids.reshape(-1))
            opt.zero_grad()
            model.backward(loss_fn.backward().reshape(logits.shape))
            clip_grad_norm(model.parameters(), max_norm=5.0)   # BPTT 爆炸对策
            opt.step()
            total_loss += loss * len(batch)

        train_loss = total_loss / len(train_pairs)
        exact, tok_acc = evaluate(model, test_pairs, src_enc, tgt_enc)

        # 早停思想（PPT 第27页）：保存 token 精度最高的权重
        saved = ""
        if tok_acc > best_acc:
            best_acc = tok_acc
            save_weights(model, WEIGHTS_PATH, src_vocab, tgt_vocab)
            saved = "  <- 保存权重"
        print(f"Epoch {epoch:2d}/{epochs} | loss {train_loss:.4f} | "
              f"test 整句 {exact:.2%} / token {tok_acc:.2%} | "
              f"best {best_acc:.2%} | {time.time() - t0:.1f}s{saved}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description="RNN 文本翻译训练（英文->中文）")
    parser.add_argument("--pairs", type=int, default=3000,
                        help="使用的平行句对数（从去重后的短句中采样）")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    args = parser.parse_args()

    np.random.seed(SEED)                    # 模型参数初始化可复现

    # ---- 数据 ----
    pairs = load_pairs(max_pairs=args.pairs)
    train_pairs, test_pairs = split_train_test(pairs, args.test_ratio)
    src_vocab, src_enc, tgt_vocab, tgt_enc = build_vocab(pairs)

    print(f"[数据] cmn.txt 过滤后采样 {len(pairs)} 对（英文1~{SRC_LEN}词 / 中文1~{TGT_LEN - 1}字）")
    print(f"[划分] 训练 {len(train_pairs)} 对 / 测试 {len(test_pairs)} 对")
    print(f"[词表] 源(英文) {len(src_vocab)} / 目标(中文) {len(tgt_vocab)}（含 4 个特殊符号）")
    s0, t0 = train_pairs[0]
    print(f"[样例] {' '.join(s0)!r} -> {''.join(t0)!r}")

    # ---- 模型 ----
    model = SimpleSeq2Seq(len(src_vocab), len(tgt_vocab), HIDDEN_DIM)
    n_params = sum(p.size for l in model.parameters() for p in l.params.values())
    print(f"[模型] SimpleSeq2Seq  参数量 {n_params:,}  "
          f"hidden={HIDDEN_DIM}  定长: 源 {SRC_LEN} / 目标 {TGT_LEN}")

    # ---- 训练 ----
    t0 = time.time()
    train(model, train_pairs, test_pairs, src_enc, tgt_enc, src_vocab, tgt_vocab,
          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    print(f"\n[完成] 权重已保存: {WEIGHTS_PATH}  总耗时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
