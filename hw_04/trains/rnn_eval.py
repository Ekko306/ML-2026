"""RNN 文本翻译测试脚本（第二轮第五步：测试集验证效果）。

如何加载权重（weights/rnn.npz 的存储结构）:
    - 元信息键: src_vocab / tgt_vocab（词表数组）、hidden_dim、src_len、tgt_len
    - 参数键:   "{组件}_{层类型}_{参数名}"，如 encoder_VanillaRNN_W_xh
    加载流程 = 依元信息构建同结构 SimpleSeq2Seq -> load_weights() 装回参数。

如何复现测试集:
    与 rnn_train.py 走同一条确定性数据管线（load_pairs/split_train_test
    种子固定），得到与训练时完全相同的测试平行语料。

用法（在 hw_04 目录下）:
    python trains/rnn_eval.py                       # 测试集整体评估 + 样例展示
    python trains/rnn_eval.py --text "i love you"   # 单句翻译（英文 -> 中文）

评估口径: 贪心解码 argmax（guide.md：置信度最大者即生成词），
报告 整句精确率 与 token 级精度（对翻译任务更宽容）。
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # trains/ 目录

from models import SimpleSeq2Seq                   # noqa: E402
from rnn_train import (                            # noqa: E402
    load_pairs, split_train_test, load_weights, evaluate, cut_at_eos,
    clean_english, encode,
    WEIGHTS_PATH, SRC_LEN, TGT_LEN, PAD_ID, BOS_ID, EOS_ID,
)


def build_model_from_weights():
    """权重文件读元信息 -> 同结构模型 -> 装载参数。

    返回 (model, src_vocab, tgt_vocab)——词表直接取自权重文件，
    评估不依赖训练脚本的词表重建过程。
    """
    data = np.load(WEIGHTS_PATH)
    src_vocab = [str(w) for w in data["src_vocab"]]
    tgt_vocab = [str(w) for w in data["tgt_vocab"]]
    hidden = int(data["hidden_dim"])
    model = SimpleSeq2Seq(len(src_vocab), len(tgt_vocab), hidden)
    load_weights(model, WEIGHTS_PATH)
    return model, src_vocab, tgt_vocab


def decode_target(ids, tgt_vocab):
    """目标 id 序列 -> 中文字符串（截到 <eos> 并去掉它，<unk> 原样显示）。"""
    ids = cut_at_eos(ids)
    if ids and ids[-1] == EOS_ID:
        ids = ids[:-1]
    return "".join(tgt_vocab[i] for i in ids)


def eval_test_set(n_show=10):
    """测试集整体评估：整句精确率 + token 精度 + 样例展示。"""
    # 1) 复现与训练时相同的数据与划分
    pairs = load_pairs()
    train_pairs, test_pairs = split_train_test(pairs)
    print(f"[数据] 测试集 {len(test_pairs)} 对（与训练时同种子划分，完全一致）")

    # 2) 同结构模型 + 加载权重
    model, src_vocab, tgt_vocab = build_model_from_weights()
    print(f"[权重] 已加载 {WEIGHTS_PATH}")
    src_enc = {w: i for i, w in enumerate(src_vocab)}

    # 3) 整体指标
    exact, tok_acc = evaluate(model, test_pairs, src_enc,
                              {w: i for i, w in enumerate(tgt_vocab)})
    print(f"\n===== 测试集评估（{len(test_pairs)} 对句子）=====")
    print(f"整句精确率:  {exact:.2%}")
    print(f"token 精度:  {tok_acc:.2%}")

    # 4) 样例展示（前 n_show 对，OK=完全一致 / ERR=有差异）
    print("\n翻译样例:")
    for en, cn in test_pairs[:n_show]:
        src_ids = np.full(SRC_LEN, PAD_ID, dtype=np.int64)
        src_ids[:len(en)] = encode(en, src_enc)
        pred = model.translate(src_ids, BOS_ID, EOS_ID, max_len=TGT_LEN)
        out = decode_target(pred, tgt_vocab)
        mark = "OK " if out == "".join(cn) else "ERR"
        print(f"  [{mark}] {' '.join(en)!r} -> {out!r}  (期望 {(''.join(cn))!r})")


def eval_single(text):
    """单句翻译：英文 -> 中文（未登录词自动替换为 <unk>）。"""
    model, src_vocab, tgt_vocab = build_model_from_weights()
    src_enc = {w: i for i, w in enumerate(src_vocab)}

    tokens = clean_english(text)
    if not tokens:
        print("输入为空或清洗后没有有效英文单词")
        return
    unknown = [t for t in tokens if t not in src_enc]
    src_ids = np.full(SRC_LEN, PAD_ID, dtype=np.int64)
    src_ids[:len(tokens)] = encode(tokens, src_enc)
    pred = model.translate(src_ids, BOS_ID, EOS_ID, max_len=TGT_LEN)
    out = decode_target(pred, tgt_vocab)
    print(f"输入: {text}")
    if unknown:
        print(f"（未登录词已替换为 <unk>: {' '.join(unknown)}）")
    print(f"翻译: {out}")


def main():
    parser = argparse.ArgumentParser(description="RNN 文本翻译测试（英文->中文）")
    parser.add_argument("--text", type=str, default=None,
                        help="待翻译英文句子；不给则在测试集上整体评估")
    args = parser.parse_args()

    if args.text:
        eval_single(args.text)
    else:
        eval_test_set()


if __name__ == "__main__":
    main()
