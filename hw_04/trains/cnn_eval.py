"""CNN 猫狗二分类测试脚本（第一轮第五步：测试集验证效果）。

如何加载权重（对应 weights/cnn.npz 的存储结构）:
    npz 中每个键形如 "layer{i}_{层类型}_{参数名}"（如 layer0_Conv2D_W），
    另含元信息 label_map（cat=0, dog=1）与 input_size（64）。
    加载流程 = 构建同结构 SimpleCNN -> load_weights() 把数组装回各层 params。

如何复现测试集:
    与训练脚本 cnn_train.py 用 同一随机种子(SEED=42) 做分层划分，
    得到与训练时完全相同的 280 张测试图（每类 140 张）——
    这也是训练日志中 test acc 可与本次评估直接对比的原因。

用法（在 hw_04 目录下）:
    python trains/cnn_eval.py                       # 测试集整体评估（精度+混淆矩阵）
    python trains/cnn_eval.py --image 路径/xx.jpg    # 单张图片推理（输出猫/狗+置信度）

评估口径: pred = argmax(logits)（guide.md：置信度最大者即分类结果）。
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # trains/ 目录

from models import SimpleCNN                     # noqa: E402
from cnn_train import (                          # noqa: E402
    load_dataset, split_train_test, load_weights, evaluate,
    CLASSES, IMG_SIZE, WEIGHTS_PATH,
)


def softmax(logits):
    """logits -> 概率（仅用于展示置信度；分类判定本身只需 argmax）"""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_all(model, X, batch_size=64):
    """整批预测：返回与 X 等长的类别索引数组"""
    model.eval()
    preds = []
    for start in range(0, len(X), batch_size):
        x = X[start:start + batch_size].astype(np.float64) / 255.0
        preds.append(model.predict(x))
    return np.concatenate(preds)


def eval_test_set():
    """在训练时划分出的测试集上评估：总精度 + 混淆矩阵 + 每类精度"""
    # 1) 数据 + 同种子划分 -> 复现同一测试集
    X, y = load_dataset()
    _, _, Xte, yte = split_train_test(X, y)

    # 2) 同结构模型 + 加载训练好的权重
    model = SimpleCNN(num_classes=len(CLASSES), input_size=IMG_SIZE, in_channels=3)
    load_weights(model, WEIGHTS_PATH)
    print(f"[权重] 已加载 {WEIGHTS_PATH}")

    # 3) 整体精度
    acc = evaluate(model, Xte, yte)
    preds = predict_all(model, Xte)

    # 4) 混淆矩阵 cm[真实, 预测]
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(yte, preds):
        cm[t, p] += 1

    print(f"\n===== 测试集评估（{len(yte)} 张，每类 {len(yte)//n} 张）=====")
    print(f"总精度: {acc:.2%}  ({int((preds == yte).sum())}/{len(yte)})")
    header = "  ".join(f"预测{c:>4}" for c in CLASSES)
    print(f"\n混淆矩阵（行=真实，列=预测）\n            {header}")
    for i, name in enumerate(CLASSES):
        row = "  ".join(f"{cm[i, j]:>8d}" for j in range(n))
        print(f"  真实{name:<4} {row}    精度 {cm[i, i] / cm[i].sum():.2%}")


def eval_single_image(path):
    """单张图片推理：预处理 -> forward -> softmax 置信度"""
    model = SimpleCNN(num_classes=len(CLASSES), input_size=IMG_SIZE, in_channels=3)
    load_weights(model, WEIGHTS_PATH)

    im = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(im, dtype=np.float64).transpose(2, 0, 1)[None] / 255.0
    probs = softmax(model.forward(x))[0]
    pred = int(probs.argmax())

    detail = "  ".join(f"{CLASSES[k]} {probs[k]:.1%}" for k in range(len(CLASSES)))
    print(f"图片: {path}")
    print(f"预测: {CLASSES[pred]}  ({detail})")


def main():
    parser = argparse.ArgumentParser(description="CNN 猫狗二分类测试")
    parser.add_argument("--image", type=str, default=None,
                        help="单张图片路径（jpg/png），不给则在测试集上整体评估")
    args = parser.parse_args()

    if args.image:
        eval_single_image(args.image)
    else:
        eval_test_set()


if __name__ == "__main__":
    main()
