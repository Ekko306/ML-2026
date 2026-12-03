"""CNN 猫狗二分类训练脚本（第一轮第四步：训练集训练 + 权重保存）。

数据集: datasets/cnn_dog_cat_classifier/{cat,dog}/*.jpg（各 700 张，共 1400）
    - 标签映射: cat=0, dog=1（按类别目录字母序）
    - 预处理: RGB -> 缩放到 64x64 -> 归一化 [0,1]（uint8 缓存，二次运行免解码）
    - 划分:   每类分层 80% 训练 / 20% 测试（固定种子，可复现）

训练循环（principle.md: Epoch -> Batch -> Forward -> Backward -> Step；
guide.md『一、3. 统一的优化器与训练循环』）：
    前向: output = model.forward(x)
    损失: loss   = loss_fn(output, y)
    反向: grad   = loss_fn.backward() -> model.backward(grad)
    更新: optimizer.step()

PPT 依据：
    - 第26页 批量平均损失 E(W,b) = (1/m) Σ L
    - 第27页 BP 实践要点：权值按 batch 更新（SGD/Adam）、步长（学习率）设置、
      过拟合问题——本脚本用『保存验证精度最高的权重』落实早停思想
    - 第47-48页 LeNet-5（SimpleCNN 结构来源，见 models/simple_cnn.py）
权重保存: weights/cnn.npz（含各层参数 + 标签映射 + 输入尺寸，
          始终保存测试精度最高的一版）。

运行（在 hw_04 目录下）:
    python trains/cnn_train.py                 # 完整训练（默认 20 epochs）
    python trains/cnn_train.py --limit 30 --epochs 2   # 小样本快速自检
"""

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

# 项目根目录（hw_04）加入 sys.path，使 core/layers/models 可导入
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import CrossEntropyLoss, Adam          # noqa: E402
from models import SimpleCNN                     # noqa: E402

DATA_DIR = os.path.join(ROOT, "datasets", "cnn_dog_cat_classifier")
CACHE_PATH = os.path.join(ROOT, "datasets", "cnn_cache_64.npz")
WEIGHTS_PATH = os.path.join(ROOT, "weights", "cnn.npz")

IMG_SIZE = 64
CLASSES = ["cat", "dog"]          # 标签映射: cat=0, dog=1
SEED = 42


# ============================================================
# 1. 数据集加载（含缓存）
# ============================================================
def load_dataset(limit=0):
    """读取 cat/dog 图片 -> uint8 数组 X [N,3,64,64]、标签 y [N]。

    limit>0 时每类只取前 N 张（调试用，不写缓存）；
    损坏图片（PIL 无法解码）直接跳过并计数。
    """
    if limit == 0 and os.path.exists(CACHE_PATH):
        data = np.load(CACHE_PATH)
        print(f"[数据] 从缓存加载 {CACHE_PATH}")
        return data["X"], data["y"]

    xs, ys, bad = [], [], 0
    for label, cls in enumerate(CLASSES):
        d = os.path.join(DATA_DIR, cls)
        files = sorted(os.listdir(d))
        if limit:
            files = files[:limit]
        for f in files:
            try:
                im = (Image.open(os.path.join(d, f))
                      .convert("RGB")
                      .resize((IMG_SIZE, IMG_SIZE)))
            except Exception:
                bad += 1
                continue
            xs.append(np.asarray(im, dtype=np.uint8).transpose(2, 0, 1))  # HWC->CHW
            ys.append(label)

    X = np.stack(xs)
    y = np.array(ys, dtype=np.int64)
    print(f"[数据] 共加载 {len(X)} 张（损坏跳过 {bad} 张）")
    if limit == 0:
        np.savez(CACHE_PATH, X=X, y=y)
        print(f"[数据] 已写缓存 {CACHE_PATH}（二次运行免图片解码）")
    return X, y


# ============================================================
# 2. 训练集 / 测试集划分（分层抽样，固定种子）
# ============================================================
def split_train_test(X, y, test_ratio=0.2, seed=SEED):
    """每类内部按比例划分，保证训练/测试两类均衡。"""
    rng = np.random.default_rng(seed)
    tr_parts, te_parts = [], []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = int(len(idx) * test_ratio)
        te_parts.append(idx[:k])
        tr_parts.append(idx[k:])
    tr = rng.permutation(np.concatenate(tr_parts))
    te = rng.permutation(np.concatenate(te_parts))
    return X[tr], y[tr], X[te], y[te]


# ============================================================
# 3. 评估与权重保存
# ============================================================
def evaluate(model, X, y, batch_size=64):
    """测试集精度：pred = argmax(logits)（guide.md：置信度最大者即分类结果）"""
    model.eval()
    correct = 0
    for start in range(0, len(X), batch_size):
        x = X[start:start + batch_size].astype(np.float64) / 255.0
        correct += int((model.predict(x) == y[start:start + batch_size]).sum())
    return correct / len(X)


def save_weights(model, path):
    """保存各层参数 + 元信息（标签映射、输入尺寸），供第五步测试脚本加载。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {
        "label_map": np.array(CLASSES),
        "input_size": np.array(IMG_SIZE),
    }
    for i, layer in enumerate(model.layers):
        for name, p in layer.params.items():
            arrays[f"layer{i}_{type(layer).__name__}_{name}"] = p
    np.savez(path, **arrays)


def load_weights(model, path):
    """把 npz 中的参数装回同结构模型（第五步测试验证用）。"""
    data = np.load(path)
    for i, layer in enumerate(model.layers):
        for name in layer.params:
            key = f"layer{i}_{type(layer).__name__}_{name}"
            layer.params[name] = data[key]
    return model


# ============================================================
# 4. 统一训练循环（Epoch -> Batch -> Forward -> Backward -> Step）
# ============================================================
def train(model, Xtr, ytr, Xte, yte, epochs, batch_size, lr):
    loss_fn = CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=lr)      # PPT 第27页：按 batch 更新
    rng = np.random.default_rng(SEED)
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(Xtr))
        total_loss, correct = 0.0, 0

        for start in range(0, len(Xtr), batch_size):
            idx = perm[start:start + batch_size]
            x = Xtr[idx].astype(np.float64) / 255.0    # 归一化到 [0,1]
            yb = ytr[idx]

            # ---- Forward -> Backward -> Step（guide.md 统一训练循环）----
            logits = model.forward(x)
            loss = loss_fn.forward(logits, yb)         # 第26页：batch 平均损失
            opt.zero_grad()
            model.backward(loss_fn.backward())
            opt.step()

            total_loss += loss * len(idx)
            correct += int((logits.argmax(axis=1) == yb).sum())

        train_loss = total_loss / len(Xtr)
        train_acc = correct / len(Xtr)
        test_acc = evaluate(model, Xte, yte)

        # 早停思想（PPT 第27页 过拟合问题）：只保存测试精度最高的权重
        saved = ""
        if test_acc > best_acc:
            best_acc = test_acc
            save_weights(model, WEIGHTS_PATH)
            saved = "  <- 保存权重"
        print(f"Epoch {epoch:2d}/{epochs} | loss {train_loss:.4f} | "
              f"train acc {train_acc:.4f} | test acc {test_acc:.4f} | "
              f"best {best_acc:.4f} | {time.time() - t0:.1f}s{saved}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description="CNN 猫狗二分类训练")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0,
                        help="调试：每类只取前 N 张（0=全部）")
    args = parser.parse_args()

    np.random.seed(SEED)                    # 模型参数初始化可复现

    # ---- 数据 ----
    X, y = load_dataset(limit=args.limit)
    for c, name in enumerate(CLASSES):
        print(f"[数据] {name}: {int((y == c).sum())} 张, 标签={c}")
    Xtr, ytr, Xte, yte = split_train_test(X, y, args.test_ratio)
    print(f"[划分] 训练 {len(Xtr)} 张 / 测试 {len(yte)} 张 "
          f"(每类 {int(len(Xte) / len(CLASSES))} 张测试)")

    # ---- 模型（LeNet-5 风格，猫狗二分类）----
    model = SimpleCNN(num_classes=len(CLASSES), input_size=IMG_SIZE, in_channels=3)
    n_params = sum(p.size for l in model.parameters() for p in l.params.values())
    print(f"[模型] SimpleCNN  参数量 {n_params:,}  "
          f"输入 [B,3,{IMG_SIZE},{IMG_SIZE}] -> logits [B,{len(CLASSES)}]")

    # ---- 训练 ----
    t0 = time.time()
    train(model, Xtr, ytr, Xte, yte,
          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    print(f"\n[完成] 权重已保存: {WEIGHTS_PATH}  总耗时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
