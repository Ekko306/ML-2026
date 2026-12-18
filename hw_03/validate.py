# -*- coding: utf-8 -*-
"""validate.py —— 加载已训练的决策树模型，在 BankMarketing 数据上验证效果

从 models/*.pkl（由 main.py 训练保存）加载三棵树（无剪枝 / 预剪枝 / 后剪枝），
在对应数据集（small/full，按文件名推断）的测试集上评估
Accuracy / Precision / Recall / F1 / 混淆矩阵，并汇总对比。

用法（在 hw_03 目录下）：
    python validate.py                                   # 默认加载 dt_small_gain.pkl
    python validate.py --model models/dt_small_gain.pkl  # 指定模型文件
    python validate.py --data full                       # 覆盖文件名推断的数据规模
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.setrecursionlimit(100000)

from main import load_data          # 复用 main.py 的数据加载逻辑
from tree_core import evaluate, print_metrics

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / 'models'


def main():
    parser = argparse.ArgumentParser(description='加载已训练决策树并验证')
    parser.add_argument('--model', type=str, default='dt_small_gain.pkl',
                        help='models/ 目录下的模型文件名或完整路径')
    parser.add_argument('--data', choices=['small', 'full'], default=None,
                        help='数据规模（默认按模型文件名 dt_<tag>_<criterion>.pkl 推断）')
    args = parser.parse_args()

    # ---------- 加载模型 ----------
    model_path = Path(args.model)
    if not model_path.exists():
        model_path = MODELS_DIR / args.model
    with open(model_path, 'rb') as f:
        m = pickle.load(f)

    criterion = m.get('criterion', '?')
    feat_names = m.get('feature_names', [])
    trees = m['trees']
    print(f"模型文件: {model_path}")
    print(f"划分准则: {criterion} | 特征数: {len(feat_names)} | 包含模型: {list(trees)}")

    # ---------- 加载数据（规模默认按文件名推断: dt_small_gain.pkl -> small） ----------
    tag = args.data or (model_path.stem.split('_')[1] if '_' in model_path.stem else 'small')
    X_train, y_train, X_test, y_test = load_data(tag)
    if X_test.shape[1] != len(feat_names):
        print(f"警告: 模型特征数 {len(feat_names)} 与数据特征数 {X_test.shape[1]} 不一致，"
              f"列顺序可能不匹配，结果不可信！")
    print(f"数据规模: {tag} | 训练 {X_train.shape} | 测试 {X_test.shape} | "
          f"测试正类占比 {y_test.mean():.2%}\n")

    # ---------- 逐模型评估 ----------
    rows = []
    for name, tree in trees.items():
        print("=" * 62)
        print(f"模型: {name}   叶结点数 = {tree.root.n_leaves()}   树深度 = {tree.depth()}")
        mt = evaluate(y_test, tree.predict(X_test))
        print_metrics('测试集', mt)
        mtr = evaluate(y_train, tree.predict(X_train))
        print_metrics('训练集（对比过拟合差距）', mtr)
        rows.append((name, mt))

    # ---------- 汇总对比（测试集） ----------
    print("\n" + "=" * 62)
    print(f"{'模型':<14}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}")
    for name, mt in rows:
        print(f"{name:<14}{mt['accuracy']:>10.4f}{mt['precision']:>11.4f}"
              f"{mt['recall']:>9.4f}{mt['f1']:>9.4f}")
    print(f"\n注: 正类 y=1（订阅）占比约 11%，类别不平衡——小数据集上 F1/Recall "
          f"比 Accuracy 更能反映对少数类的识别能力。")


if __name__ == '__main__':
    main()
