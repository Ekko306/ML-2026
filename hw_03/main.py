# -*- coding: utf-8 -*-
"""main.py —— BankMarketing 决策树实验入口

流程（模块①⑥）：加载数据 → 训练/验证切分 → 三种模型对比（无剪枝 / 预剪枝 / 后剪枝）
→ 在测试集上评估 Accuracy / Precision / Recall / F1 / 混淆矩阵 → 打印树结构

用法：
    python main.py                          # 默认 small 数据集 + ID3 信息增益准则
    python main.py --data full              # 全量数据
    python main.py --criterion gini         # CART 基尼指数
    python main.py --criterion gain_ratio   # C4.5 增益率

数据说明（readme.txt）：
- 预测银行电话营销后客户是否订阅定期存款（二分类，正类 y=1 比例约 11%，类别不平衡）
- duration 特征有标签泄漏问题（通话结束后才可知），保留仅用于课堂 benchmark
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.setrecursionlimit(100000)          # 未剪枝的树可能很深

from tree_core import DecisionTree, evaluate, print_metrics

DATA_DIR = Path(__file__).parent / 'dataset' / 'BankMarketing' / 'processed_data'


# ==================== 模块①：数据加载 ====================
def load_data(tag):
    """tag: 'small' 或 'full'。全量文件无后缀，small 带 _small 后缀"""
    suffix = '_small' if tag == 'small' else ''

    def X(name):
        return pd.read_csv(DATA_DIR / f'{name}{suffix}.csv').values.astype(float)

    def y(name):
        return pd.read_csv(DATA_DIR / f'{name}{suffix}.csv')['y'].values.astype(int)

    return X('X_train'), y('y_train'), X('X_test'), y('y_test')


def main():
    parser = argparse.ArgumentParser(description='BankMarketing 决策树实验')
    parser.add_argument('--data', choices=['small', 'full'], default='small',
                        help='small=10%%子集(3295条), full=全量(32950条)')
    parser.add_argument('--criterion', choices=['gain', 'gain_ratio', 'gini'],
                        default='gain',
                        help='划分准则: gain=ID3 / gain_ratio=C4.5 / gini=CART')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='从训练集中划出的验证集比例（用于剪枝判定，对应 PPT 表4.2）')
    parser.add_argument('--print_depth', type=int, default=3,
                        help='打印树的最大深度')
    args = parser.parse_args()

    # ---------- ① 加载 ----------
    X_train, y_train, X_test, y_test = load_data(args.data)
    feat_names = list(pd.read_csv(
        DATA_DIR / f"X_train{'_small' if args.data == 'small' else ''}.csv",
        nrows=0).columns)
    n_feat = X_train.shape[1]
    pos_rate = y_train.mean()
    print(f"数据集: {args.data} | 训练 {X_train.shape} | 测试 {X_test.shape}")
    print(f"正类(y=1, 订阅)占比 = {pos_rate:.2%}  ← 类别不平衡，仅看 Accuracy 会虚高")

    # ---------- 训练/验证切分（剪枝需要验证集，对应 PPT 表4.2 的做法） ----------
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y_train))
    n_val = int(len(y_train) * args.val_ratio)
    val_idx, fit_idx = idx[:n_val], idx[n_val:]
    X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]
    print(f"训练集 {X_fit.shape[0]} 条 + 验证集 {X_val.shape[0]} 条"
          f"（验证集仅用于剪枝判定）\n")

    common = dict(criterion=args.criterion)
    results = {}

    # ---------- ③ 模型一：无剪枝（完整生长，对应 PPT p20 图4.5） ----------
    t0 = time.time()
    tree_full = DecisionTree(**common).fit(X_fit, y_fit)
    t_full = time.time() - t0
    results['无剪枝（完整生长）'] = (tree_full, t_full)

    # ---------- ③④ 模型二：预剪枝（对应 PPT p21-25） ----------
    t0 = time.time()
    tree_pre = DecisionTree(pre_prune=True, **common).fit(X_fit, y_fit, X_val, y_val)
    t_pre = time.time() - t0
    results['预剪枝'] = (tree_pre, t_pre)

    # ---------- ③⑤ 模型三：后剪枝（对应 PPT p26-30） ----------
    t0 = time.time()
    tree_post = DecisionTree(**common).fit(X_fit, y_fit)
    tree_post.post_prune(X_val, y_val)
    t_post = time.time() - t0
    results['后剪枝'] = (tree_post, t_post)

    # ---------- ⑥ 评估对比 ----------
    for name, (tree, t) in results.items():
        print("=" * 60)
        print(f"模型: {name}   准则: {args.criterion}")
        print(f"叶结点数 = {tree.root.n_leaves()}   树深度 = {tree.depth()}"
              f"   训练耗时 = {t:.2f}s")
        print_metrics('训练集', evaluate(y_fit, tree.predict(X_fit)))
        print_metrics('验证集', evaluate(y_val, tree.predict(X_val)))
        print_metrics('测试集', evaluate(y_test, tree.predict(X_test)))

    # ---------- 保存训练好的模型 ----------
    MODELS_DIR = Path(__file__).parent / 'models'
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f'dt_{args.data}_{args.criterion}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump({'criterion': args.criterion,
                     'feature_names': feat_names,
                     'trees': {name: t for name, (t, _) in results.items()}}, f)
    print(f"\n模型已保存到: {model_path}")
    print("加载与预测: m = pickle.load(open(r'%s','rb')); "
          "y_pred = m['trees']['预剪枝'].predict(X_test)" % model_path)

    # ---------- 树结构（节选） ----------
    print("\n" + "=" * 60)
    for name in ['预剪枝', '后剪枝']:
        print(f"\n{name} 学得的树（前 {args.print_depth} 层）:")
        results[name][0].print_tree(feature_names=feat_names, max_depth=args.print_depth)

    print("\n注: 连续特征已归一化、离散特征已 one-hot；duration 特征存在标签泄漏，"
          "结论仅用于课堂实验。")


if __name__ == '__main__':
    main()
