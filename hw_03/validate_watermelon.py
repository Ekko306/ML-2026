# -*- coding: utf-8 -*-
"""validate_watermelon.py —— 用西瓜数据集 2.0 复现 PPT 的计算，验证实现正确性

对应 PPT：
- p8-12：西瓜数据集 2.0，逐属性计算信息增益（期望输出：色泽 0.109 / 根蒂 0.143 /
  敲声 0.141 / 纹理 0.382 / 脐部 0.289 / 触感 0.006，最优划分属性 = 纹理）
- p15：把"编号"也当属性时 Gain(编号)=0.998 最大，演示信息增益对取值数多属性的偏好
- p14：用 tree_core 的决策树在西瓜数据上拟合并打印学得的树
"""
import numpy as np
from tree_core import entropy, DecisionTree

# ---------------- 西瓜数据集 2.0（PPT p8） ----------------
COLUMNS = ['色泽', '根蒂', '敲声', '纹理', '脐部', '触感']
DATA = [
    # 色泽   根蒂   敲声   纹理   脐部   触感   好瓜
    ['青绿', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 1],
    ['乌黑', '蜷缩', '沉闷', '清晰', '凹陷', '硬滑', 1],
    ['乌黑', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 1],
    ['青绿', '蜷缩', '沉闷', '清晰', '凹陷', '硬滑', 1],
    ['浅白', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 1],
    ['青绿', '稍蜷', '浊响', '清晰', '稍凹', '软粘', 1],
    ['乌黑', '稍蜷', '浊响', '稍糊', '稍凹', '软粘', 1],
    ['乌黑', '稍蜷', '浊响', '清晰', '稍凹', '硬滑', 1],
    ['乌黑', '稍蜷', '沉闷', '稍糊', '稍凹', '硬滑', 0],
    ['青绿', '硬挺', '清脆', '清晰', '平坦', '软粘', 0],
    ['浅白', '硬挺', '清脆', '模糊', '平坦', '硬滑', 0],
    ['浅白', '蜷缩', '浊响', '模糊', '平坦', '软粘', 0],
    ['青绿', '稍蜷', '浊响', '稍糊', '凹陷', '硬滑', 0],
    ['浅白', '稍蜷', '沉闷', '稍糊', '凹陷', '硬滑', 0],
    ['乌黑', '稍蜷', '浊响', '清晰', '稍凹', '软粘', 0],
    ['浅白', '蜷缩', '浊响', '模糊', '平坦', '硬滑', 0],
    ['青绿', '蜷缩', '沉闷', '稍糊', '稍凹', '硬滑', 0],
]


def multi_branch_gain(labels, attr):
    """离散属性多分支信息增益 Gain(D,a) = Ent(D) - Σ (|D^v|/|D|)·Ent(D^v)（PPT p7）
    attr: list，第 i 个样本在属性 a 上的取值；labels: 0/1 类别"""
    labels = np.asarray(labels)
    ent_d = entropy(labels)
    total = len(labels)
    weighted = 0.0
    for v in set(attr):
        sub = labels[np.asarray(attr) == v]
        weighted += len(sub) / total * entropy(sub)
    return ent_d - weighted


def main():
    labels = [row[-1] for row in DATA]
    print(f"Ent(D) = {entropy(labels):.3f}   (PPT p11 期望 0.998)\n")

    # ---- 复现 p12 的增益汇总表 ----
    print("各属性信息增益（PPT p12 期望值在括号中）：")
    expected = {'色泽': 0.109, '根蒂': 0.143, '敲声': 0.141,
                '纹理': 0.382, '脐部': 0.289, '触感': 0.006}
    gains = {}
    for i, name in enumerate(COLUMNS):
        attr = [row[i] for row in DATA]
        g = multi_branch_gain(labels, attr)
        gains[name] = g
        print(f"  Gain(D, {name}) = {g:.3f}   (期望 {expected[name]})")

    best = max(gains, key=gains.get)
    print(f"\n最优划分属性 = {best}（PPT 期望：纹理）")
    assert abs(gains['纹理'] - 0.382) < 0.005 and best == '纹理'

    # ---- 复现 p15：信息增益对取值数目多的属性有偏好 ----
    ids = list(range(1, 18))                       # 把"编号"当作属性
    print(f"\nGain(D, 编号) = {multi_branch_gain(labels, ids):.3f}"
          f"   (PPT p15 期望 0.998 —— 编号把每个样本单独分开，增益虚高)")

    # ---- 用实现的决策树拟合西瓜数据（对应 p14 的树） ----
    print("\n用 tree_core.DecisionTree(criterion='gain') 拟合西瓜数据集：")
    # 类别取值编码为整数（0,1,2...），供二分阈值划分使用
    X, feature_names = [], []
    for i, name in enumerate(COLUMNS):
        values = sorted({row[i] for row in DATA})
        code = {v: k for k, v in enumerate(values)}
        X.append([code[row[i]] for row in DATA])
        feature_names.append(f"{name}({','.join(values)})")
    X = np.array(X).T
    tree = DecisionTree(criterion='gain', max_depth=6).fit(X, labels)
    tree.print_tree(feature_names=feature_names, max_depth=6)
    acc = np.mean(tree.predict(X) == np.array(labels))
    print(f"训练集精度 = {acc:.3f}")

    print("\n全部验证通过 ✔")


if __name__ == '__main__':
    main()
