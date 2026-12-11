# -*- coding: utf-8 -*-
"""tree_core.py —— 决策树核心实现（对应《第三章 决策树》PPT）

- 不纯度指标：信息熵 Ent(D)、Gini(D)                    （PPT p6-7, p16）
- 划分准则：信息增益(ID3) / 增益率(C4.5) / 基尼指数(CART)
  划分方式：二分阈值 "a <= t"，即 C4.5 连续值二分法 T_a = {(a^i + a^(i+1))/2}（PPT p31）
- 预剪枝：划分前用验证集精度判定，精度无提升则禁止划分    （PPT p21-25）
- 后剪枝：先生成完整树，自底向上用验证集精度替换子树为叶  （PPT p26-30）
"""
import numpy as np


# ==================== 模块②：不纯度指标 ====================
def entropy(y):
    """信息熵 Ent(D) = -Σ pk·log2(pk)，熵越小纯度越高（PPT p7）"""
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def gini(y):
    """基尼值 Gini(D) = 1 - Σ pk²，随机抽两样本类别不一致的概率（PPT p16）"""
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p ** 2))


def _row_impurity(counts, kind='entropy'):
    """按行向量化的不纯度：counts 形状 (m, K)，每行是一个子集的各类样本数。
    kind='entropy' 算信息熵，kind='gini' 算基尼值。"""
    p = counts / counts.sum(axis=1, keepdims=True)
    if kind == 'gini':
        return 1.0 - np.sum(p ** 2, axis=1)
    logp = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(p * logp, axis=1)


IMPURITY = {'gain': entropy, 'gain_ratio': entropy, 'gini': gini}


class Node:
    """决策树结点：内部结点持有一个二分测试 (feature <= threshold)，叶结点持有 label"""
    __slots__ = ('feature', 'threshold', 'left', 'right', 'label', 'depth',
                 'n_samples', 'dist')

    def __init__(self, depth=0):
        self.feature = None      # 划分特征下标
        self.threshold = None    # 划分阈值 t（<= t 走左分支）
        self.left = None
        self.right = None
        self.label = None        # 叶结点类别（多数类）
        self.depth = depth
        self.n_samples = 0
        self.dist = None         # 该结点样本的类别分布

    @property
    def is_leaf(self):
        # 内部结点也保有 label（多数类，供剪枝替换叶结点使用），故以是否有子树判断
        return self.left is None

    def n_leaves(self):
        if self.is_leaf:
            return 1
        return self.left.n_leaves() + self.right.n_leaves()


# ==================== 模块③④：树构建（含预剪枝） ====================
class DecisionTree:
    """二分阈值决策树。

    criterion:
        'gain'       信息增益最大          —— ID3 准则（PPT p7）
        'gain_ratio' 信息增益率最大        —— C4.5 准则（PPT p15）
        'gini'       基尼指数最小          —— CART 准则（PPT p16-17）
    pre_prune:
        True 时 fit 需传入验证集，划分前判定验证精度是否提升（PPT p21-23）
    """

    def __init__(self, criterion='gain', max_depth=None, min_samples_split=2,
                 pre_prune=False):
        assert criterion in IMPURITY, f"未知准则: {criterion}"
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.pre_prune = pre_prune
        self.root = None
        self.classes_ = None

    # ---------- 训练 ----------
    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        # 类别编码为 0..K-1，便于向量化计数
        y_enc = np.searchsorted(self.classes_, y)
        Xv = yv = None
        if self.pre_prune:
            assert X_val is not None and y_val is not None, \
                "预剪枝需要验证集: fit(X, y, X_val, y_val)"
            Xv = np.asarray(X_val, dtype=float)
            yv = np.searchsorted(self.classes_, np.asarray(y_val))
        self.root = self._build(X, y_enc, 0, Xv, yv)
        return self

    def _majority(self, y_enc):
        return int(np.argmax(np.bincount(y_enc, minlength=len(self.classes_))))

    def _build(self, X, y_enc, depth, Xv, yv):
        node = Node(depth)
        node.n_samples = len(y_enc)
        node.dist = np.bincount(y_enc, minlength=len(self.classes_)).tolist()
        node.label = self._majority(y_enc)

        # ---- 停止条件：纯结点 / 达到最大深度 / 样本数不足 ----
        if len(node.dist) == 1 or node.dist.count(0) == len(node.dist) - 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if node.n_samples < self.min_samples_split:
            return node

        # ---- 选择最优二分划分 ----
        feat, thr, gain = self._best_split(X, y_enc)
        if feat is None or gain <= 1e-12:      # 无可用划分
            return node

        # ---- 预剪枝（PPT p21-23）：划分后验证精度无提升 => 禁止划分 ----
        if self.pre_prune and Xv is not None and len(yv) > 0:
            acc_leaf = float(np.mean(yv == node.label))
            vm = Xv[:, feat] <= thr
            ml = self._majority(y_enc[X[:, feat] <= thr])
            mr = self._majority(y_enc[X[:, feat] > thr])
            acc_split = float(np.mean(yv[vm] == ml)) if vm.any() else 0.0
            acc_split += float(np.mean(yv[~vm] == mr)) if (~vm).any() else 0.0
            if acc_split <= acc_leaf:          # 精度无提升（含下降），标记为叶结点
                return node

        lm = X[:, feat] <= thr
        node.feature, node.threshold = feat, float(thr)
        vm = Xv[:, feat] <= thr if Xv is not None else None   # 验证样本按同一阈值路由
        node.left = self._build(X[lm], y_enc[lm], depth + 1,
                                Xv[vm] if Xv is not None else None,
                                yv[vm] if yv is not None else None)
        node.right = self._build(X[~lm], y_enc[~lm], depth + 1,
                                 Xv[~vm] if Xv is not None else None,
                                 yv[~vm] if yv is not None else None)
        return node

    def _best_split(self, X, y_enc):
        """遍历每个特征，扫描相邻取值的中点作为候选阈值（PPT p31 的 T_a），
        用前缀类别计数向量化计算每个候选点的加权不纯度。"""
        n, d = X.shape
        impurity_fn = IMPURITY[self.criterion]
        kind = 'gini' if self.criterion == 'gini' else 'entropy'
        base = impurity_fn(y_enc)
        K = len(self.classes_)
        best_gain, best_feat, best_thr = 0.0, None, None

        for f in range(d):
            order = np.argsort(X[:, f], kind='mergesort')
            xs, ys = X[order, f], y_enc[order]
            idx = np.nonzero(xs[1:] != xs[:-1])[0] + 1   # 候选左子集大小
            if idx.size == 0:
                continue
            # 前缀类别计数：w_left[i, k] = 前 idx[i] 个样本中类别 k 的数量
            w_left = np.empty((idx.size, K))
            totals = np.empty(K)                       # 全量各类计数
            for k in range(K):
                c = np.cumsum(ys == k)
                w_left[:, k] = c[idx - 1]
                totals[k] = c[-1]
            n_left = idx.astype(float)
            n_right = n - n_left
            counts_left, counts_right = w_left, totals - w_left

            child_imp = (n_left / n) * _row_impurity(counts_left, kind) \
                      + (n_right / n) * _row_impurity(counts_right, kind)
            gains = base - child_imp

            if self.criterion == 'gain_ratio':            # C4.5：增益除以固有值 IV
                p = n_left / n
                iv = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
                gains = np.where(iv > 1e-12, gains / iv, 0.0)

            j = int(np.argmax(gains))
            if gains[j] > best_gain:
                best_gain = gains[j]
                best_feat = f
                best_thr = (xs[idx[j] - 1] + xs[idx[j]]) / 2.0   # 相邻取值的中点

        return best_feat, best_thr, best_gain

    # ---------- 预测 ----------
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.classes_[self._predict_subtree(self.root, X)]

    def _predict_subtree(self, node, X):
        if node.is_leaf or len(X) == 0:
            return np.full(len(X), node.label, dtype=int)
        lm = X[:, node.feature] <= node.threshold
        out = np.empty(len(X), dtype=int)
        out[lm] = self._predict_subtree(node.left, X[lm])
        out[~lm] = self._predict_subtree(node.right, X[~lm])
        return out

    # ---------- 模块⑤：后剪枝（PPT p26-30） ----------
    def post_prune(self, X_val, y_val):
        """自底向上考察每个内部结点：若替换为叶结点后验证精度提升，则剪枝。
        注意与 PPT p28 一致——精度不变不剪，只有严格提升才剪。"""
        yv = np.searchsorted(self.classes_, np.asarray(y_val))
        Xv = np.asarray(X_val, dtype=float)
        self._post_prune(self.root, Xv, yv)
        return self

    def _post_prune(self, node, Xv, yv):
        if node.is_leaf or len(yv) == 0:
            return
        vm = Xv[:, node.feature] <= node.threshold
        self._post_prune(node.left, Xv[vm], yv[vm])      # 先处理左右子树（自底向上）
        self._post_prune(node.right, Xv[~vm], yv[~vm])
        acc_sub = float(np.mean(self._predict_subtree(node, Xv) == yv))
        acc_leaf = float(np.mean(yv == node.label))
        if acc_leaf > acc_sub:                            # 替换为叶结点能提升泛化性能
            node.left = node.right = None

    # ---------- 树的文本可视化 ----------
    def depth(self):
        def d(node):
            if node.is_leaf:
                return 1
            return 1 + max(d(node.left), d(node.right))
        return d(self.root)

    def print_tree(self, feature_names=None, max_depth=4):
        names = feature_names or [f"X[{i}]" for i in range(
            max((self._max_feat() or 0) + 1, 1))]

        def rec(node, indent):
            if node.depth > max_depth:
                return
            pad = '  ' + '│ ' * node.depth
            dist = '/'.join(str(c) for c in node.dist)
            if node.is_leaf:
                cls = self.classes_[node.label]
                print(f"{pad}叶结点 → 类别 = {cls}   (样本={node.n_samples}, 分布=[{dist}])")
            else:
                name = names[node.feature] if node.feature < len(names) else f"X[{node.feature}]"
                print(f"{pad}[{name} <= {node.threshold:.4f} ?]  "
                      f"(样本={node.n_samples}, 分布=[{dist}])")
                rec(node.left, indent + 1)
                rec(node.right, indent + 1)

        rec(self.root, 0)

    def _max_feat(self, node=None):
        node = node or self.root
        if node is None or node.is_leaf:
            return None
        lm = self._max_feat(node.left)
        rm = self._max_feat(node.right)
        cands = [node.feature] + [c for c in (lm, rm) if c is not None]
        return max(cands)


# ==================== 模块⑥：评估指标 ====================
def evaluate(y_true, y_pred, positive=1):
    """accuracy / precision / recall / F1 / 混淆矩阵（正类=1，即“订阅”）"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    fp = int(np.sum((y_true != positive) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred != positive)))
    tn = int(np.sum((y_true != positive) & (y_pred != positive)))
    acc = (tp + tn) / max(len(y_true), 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'accuracy': acc, 'precision': precision, 'recall': recall,
            'f1': f1, 'confusion': (tp, fp, fn, tn)}


def print_metrics(title, m):
    tp, fp, fn, tn = m['confusion']
    print(f"\n—— {title} ——")
    print(f"Accuracy  = {m['accuracy']:.4f}")
    print(f"Precision = {m['precision']:.4f}   Recall = {m['recall']:.4f}   F1 = {m['f1']:.4f}")
    print(f"混淆矩阵 [正类=1]:  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
