"""损失函数：独立于网络结构的"计分规则"，CNN 与 RNN 直接复用。

来源：guide.md『一、2. 统一的激活函数与损失函数（如MSE, CrossEntropy）』。

PPT 第22页 交叉熵公式（二分类）：
    L(a, y) = -(y*log(a) + (1-y)*log(1-a))
    dL/da   = -y/a + (1-y)/(1-a)
（配合 Sigmoid 输出时 dL/dz = a - y，即 PPT 第22页链式法则结果）

多分类交叉熵：
    来源：guide.md『调整二：配合分类专用的损失函数…交叉熵损失内部已经自动
    包含了 Softmax 操作，网络最后一层直接输出原始的 Logits 即可』；
    数学基础为 PPT 第22页二分类交叉熵的多分类推广；
    除以 batch 对应 PPT 第26页 E(W,b) = (1/m) Σ L(y_i, x_i) 的平均损失。

均方误差：
    来源：guide.md『losses.py # MSE, CrossEntropy损失函数』（回归任务标准损失）。
"""

import numpy as np


class MSELoss:
    """均方误差：L = mean((pred - target)^2) —— 来源：guide.md『MSE, CrossEntropy损失函数』（回归）"""

    def __call__(self, pred, target):
        return self.forward(pred, target)

    def forward(self, pred, target):
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        self.diff = pred - target
        return float(np.mean(self.diff ** 2))

    def backward(self):
        """返回 dL/dpred = 2(pred - y) / 元素总数"""
        return 2.0 * self.diff / self.diff.size


class BinaryCrossEntropyLoss:
    """二分类交叉熵 —— 公式来源：PPT 第22页 L(a,y) = -(y log a + (1-y) log(1-a))，输入须为 Sigmoid 后的 (0,1) 概率。"""

    def __call__(self, a, y):
        return self.forward(a, y)

    def forward(self, a, y):
        a = np.asarray(a, dtype=np.float64).clip(1e-12, 1 - 1e-12)
        y = np.asarray(y, dtype=np.float64)
        self.a, self.y = a, y
        return float(-np.mean(y * np.log(a) + (1 - y) * np.log(1 - a)))

    def backward(self):
        """dL/da = (-y/a + (1-y)/(1-a)) / batch"""
        return (-self.y / self.a + (1 - self.y) / (1 - self.a)) / self.a.size


class CrossEntropyLoss:
    """多分类交叉熵（含 Softmax）—— 来源：guide.md『调整二：交叉熵内部已含 Softmax，
    网络直接输出 logits』；除以 batch 对应 PPT 第26页 E = (1/m)ΣL 的平均损失。
    前向（数值稳定）：先减去每行最大值再取 exp，避免溢出。
    反向（经典结论）：dL/dz = (softmax(z) - onehot(y)) / batch。
    """

    def __call__(self, logits, target):
        return self.forward(logits, target)

    def forward(self, logits, target):
        logits = np.asarray(logits, dtype=np.float64)
        target = np.asarray(target)
        if target.ndim > 1:                      # 兼容 one-hot 标签
            target = target.argmax(axis=1)
        self.logits, self.target = logits, target
        self.n, self.c = logits.shape

        z = logits - logits.max(axis=1, keepdims=True)   # 平移防溢出
        exp = np.exp(z)
        self.probs = exp / exp.sum(axis=1, keepdims=True)
        p_true = self.probs[np.arange(self.n), target]
        return float(-np.mean(np.log(p_true + 1e-12)))

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(self.n), self.target] -= 1.0
        return grad / self.n
