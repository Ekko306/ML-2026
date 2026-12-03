"""优化器：遍历各层的 params/grads 字典统一更新权重，CNN 与 RNN 共用。

来源：guide.md『一、3. 统一的优化器与训练循环』（optimizer.step()）。

PPT 第22页更新规则：  w := w - alpha * dw,  b := b - alpha * db
PPT 第27页 BP 实践要点：
    - 步长设置问题 -> lr 超参数
    - 权值与阈值的更新问题：BGD 还是 SGD？-> 本实现按 batch 更新（SGD）
    - 初始化为不同的小随机数 -> 由各层 __init__ 负责随机初始化
注：Adam 为 guide.md 指定组件（『optimizers.py # SGD, Adam优化器』），PPT 未涉及。
"""

import numpy as np


def clip_grad_norm(layers, max_norm=5.0):
    """全局梯度范数裁剪（按比例缩放所有梯度，使整体 L2 范数不超过 max_norm）。

    来源：guide.md『二、3. RNN 的 BPTT：连乘效应极易引发梯度消失或爆炸问题』
    —— 爆炸的标准对策；对 CNN 训练同样无害（范数不超阈值时不做任何事）。
    在 backward 之后、optimizer.step() 之前调用。
    """
    total = 0.0
    for layer in layers:
        for g in layer.grads.values():
            total += float(np.sum(g * g))
    norm = float(np.sqrt(total))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for layer in layers:
            for g in layer.grads.values():
                g *= scale
    return norm


class SGD:
    """随机梯度下降：w := w - lr * dw —— 更新规则来源：PPT 第22页；BGD/SGD 选择来源：PPT 第27页"""

    def __init__(self, layers, lr=0.01):
        self.layers = layers if isinstance(layers, (list, tuple)) else [layers]
        self.lr = lr

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def step(self):
        for layer in self.layers:
            for name in layer.params:
                layer.params[name] -= self.lr * layer.grads[name]


class Adam:
    """Adam：一阶/二阶矩自适应学习率 —— 来源：guide.md『SGD, Adam优化器』（PPT 未涉及，对 BPTT 稀疏梯度更稳）。

    m = beta1*m + (1-beta1)*g            一阶矩（动量）
    v = beta2*v + (1-beta2)*g^2          二阶矩（梯度平方滑动平均）
    m~ = m/(1-beta1^t), v~ = v/(1-beta2^2)  偏差修正
    w  := w - lr * m~ / (sqrt(v~) + eps)
    """

    def __init__(self, layers, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.layers = layers if isinstance(layers, (list, tuple)) else [layers]
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        # 每层每参数维护独立的 m、v
        self.m = {id(l): {} for l in self.layers}
        self.v = {id(l): {} for l in self.layers}

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def step(self):
        self.t += 1
        for layer in self.layers:
            key = id(layer)
            for name, g in layer.grads.items():
                if name not in self.m[key]:
                    self.m[key][name] = np.zeros_like(g)
                    self.v[key][name] = np.zeros_like(g)
                m = self.m[key][name]
                v = self.v[key][name]
                m[:] = self.beta1 * m + (1 - self.beta1) * g
                v[:] = self.beta2 * v + (1 - self.beta2) * g * g
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                layer.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
