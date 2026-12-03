"""models: 模型组装（继承 BaseLayer，组合差异化网络层）。

来源：principle.md 项目结构 / guide.md『三、推荐的Python代码架构设计』：
    simple_cnn.py # 继承BaseLayer，组合Conv2D, ReLU, Flatten
    simple_rnn.py # 继承BaseLayer，组合RNNCell, Tanh
"""

from .simple_cnn import SimpleCNN
from .simple_rnn import SimpleSeq2Seq

__all__ = ["SimpleCNN", "SimpleSeq2Seq"]
