"""layers: 差异化网络层实现（CNN 与 RNN 的差异体现在 forward/backward 内部）。

来源：principle.md 项目结构 / guide.md『三、推荐的Python代码架构设计』：
    cnn_layers.py # Conv2D, MaxPool2D, Flatten
    rnn_layers.py # VanillaRNN, LSTMCell
"""

from .cnn_layers import Conv2D, MaxPool2D, Flatten, FullConnect
from .rnn_layers import VanillaRNN, LSTMCell

__all__ = ["Conv2D", "MaxPool2D", "Flatten", "FullConnect",
           "VanillaRNN", "LSTMCell"]
