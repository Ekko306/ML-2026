1. 分层实现功能
    project_root/
    ├── core/                  # 统一基础组件
    │   ├── tensor.py          # 基础张量类（含data, grad, 基础运算）
    │   ├── activations.py     # ReLU, Tanh等激活函数
    │   ├── losses.py          # MSE, CrossEntropy损失函数
    │   ├── optimizers.py      # SGD, Adam优化器
    │   └── base_layer.py      # 抽象基类 BaseLayer (forward, backward, update)
    │
    ├── layers/                # 差异化网络层实现
    │   ├── cnn_layers.py      # Conv2D, MaxPool2D, Flatten (实现空间滑动与梯度)
    │   └── rnn_layers.py      # VanillaRNN, LSTMCell (实现时间步递推与BPTT)
    │
    ├── models/                # 模型组装
    │   ├── simple_cnn.py      # 继承BaseLayer，组合Conv2D, ReLU, Flatten
    │   └── simple_rnn.py      # 继承BaseLayer，组合RNNCell, Tanh
    │
    └── train.py               # 统一的训练循环（Epoch -> Batch -> Forward -> Backward -> Step）
2. 最简化项目，只求抛出基本的功能
3. 完成每个层需要严格参考给的png图片的ppt资料，实现ppt 的要点
4. 第一轮：第一步，搭建core层（需要考虑RNN搭建的时候的复用情况），第二步搭建cnn的差异化网络layers，第三步组装CNN的模型models，帮我目标是实现图片识别猫狗，  第四步 对模型权重进行训练集训练（先不开始，先规划） 第五步 测试集验证效果
5. 第二轮：类似第一轮流程，实现RNN的文本翻译任务（最简化）