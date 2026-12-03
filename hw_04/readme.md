# 神经网络

## 结构
- CNN训练识别猫狗
- RNN最简化翻译任务

## 目录
- core  统一基础组件
- layers RNN和CNN差异网络层
- models 组装模型

- trains 执行训练和评估的代码
- weights 保存训练权重
- datasets数据集

## 运行指令

cnn
```
python .\trains\cnn_eval.py --image D:\cat\cat.195.jpg

 # 全部文件
python .\trains\cnn_eval.py --image

```

rnn

```
# 候选词 hw_04\datasets\rnn_translation\vocab.txt
python trains/rnn_eval.py --text "very good" 

python trains/rnn_eval.py
```