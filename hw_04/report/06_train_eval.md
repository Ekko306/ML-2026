# 实验报告（六）：训练与评估流程 —— cnn_train.py / cnn_eval.py

> 代码位置：`trains/cnn_train.py`（第四步：训练 + 权重保存）、`trains/cnn_eval.py`（第五步：测试集评估 / 单张推理）
> 依据：guide.md『统一的优化器与训练循环』；PPT 第26页批量平均损失、第27页 BP 实践要点
> （训练循环五步的数学细节见报告四，本报告只讲流程与设计取舍）

## 1. 总览：两个脚本的分工

```
cnn_train.py（离线训练，产出 weights/cnn.npz）
    加载数据(缓存) → 分层划分 8:2 → 训练循环 → 每轮评估 → 只存最优权重
cnn_eval.py（在线验证）
    同种子复现测试集 → 重建同结构模型 → 加载权重 → 整体精度/混淆矩阵 或 单张推理
```

两个脚本通过 `weights/cnn.npz` 与**固定随机种子**衔接：评估端能精确复现训练时用的那 280 张测试图，因此评估精度与训练日志中的 test acc 可直接对比。

## 2. 训练流程（cnn_train.py）

### 2.1 五个阶段

| 阶段 | 函数 | 处理方式 |
|---|---|---|
| ① 数据加载 | `load_dataset()` | 优先读 `cnn_cache_64.npz` 缓存（uint8、二次运行免解码 1400 张图）；首次从磁盘逐张 RGB→64×64→CHW，损坏图跳过计数；`--limit N` 调试模式只取每类前 N 张且不写缓存 |
| ② 划分 | `split_train_test()` | 每类内部 shuffle 后切 80%/20%，固定种子 42 → 训练 1120（每类 560）/ 测试 280（每类 140），两类恒 1:1 |
| ③ 组装 | `main()` | `SimpleCNN(2, 64, 3)` + 打印参数量；`np.random.seed(42)` 使权重初始化可复现 |
| ④ 训练循环 | `train()` | 见 2.2 |
| ⑤ 保存 | `save_weights()` | 仅当测试精度创新高时写 `weights/cnn.npz`（早停思想） |

### 2.2 训练循环：Epoch → Batch → 五步

每 epoch 先 `rng.permutation` 打乱训练集（打乱顺序但不打乱标签对应），再按 batch 执行统一循环（guide.md『Epoch -> Batch -> Forward -> Backward -> Step』）：

```python
logits = model.forward(x)              # x 已 /255 归一化
loss   = loss_fn.forward(logits, yb)   # 交叉熵，batch 平均（第26页）
opt.zero_grad()
model.backward(loss_fn.backward())     # 逆序写 grads（报告四）
opt.step()                             # Adam 更新（第27页按 batch 更新）
```

每轮结束统计 train loss / train acc，再对测试集整体评估一次并打印日志（loss、train acc、test acc、best、耗时）。

### 2.3 关键设计决策

| 决策 | 做法 | 理由 |
|---|---|---|
| 超参数 | epochs=20, batch_size=32, lr=1e-3, Adam | 第27页"按 batch 更新"；Adam 在本项目两者中作为 CNN 的选择（guide.md 指定组件） |
| 三处固定种子 | 划分 SEED=42 / 初始化 np.random.seed / epoch shuffle rng | 全流程可复现：任何人重跑得到同一划分、同一初始权重、同一 batch 顺序 |
| 归一化时机 | 缓存存 uint8 原值，取 batch 时才 `/255` | 缓存体积减半（0-255 整数够用）；训练/评估口径一致 |
| 过拟合对策 | 只保存 test acc 最高的权重（第27页过拟合问题的早停式落实） | 训练 acc 上升而 test acc 回落时，磁盘上始终是最优一版 |
| train/eval 开关 | `model.train() / model.eval()` | 当前层无 Dropout/BN 时不改变行为，为结构扩展预留 |

## 3. 评估流程（cnn_eval.py）

### 3.1 测试集整体评估（默认模式）

三步：

1. **复现测试集**：`load_dataset()` + `split_train_test()`（同一 SEED=42）→ 与训练时逐张一致的 280 张测试图；
2. **加载权重**：构建同结构 `SimpleCNN` → `load_weights()` 按 npz 键名把数组装回各层 `params`；
3. **评估**：batch=64 批量 `forward` → `pred = argmax(logits)`（guide.md：置信度最大者即分类结果）→ 输出总精度 + 混淆矩阵（行=真实、列=预测）+ 每类精度。

混淆矩阵比单一精度多给出两类信息：猫/狗各自被误判成对方的比例（区分"两类都准"与"偏向一类"）。

### 3.2 单张图片推理（`--image 路径`）

预处理与训练完全同构：PIL 打开 → RGB → 64×64 → HWC 转 CHW → `/255` → forward → `softmax` 把 logits 转成概率**仅用于展示置信度**（如 `cat 87.3%  dog 12.7%`）；分类判定本身只看 argmax——Softmax 已内含在交叉熵里（报告一 2.4），推理端再算一次只为可读性。

## 4. 权重保存与加载格式

`weights/cnn.npz` 的键名规则（保存与加载共用同一命名，天然对称）：

```
layer{i}_{层类型}_{参数名}   如 layer0_Conv2D_W、layer10_FullConnect_b
label_map   = [cat, dog]     标签映射元信息
input_size  = 64             输入尺寸元信息
```

按"层序号 + 类型 + 参数名"索引，重建同结构模型后逐键装回即可；`label_map/input_size` 让评估脚本不依赖训练脚本内的常量也能正确解码输出。

## 5. 小结

训练脚本把"数据 → 划分 → 训练 → 存优"压成一条可复现流水线：三处固定种子保证重跑一致，uint8 缓存 + 用时归一化兼顾体积与口径，测试精度创新高才落盘落实第27页过拟合对策。评估脚本用同一种子复现测试集、同结构模型装回权重，实现与训练日志可对比的验证，并提供从混淆矩阵（整体）到置信度（单张）两级诊断——训练与评估之间的全部契约只有两个：`cnn.npz` 的键名规则和 SEED=42。
