**训练：main.py**（4 个参数，产出 `models/dt_<data>_<criterion>.pkl`）

| 参数 | 类型/默认值 | 可选值 | 值之间的差异 |
|---|---|---|---|
| `--data` | 默认 `small` | `small` / `full` | `small`=10% 子集 3295 条，训练快；`full`=全量 32950 条，结果更稳但更慢 |
| `--criterion` | 默认 `gain` | `gain` / `gain_ratio` / `gini` | `gain`=ID3 信息增益；`gain_ratio`=C4.5 增益率（修正多取值特征偏好）；`gini`=CART 基尼指数 |
| `--val_ratio` | float，默认 `0.2` | 任意 0~1 小数 | 从训练集中划出多少做验证集——**仅供预剪枝/后剪枝判定用**，调大则剪枝判定数据多、fit 数据少 |
| `--print_depth` | int，默认 `3` | 任意整数 | 末尾打印树结构的前 N 层，只影响展示不影响训练 |

三种准则共用同一流程：每次运行都固定对比 无剪枝 / 预剪枝 / 后剪枝 三棵树，文件名随 data/criterion 组合变化（如 `--data full --criterion gini` → `dt_full_gini.pkl`）。

**验证：validate.py**（2 个参数，只读不训练）

| 参数 | 类型/默认值 | 可选值 | 值之间的差异 |
|---|---|---|---|
| `--model` | 默认 `dt_small_gain.pkl` | 任意 `models/` 下的 pkl 文件名（或完整路径） | 决定加载哪组已训练的树；pkl 内含 无剪枝/预剪枝/后剪枝 三棵树，全部逐一评估 |
| `--data` | 默认不填（`None`） | `small` / `full` / 不填 | 不填=按模型文件名第二段自动推断（`dt_full_gini.pkl`→full）；显式指定会覆盖推断，用于文件名不合规范时纠偏 |