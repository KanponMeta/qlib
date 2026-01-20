# LightGBM hyperparameter

## Alpha158
First terminal
```
optuna create-study --study LGBM_158 --storage sqlite:///db.sqlite3
optuna-dashboard --port 5000 --host 0.0.0.0 sqlite:///db.sqlite3
```
Second terminal
```
python hyperparameter_158.py
```

## Alpha360
First terminal
```
optuna create-study --study LGBM_360 --storage sqlite:///db.sqlite3
optuna-dashboard --port 5000 --host 0.0.0.0 sqlite:///db.sqlite3
```
Second terminal
```
python hyperparameter_360.py
```

## 测试功能
使用 Optuna 对 LightGBM 在 Alpha158/Alpha360 数据集上的超参数进行搜索与可视化。

## 目标/达成能力
- 自动化调参并记录试验结果
- 提供可视化看板便于对比参数组合效果

## 主要流程与输入输出
1. 启动 Optuna study 与 dashboard
2. 运行对应 `hyperparameter_*.py` 脚本进行搜索
3. 输出：SQLite 实验库、调参日志与 dashboard 展示
