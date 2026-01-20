# contrib/model 模型清单与文档整理说明

本文用于统一整理 `qlib/contrib/model` 下的模型文件与编写规范。

## 模型文件分类

### 经典/树模型
- `qlib/contrib/model/linear.py`
- `qlib/contrib/model/gbdt.py`
- `qlib/contrib/model/xgboost.py`
- `qlib/contrib/model/catboost_model.py`
- `qlib/contrib/model/double_ensemble.py`
- `qlib/contrib/model/highfreq_gdbt_model.py`

### 通用/基础神经网络与时序模型
- `qlib/contrib/model/pytorch_nn.py`
- `qlib/contrib/model/pytorch_general_nn.py`
- `qlib/contrib/model/pytorch_lstm.py`
- `qlib/contrib/model/pytorch_gru.py`
- `qlib/contrib/model/pytorch_alstm.py`
- `qlib/contrib/model/pytorch_lstm_ts.py`
- `qlib/contrib/model/pytorch_gru_ts.py`
- `qlib/contrib/model/pytorch_alstm_ts.py`
- `qlib/contrib/model/pytorch_tcn.py`
- `qlib/contrib/model/pytorch_tcn_ts.py`
- `qlib/contrib/model/pytorch_transformer.py`
- `qlib/contrib/model/pytorch_transformer_ts.py`
- `qlib/contrib/model/pytorch_localformer.py`
- `qlib/contrib/model/pytorch_localformer_ts.py`

### 结构化/注意力/图与概念模型
- `qlib/contrib/model/pytorch_gats.py`
- `qlib/contrib/model/pytorch_gats_ts.py`
- `qlib/contrib/model/pytorch_hist.py`
- `qlib/contrib/model/pytorch_igmtf.py`
- `qlib/contrib/model/pytorch_krnn.py`
- `qlib/contrib/model/pytorch_sandwich.py`
- `qlib/contrib/model/pytorch_sfm.py`
- `qlib/contrib/model/pytorch_tabnet.py`

### 对抗/迁移/元学习与路由类
- `qlib/contrib/model/pytorch_add.py`
- `qlib/contrib/model/pytorch_adarnn.py`
- `qlib/contrib/model/pytorch_tcts.py`
- `qlib/contrib/model/pytorch_tra.py`

## 实施步骤（高层）
1. 逐个文件整理模型结构、关键模块与训练/推理流程，抽取核心机制（如注意力、路由、对抗、迁移、样本重权、特征选择等）。
2. 为每个文件在文件头部插入“实现原理”详细说明，确保与当前代码一致、术语准确。
3. 保持代码与接口不变，仅新增文档字符串；不改变已有注释、类/函数顺序。
4. 若某文件同时包含多个模型类，在单一 docstring 中分小节说明各模型的角色与关系。

## 备注
- `tcn.py` 与 `pytorch_utils.py` 为基础组件/工具，不是模型主体。