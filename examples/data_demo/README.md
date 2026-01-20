# Introduction
The examples in this folder try to demonstrate some common usage of data-related modules of Qlib

## 测试功能
展示数据模块的可序列化与复用能力，包括缓存到磁盘和内存复用两种方式。

## 目标/达成能力
- 避免重复数据处理，缩短实验耗时
- 验证 `DataHandler` 的可序列化与可复用特性

## 主要流程与输入输出
1. 运行 `data_cache_demo.py` 演示处理结果持久化到磁盘并复用
2. 运行 `data_mem_resuse_demo.py` 演示内存中复用处理结果
3. 输出：计时日志、复用前后耗时对比与任务结果记录
