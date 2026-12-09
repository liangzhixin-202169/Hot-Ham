---
name: hotham-aimlab-delivery
description: Prepare Hot-Ham dataset, training and band/DOS drafts from a registered checkout and run them in a configured environment.
---

# Hot-Ham 交付入口

从登记的源码版本读取 manifest，在独立工作目录生成配置、暂存文件和收集产物。AIMatterLab 0.3.8 可继续使用示例脚本内的 `inputfile`。本交付同时提供独立 JSON 配置入口，供运行端切换。文件端口、条件参数、默认值及命令见 [manifest](manifest.json) 和 [操作手册](manual.md)。

1. **hotham.datasets** 接收一个目录，保留材料和结构层级。按 DFT、表示、轨道、展开阶数及适用的截断、自旋设置选择生成器。检查输入结构数和样本类型，输出 `trainset.pth`。
2. **hotham.train** 接收 `trainset.pth`，可选 `testset.pth` 和续训用 `checkpoint.pth`。按实际数据和模型生成 YAML，固定 `prediction: 0`，以一个分布式进程运行。收集 `model/checkpoint/cp<epoch>.pth` 和 `log.txt`。
3. **hotham.band** 始终接收 `model.xyz`。提供匹配的 H/S CSR 时直接对角化。提供 `model.pth` 和单结构 `inference.pth` 时，先复用训练时的模型设置，用 `prediction: 2` 导出 H/S，成功后再对角化。按自旋、价电子数、k 路径、周期方向和 DOS 网格收集 `eigen.npy`、`dos.npy`、`band.png`、`dos.png`。

按所选案例准备外部程序和计算资源。记录源码版本、环境、执行命令、退出状态和产物检查结果。测试标准与可用示例见 [测试索引](tests/README.md)，依赖及跨工具接口见 [安装说明](install.md) 和 [接口说明](runtime-composition.md)。
