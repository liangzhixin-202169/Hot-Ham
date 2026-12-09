---
name: hotham-aimlab-delivery
description: HotHam 机器学习哈密顿量的数据转换、训练、独立评估、矩阵导出与能带/DOS 对角化。
---

# HotHam 与 AIMatterLab

本手册描述整套软件，不指定唯一命令。先核对目标资源上的源码与环境，再读同版本的[功能与端口](manifest.json)、[操作手册](manual.md)、[科学参数表](../hotham-tests/parameters.md)及[节点交接规则](runtime-composition.md)。在 AIMatterLab 中共用 `toolId: hotham`，下列名称表示功能，不要求注册五套环境。

## 先讨论，再生成计算流程

1. 从目标倒推，保留用户已有的数据、模型或矩阵。确认 DFT 来源、表示、是否有标签和独立测试集。沿用上游体系、基组顺序、自旋及精度，先展示给用户核对。
2. 用户决定训练预算和网络深度、宽度。一级参数为 `epoch`、`lr`、`checkpoint_interval`、`rc`、`L_max`；LCAO 加 `first_channel`、`mid_channel`，OrthTB 加 `Ce`、`Co`。按参数表推导 `rc` 和 `L_max`，列出依据和单位后请用户确认，不把案例值当默认值。
3. 需要计算图时创建原生流程，按实际文件连接下列节点。生成分组的原生配置与参数绑定，不以图片代替。生成流程不等于提交作业。运行前检查共享参数，运行后变更科学设置原则上新建流程。

| 节点 | 输入 | 结果 |
| --- | --- | --- |
| `hotham.datasets` | 训练和可选验证目录，一份配置一次运行 | `trainset.pth`、可选 `testset.pth` |
| `hotham.train` | 上述数据及可选续训检查点 | 检查点与训练日志 |
| `hotham.eval` | 已选检查点和独立带标签数据 | 对应集合的误差指标 |
| `hotham.export` | 已选检查点和推理数据 | 按结构配对的 H/S 矩阵 |
| `hotham.diagonalize` | 结构、H/S、价电子数、k 路径和网格 | 能带、DOS 的数值和图像 |

`hotham.band` 只保留为兼容组合入口。评估不依赖矩阵导出；已有 H/S 时直接对角化。依赖见[安装说明](install.md)。

## 最小测试

按[短训练](tests/train-example-lcao-spin1/README.md)在独立目录运行随附案例，检查退出状态、有限损失与可加载的末轮检查点。

## 样例测试

按[推理与对角化](tests/infer-example-lcao/README.md)使用配套模型、数据和结构，核对 H/S 文件与能带、DOS 数组及图像。其他路径见[测试索引](tests/README.md)。记录版本、设备、命令、耗时及参考对照；未运行的案例不能标记通过。
