# Hot-Ham 操作手册

AIMatterLab 0.3.8 草稿使用登记版本中的示例脚本。每次运行使用独立工作目录，目录内暂存输入、生成配置并保存输出。下文的 `REPO_ROOT` 指登记的 Hot-Ham 源码根目录，Python 环境须加载同一版本。manifest 的入口路径相对源码根目录，配置中的数据路径相对工作目录。

| 草稿入口 | 用户文件端口 | 工作目录内的产物 |
| --- | --- | --- |
| `hotham.datasets` | 一个 DFT 数据目录，保留各材料、结构的层级 | `trainset.pth` |
| `hotham.train` | `trainset.pth`，可选 `testset.pth`、`checkpoint.pth` | `model/checkpoint/cp<epoch>.pth`、`log.txt` |
| `hotham.band` | `model.xyz` 加 H/S CSR，或 `model.xyz` 加 `model.pth` 和单结构 `inference.pth` | `eigen.npy`、`dos.npy`、`band.png`、`dos.png` |

## 数据转换

示例生成器位于 `hotham-tests/datasets/<案例目录>/generate_dataset.py`。下面的文件路径相对每个样本目录，例如 `dft/材料/结构/`。将整个 `dft/` 绑定到生成器的 `trainset`；生成器递归扫描。一个数据集使用同一套 DFT 类型、轨道定义和自旋设置。

| 案例目录 | 每个样本需保留的文件及位置 |
| --- | --- |
| `example_lcao_abacus_h_spin1` | `model.xyz`，其下一级输出目录中的 `data-HR-sparse_SPIN0.csr` 和 `data-SR-sparse_SPIN0.csr` |
| `example_lcao_abacus_s_spin1` | `model.xyz`，其下一级输出目录中的 `SR.csr` 或 `data-SR-sparse_SPIN0.csr` |
| `example_lcao_openmx_h_spin1` | 同目录的 `model.xyz` 和由 SCF 输出转换的 `hamiltonian.txt`（含 H/S） |
| `example_lcao_openmx_s_spin1` | 同目录的 `model.xyz` 和 OpenMX 重叠矩阵导出的 `overlap.txt` |
| `example_orthtb_abacus_band` | `model.xyz`，其下一级输出目录中的 `BANDS_1.dat` 和 `running_nscf.log`（k 点与费米能） |
| `example_orthtb_openmx_band` | 同目录的 `model.xyz` 和非自旋极化的 `*.Band` |
| `example_orthtb_no_band` | 仅含 `model.xyz`，用于单结构推理等无需参考能带的场景 |

在 0.3.8 工作流中，将所选生成器复制进工作目录，把配置写入其 `inputfile`，运行 `python generate_dataset.py`。独立配置入口复用 `hotham/tools/generate_dataset.py` 的读取器，命令如下。

```bash
python "$REPO_ROOT/aimlab-tools/tests/run-config.py" datasets dataset.json
```

`dataset.json` 是对象，键名与 `inputfile` 一致。以下是 ABACUS 碳基组的示例，两个半径取自所选示例，实际值需从各元素的轨道与赝势读取。

```json
{"trainset":"dft","dft":"abacus","hamiltonian_type":"lcao","orbit":{"C":["1s","2s","2p","3p","3d"]},"L_max":7,"magnetism":"nonmag","soc":false,"orbital_cutoff":{"C":7},"nonlocal_cutoff":{"C":1.45}}
```

`dft` 为 `abacus/openmx`，`hamiltonian_type` 为 `lcao/orthtb`。轨道顺序与 DFT 基组一致。OrthTB 需要 `rc`（Å），含参考带时可用 `k_gap` 指定正整数采样步长，默认 1。ABACUS LCAO 的两个半径单位均为 bohr。LCAO 的 `magnetism` 为 `nonmag/collinear/non-collinear`，`soc` 为布尔值，磁性样本提供结构磁矩，双通道 H 同时提供 SPIN1。默认精度为 `int64/float32`。训练残差时才启用 `residual_H`，ABACUS 在 H 目录提供各通道的 `data-H0R-sparse_SPIN<n>.csr`，OpenMX 在 H 目录提供 `h0.txt`。输出的 H 为 H−H₀。检查样本数和目标字段，纯 S 或纯结构数据可用于适用的推理路线，训练需要相应的参考 H 或参考带。

## 训练

从相应模型示例生成工作目录的 `hotham-input.yaml`。固定 `prediction: 0`、`trainset: trainset.pth` 和 `model_save_path: ./model`。提供测试集时写入 `testset: testset.pth`，续训时写入 `init_from_checkpoint: checkpoint.pth`。

| 配置组 | 原生键与取值依据 |
| --- | --- |
| 模型与数据 | `hamiltonian_type`、`orbit`、`rc`（Å）、`L_max`，数据集的展开阶数须覆盖模型阶数 |
| LCAO | `magnetism`、`soc`、`first_channel`、`mid_channel`，磁性模型还需 `mag_cutoff` |
| OrthTB | `basis`、`basis_size`、`Ce`、`Co`、`using_element_net`、`using_soc`，按目标设置 `band_range`、`e_range`、`delta` 和 `using_dosloss` |
| 训练 | `lr`、`epoch`、`device`（cpu/cuda）。续训沿用兼容检查点的状态 |
| 次要设置 | `seed` 默认 42，`optimizer` 默认 AdamW，`lr_scheduler` 默认 ReduceLROnPlateau，`int_dtype/float_dtype` 默认 int64/float32。草稿默认写入 `checkpoint_interval: 5`，最后一轮也保存 |

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -m hotham.entrypoints.main hotham-input.yaml > log.txt 2>&1
```

## 能带和 DOS

**已有矩阵。** 将 `structure` 指向 `model.xyz`，`H_pred_0_csr` 和 `S_csr` 指向同一结构、基组和原子顺序的 ABACUS 文本 CSR。H 单位为 Ry，S 无量纲。`spin=1` 为非磁，`spin=2` 另需 `H_pred_1_csr`，`spin=4` 使用一个旋量 H 和维数匹配的 S。比较参考带时提供 `H_ref_0_csr`，自旋 2 还需 `H_ref_1_csr`；无参考时省略两个键，包括示例中预填的参考路径。若预测的是残差，设置 `residual_H: true` 并提供同结构的 `H_0_0_csr`，自旋 2 另需 `H_0_1_csr`。对角化只给预测 H 加回基线。

**检查点。** 从原训练配置复制模型设置，包括表示、轨道顺序、截断、展开阶数、自旋、SOC、通道、表示专用选项及精度。生成推理 YAML，绑定 `trainset: inference.pth`、`init_from_checkpoint: model.pth`、`prediction: 2`、`write: [h_pred, olp]`，省略训练测试集。单结构导出后，LCAO 使用 `h_pred_0.csr`、`olp.csr`（自旋 2 另有 `h_pred_1.csr`），OrthTB 使用 `hrs1_nao.csr`、`srs1_nao.csr`。含参考 H 的 LCAO 示例可另请求 `h_ref`。

0.3.8 从工作目录启动与训练相同的单进程命令，传入生成的推理 YAML。导出成功后执行下列命令；已有矩阵时直接执行。脚本来自 `hotham-tests/inference/example_lcao/diagonal.py`，在工作副本的 `inputfile` 写入结构、实际矩阵路径和计算参数。

```bash
python diagonal.py -diag > diagonal.log 2>&1
```

独立配置入口在同一工作目录调用 `hotham/tools/diagonal.py` 的计算实现。直接矩阵路线的完整最小配置示例如下（碳二维六方晶胞）。

```json
{"structure":"model.xyz","H_pred_0_csr":"h_pred_0.csr","S_csr":"olp.csr","spin":1,"valence_electrons":{"C":4},"band_kpoints_path":"GKMG","band_kpoints_pbc":[true,true,false],"dos_kpoints_grid":[12,12,1]}
```

```bash
python "$REPO_ROOT/aimlab-tools/tests/run-config.py" band band.json > diagonal.log 2>&1
```

检查点路线在 `band.json` 中加入对象 `export`，内容为上述推理配置，含 `trainset` 和 `init_from_checkpoint` 两条路径。入口生成 `hotham-export.yaml`，执行单进程导出并填入预测 H/S 路径；该路线可省略预测矩阵路径。顶层精度和设备应匹配训练配置，且作为 `export` 中相应键的缺省值。

`valence_electrons` 为按元素给出的实际赝势价电子数。路径使用该晶胞支持的 ASE 特殊点，周期方向取三个布尔值，DOS 网格取三个正整数。次要参数默认取示例值：`band_kpoints_num=45`、`dos_kpoints_use_irreducible_k=true`、`dos_sigma=0.05` eV、`dos_energy_range=[-2,2,400]`（起止能量 eV、点数），`device=cuda`、`int_dtype=int64`、`float_dtype=float32`。按实际对称性决定是否约化。

## 配置绑定与验收

manifest 的参数 ID 使用小写和连字符。生成 JSON/YAML 时使用每个参数 description 开头的原生键，例如 `l-max → L_max`、`ce → Ce`、`dos-kpoints-grid → dos_kpoints_grid`。仅写入适用且有值的参数。文件端口绑定到工作目录内的实际暂存路径。生成的配置是运行文件，用户只需提供表中列出的科学数据。

记录每步退出状态及实际产物。数据集检查样本数、结构和目标张量；训练检查有限的损失和可加载的检查点；能带检查数组的有限值、k 点及能量网格维数和两张可读图像。示例目录、外部软件前置条件和逐案验收见 [测试索引](tests/README.md) 和 [跨工具接口](runtime-composition.md)。
