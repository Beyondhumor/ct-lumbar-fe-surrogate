# CT–lumbar parametric finite elements and surrogate workflow

本仓库整理本研究实际使用的 CT 预处理、腰椎参数化建模、T10 有限元求解与代理模型训练代码。代码来自现有计算记录，并补充了可移植入口和无患者信息的解析几何示例。**不包含患者影像、解剖模型、病例参数表或由病例数据训练得到的权重。**

## 安装与独立示例

已验证环境为 Python 3.10、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2。在解压后的仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python -m lumbar_workflow demo --output demo_run
```

示例从解析椭圆和水平端板构造两个椎间盘、三个刚体、18 个韧带连接和四组关节面，运行真实 T10 求解器，生成模型、网格和 116 个输出。**它是运行检查，不是论文患者或精度验证算例。** `demo_run/model` 采用可读 JSON + 数值 NPZ，无需执行 pickle。网格可用 ParaView 等工具打开。

建议在源代码检出目录使用；若需要可编辑安装，可执行 `python -m pip install -e .`。保留相邻的 `research/` 目录。可用 `LUMBAR_WORK_DIR` 指定临时求解目录。

## CT → 分割 → 平滑 → 软组织几何

```bash
python -m pip install -r requirements-imaging.txt
python -m lumbar_workflow prepare-ct --input private_data/ct --output private_data/preprocessed --device cpu
```

该入口调用实际 `spinefe` 代码：明确选择 DICOM 序列、建立 RAS 坐标、TotalSegmentator 分割 L3–L5、提取表面、平滑与质量检查，再拟合端板和椎间盘几何场。多序列时需要 `--series-uid`；已有同坐标系的多标签分割可传入 `--segmentation`。影像推理的网络与权重由 TotalSegmentator 提供，不在本仓库重新训练。

CT 不能直接识别本研究全部软组织。盘区、终板、韧带连接和关节面采用研究中声明的几何规则，需要人工核对。预处理输出的 anatomy.json 不是可直接替代审查后的 T10 中性模型；病例参考模型重建代码位于 `research/no_cl_bundle/paired_CT13_20261118/`，依赖经检查的骨表面和中性载体。原有完整 `spinefe.cli` 还保留 SolidWorks/ANSYS 路线，需自备相应软件及许可证，其历史 T4 配置与本文 T10 求解设置有区别。

## 参数化建模和有限元

提供自有、经审查的模板中性载体和 63 维解剖地标后：

```bash
python -m lumbar_workflow build --atlas private_data/atlas --landmarks private_data/landmarks.json --output private_data/model
python -m lumbar_workflow solve --model private_data/model --inputs config/material_inputs_example.json --output private_data/outputs.json
```

`--atlas` 是带完整模型字典的 JSON/NPZ 文件夹；建模入口需要保留四个待移除囊韧带连接的预处理模板，与原算法一致。`research/measurement_prior.py` 实现仅用几何信息训练的四测量几何先验；不得把力学输出放入几何拟合。

`inputs` 包含两个相对 DHI 和 AF/NP 四个弹性模量，单位 MPa。固定模量与逆 DHI 耦合是独立的建模情景；逆 DHI 规则不是已证实的生理定律。`solve` 在已提供的模型上修改材料输入，**不会仅凭 inputs 中 DHI 字段再次改变几何**；改变 DHI 时须先重新建模或使用原始 DHI morph 数据生成器。

实际求解位于 `surrogate_20261124/t10_solver.py` 和 `engine/linear_unilateral_reduced.py`：二次四面体盘组织，刚体骨，12 自由度静力凝聚，单向韧带与关节面开闭。材料是线弹性、几何为小位移；这种分段线性连接不能被描述成组织非线性本构。四个 ROM 工况为 10 N·m 纯力矩，五个研究工况为 500 N 及适用时 7.5 N·m。输出包括 ROM、AF 应力、NP 应力/平均静水压、后方膨出和关节力；AF 局部小应变仅作同框架比较。P95 指空间应力百分位，误差 P95 是另一种统计量。

## 批量计算与代理模型

```bash
python -m lumbar_workflow batch-parent --atlas private_data/atlas --output private_data/dataset
python -m lumbar_workflow train-parent --dataset private_data/dataset --output private_data/parent_fit
python -m lumbar_workflow predict-parent --weights private_data/parent_fit/surrogate_model.joblib --inputs config/material_inputs_example.json --output private_data/prediction.json
python -m lumbar_workflow train-landmark --labels private_data/landmark_labels --output private_data/ridge_fit
```

母模型代理使用 192 组 Sobol 设计，128/32/32 分配为训练/验证/测试；按输出在多项式岭回归、RBF 核岭回归和 Matérn 高斯过程间用验证集选择。测试集不参与训练和选择。**实际代理算法不是神经网络**，不要用神经网络 loss 曲线来描述这些回归器。`batch-parent --limit 1` 只做冒烟检查，不能用于完整训练。

地标代理输入为 63 维几何 + 四个模量。`train-landmark` 要求每条 JSON 含 `case`、`features`（67 项）和 `outputs`，运行固定 alpha=1 的岭回归留一解剖评估，再保存全数据重拟合模型。该通用入口报告的是与输入 FE 标签的误差，不等于论文中与 CT 参考模型的误差。论文的准确分折、单个基线状态筛选、每输出选择、误差对照、DHI 轨迹、马氏距离与 Sobol 算法保存在 `research/scratch/` 原始研究脚本中；这些脚本需要另行提供本地数据，不能从公开代码中恢复患者结果。

已知解剖材料不确定性与未知解剖留一患者评估是两种任务。前者的 134 条拟合记录覆盖所评估解剖，不能作为后者的独立患者精度。论文 13 折岭回归模型及其训练记录 ID 保存在私人归档，不包含在本仓库。

## 来源和复现边界

`PROVENANCE.json` 记录源文件与分发文件哈希，以及移除本机路径和新增入口的范围。`REPRODUCIBILITY.json` 汇总本次原始计算复算和可移植代码核对情况，不包含病例数据。原始文件在私人归档中保留原样。数值复现证明程序能重现其模拟，不能替代独立实验或患者生物学验证。

研究数据、病例几何、A0 模板、DICOM/CT、分割文件、计算结果和病例训练权重均不随公开代码分发。源代码不自动赋予这些数据的公开许可。第三方依赖和 TotalSegmentator 权重按各自许可获取；作者可在发表前按其权利情况为本仓库选定开源许可证，见 LICENSING.md。
