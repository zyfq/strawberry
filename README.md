# 基于 YOLOv8 的草莓实例分割 + 采摘关键点检测多任务融合算法 —— 落地方案

> 面向落地实施的技术方案，覆盖标签格式、模型输入输出、训练/推理流程、评价指标、代码改动清单、标注与验证要点。
> 模型基座：`Ulteraa-YOLOv8Plus_Joint_Pose_Segmentation`（YOLOv8 8.2.74 fork，已实现 pose_segment 联合任务）。
> 数据基座：`data/StrawDI_Db1`（分割掩码）+ `data/Strawberry_YOLO_Pose`（检测框 + 成熟度 + 关键点）。

---

## 0. 结论速览（先看这里）

| 项 | 结论 |
|---|---|
| 模型基座 | Ulteraa fork（PoseSegment 联合头），不动官方 8.4.177 |
| 成熟度 | **2 类**：0 = ripe（成熟，2847 实例）、1 = unripe（未熟，15050 实例），比例约 1:5.3 |
| 关键点 | **2 点**：kp0 = fruit_top（近似果蒂 stem）、kp1 = picking_point（采摘点），`kpt_shape=[2,3]` |
| 分割 | 复用 StrawDI 的 PNG 实例掩码（像素值 = 实例 ID）转 polygon |
| 标签 | 统一 JSON 中间格式 → 转 fork 的 txt 格式 |
| 关键改造 | `nc=2`、`kpt_shape=[2,3]`、独立 seg 损失增益、新增采摘点像素误差指标、修 17 点硬编码 |
| 最大数据风险 | 26% 目标无关键点、类别 1:5 不均衡、val 仅 99 张 |

---

## 1. 数据现状盘点

### 1.1 两份数据各自的角色

| 数据 | 路径 | 提供什么 | 缺什么 |
|---|---|---|---|
| StrawDI_Db1 | `data/StrawDI_Db1` | 图像 + **实例分割掩码**（PNG，像素值=实例ID，单通道） | 无成熟度、无关键点、无 txt |
| Strawberry_YOLO_Pose | `data/Strawberry_YOLO_Pose` | 图像 + **检测框 + 2 类成熟度 + 5 关键点**（YOLO-Pose txt + LabelMe JSON 源） | txt 里无分割 polygon |

### 1.2 关键事实（已实测核实）

- 图像：3094 张（train 2796 / val 99 / test 199），尺寸 1008×756。
- 成熟度类别只有 **2 类**，不是策划书里的 3 类：
  - `0 = ripe` 成熟：2847 个实例
  - `1 = unripe` 未熟：15050 个实例（**类别严重不均衡**）
- 关键点 5 个（LabelMe 源标注，非"5 果实点 + 1 采摘点"）：`picking_point`(13055)、`fruit_top`(13139)、`fruit_bottom`(13060)、`left_grasping_point`(13088)、`right_grasping_point`(13112)。
  - 即：**1 个采摘点 + 4 个果实点**，没有独立的"果蒂 stem"点。
- **4625 个目标（约 26%）关键点全为空**（visibility 全 0），只有检测框 + 类别。
- 1212 个 bbox 超出图像边界被裁切（记录在 `bbox_adjustments.json`）。
- 分割掩码（StrawDI PNG）与检测框/关键点（LabelMe）是**两套来源**，需要按实例对齐合并。

---

## 2. 标签方案

### 2.1 关键点定义（最终，已与你对齐）

`kpt_shape = [2, 3]`，每个点是 `(x, y, visibility)`，x/y 归一化到 [0,1]，visibility：0=未标注、1=标注但遮挡、2=可见。

- **kp0 = fruit_top**：果实顶部，**近似果蒂 stem**（萼片与果柄连接处）。
- **kp1 = picking_point**：**采摘点**（果梗切割点，即网络要输出的"最佳采摘点"）。
- 删除 `fruit_bottom / left_grasping_point / right_grasping_point` 三个果实点（3D 位姿用的，纯 2D 用不上）。
- **果梗方向 / 倾角**：`θ = atan2(picking_point.y − fruit_top.y, picking_point.x − fruit_top.x)`。
- **flip_idx = [0, 1]**：两个点都在果实中轴线上，水平翻转时 x→1−x 但**语义不交换**（策划书里强调的"草莓中心和果柄根部的语义 ID 不应该交换"就是这个）。

> 好处：fruit_top 和 picking_point 现成都已标注，**不需要新增人工标注**，只要在转换时从 5 点里挑出这 2 点、丢掉其余 3 点即可。

### 2.2 统一 JSON 中间格式（推荐，符合策划书"不强行合并成一个 YOLO txt"）

每张图一个 JSON（或每 split 一个 JSON），作为**标注唯一真源**：

```json
{
  "image": { "file_name": "1.png", "width": 1008, "height": 756 },
  "annotations": [
    {
      "category_id": 1,
      "bbox": [761.5, 237.0, 833.5, 313.5],
      "segmentation": [[x1, y1, x2, y2, ...]],
      "keypoints": [fruit_top_x, fruit_top_y, fruit_top_v, picking_x, picking_y, picking_v]
    }
  ]
}
```

字段约定：`bbox` 用像素坐标 `[x1, y1, x2, y2]`；`segmentation` 是 polygon 像素坐标；`keypoints` 是 2 个点的扁平 `[x, y, v]` 序列（共 6 个数）。类别 `0=ripe / 1=unripe`。

### 2.3 训练 txt 格式（fork 的解析器要求）

fork 的 `data/utils.py::verify_image_label_seg_pos` 只认下面这种带关键字的格式（每行一个实例）：

```
id: {class_id} bbox: {cx} {cy} {w} {h} keypoints: {x1} {y1} {v1} {x2} {y2} {v2} segmentations: {px1} {py1} {px2} {py2} ...
```

所有坐标归一化。例如（2 关键点）：

```
id: 1 bbox: 0.791 0.364 0.071 0.101 keypoints: 0.775 0.339 2 0.758 0.313 2 segmentations: 0.755 0.313 0.762 0.318 ...
```

**转换脚本职责**（新写一个 `build_dataset.py`）：
1. 读 LabelMe JSON（`Strawberry_YOLO_Pose/images/*/*.json`）取 bbox + 类别 + 5 关键点，**挑 fruit_top、picking_point 两点**。
2. 读 StrawDI 掩码 PNG（`StrawDI_Db1/*/label/*.png`），把每个实例 ID 的连通域转成 polygon，与 bbox 按实例对齐。
3. 合并成一个实例一行，输出上面格式的 txt。
4. 生成 strawberry 的 `data.yaml`（见 §9）。
5. 对 4625 个无关键点目标：关键点写 `0 0 0 0 0 0`（v=0），bbox+seg 照常输出——这些目标只监督检测/分割，不监督关键点。

> 说明：fork 这个 `id: bbox: keypoints: segmentations:` 是作者自造的字符串格式，比较脆（解析靠 `split("id:")` 这类字符串切分，且重复行去重那一段有个 `segment_list` 未定义的 bug）。有两个选择：**(A)** 保留该格式、只写转换脚本（改动最小）；**(B)** 重写解析器为更干净的空格分隔单行格式。建议先走 A 快速跑通，等验证脚本稳定后再考虑 B。

---

## 3. 网络结构设计

### 3.1 总体架构

```
输入 640×640×3
   │
YOLOv8 Backbone（CSPDarknet：Conv/C2f/SPPF）  ← 暂不改，先验证多任务能训
   │  P3/8, P4/16, P5/32
PAN-FPN Neck（自顶向下 + 自底向上）
   │  15(P3)  18(P4)  21(P5)
   └──────────┬──────────┘
        PoseSegment 联合头（fork 已实现，继承 Detect）
        ├─ Detect 分支：cv2(4×16 框) + cv3(nc 类)
        ├─ Seg 分支：   proto(32 掩码原型) + cv4_seg(32 掩码系数)
        └─ Pose 分支：  cv4_pose(2×3=6 关键点)
```

改动只发生在 head 的 `PoseSegment` 类和参数，backbone/neck 不动。

### 3.2 各分支细节（对应 fork `nn/modules/head.py::PoseSegment`）

- **Detect 分支**：`cv2` 输出 `4×reg_max`（reg_max=16，DFL 分布），`cv3` 输出 `nc`。对草莓 `nc=2`。
- **Seg 分支**：`proto` 从 P3 生成 32 个共享掩码原型（128×128）；`cv4_seg` 每个 anchor 输出 32 个掩码系数。最终掩码 = 系数 × 原型线性组合（`einsum`）。
- **Pose 分支**：`cv4_pose` 每个 anchor 输出 `nk = kpt_shape[0]*kpt_shape[1] = 6`。关键点坐标按 anchor 中心 + stride 解码，visibility 过 sigmoid。

### 3.3 多任务融合方式（核心）

fork 的融合不是"三个独立模型拼起来"，而是三条关键设计：

1. **共享表征**：一个 backbone + 一个 neck，三个任务共享 P3/P4/P5 特征。
2. **单次正样本匹配**：`v8PoseSegmentLoss.__call__` 里 `TaskAlignedAssigner` **只调用一次**，得到 `fg_mask` 和 `target_gt_idx`；box 损失、seg 损失、keypoint 损失**共用同一批正样本与同一个 GT 实例索引**。这正是策划书要求的"检测损失只算一次、Pose 损失用同一批匹配结果"。
3. **联合损失端到端**：六项损失求和后一次反传，三个任务在同一梯度上互相约束。

### 3.4 可选增强（论文创新点，用消融实验验证）

- **CTFM（跨任务特征融合模块）**：在 Seg 分支和 Pose 分支之间加交互（通道注意力/门控），让分割轮廓帮助关键点定位。策划书已把它列为重点创新模块。
- **BiFPN**（替换 PAN-FPN Neck）：戴硕论文用了，降参数量 + 多尺度双向融合。
- **MSCA 注意力**（加在 backbone）：戴硕论文用于果梗细长特征的增强。

> 落地顺序建议：**先跑通 fork 原版（不改结构）→ 再逐个加 CTFM / BiFPN / MSCA 做消融**。不要一上来就全改，否则出了问题分不清是数据还是结构。

---

## 4. 损失函数与优化

### 4.1 联合损失（fork `utils/loss.py::v8PoseSegmentLoss`）

6 项损失，索引与增益如下：

| 索引 | 损失 | 内容 | 增益（hyp） |
|---|---|---|---|
| 0 | box | CIoU（BboxLoss + DFL） | `hyp.box` = 7.5 |
| 1 | seg | 掩码 BCE（单实例 mask loss） | **复用 `hyp.box`（需修）** |
| 2 | pose | 关键点坐标（OKS 风格 KeypointLoss） | `hyp.pose` = 12.0 |
| 3 | cls | BCE 分类 | `hyp.cls` = 0.5 |
| 4 | dfl | 分布焦点损失 | `hyp.dfl` = 1.5 |
| 5 | kobj | 关键点可见性 BCE | `hyp.kobj` = 1.0 |

总损失 = `(box+seg+pose+cls+dfl+kobj) × batch_size`。

### 4.2 需要修正的问题

1. **seg 增益复用 `hyp.box`**：`loss[1] *= self.hyp.box`，语义不对。建议在 default.yaml 增加 `seg: 7.5`，改成 `loss[1] *= self.hyp.seg`，方便独立调。
2. **OKS sigma 对草莓 2 点不适用**：fork 里 `kpt_shape==[17,3]` 才用 COCO 的 OKS_SIGMA，否则 `ones(nkpt)/nkpt`（均匀权重）。草莓 2 点建议直接改成 **L1/SmoothL1 坐标损失**（按 bbox 面积归一化），或者给 2 个点各设一个固定 sigma（如 0.05~0.1）。目标就是"采摘点像素级准"。
3. **不可见关键点不参与坐标损失**：fork 已用 `kpt_mask = gt_kpt[...,2] != 0` 把 v=0 的点排除出坐标损失，只让 `kobj` 学可见性——正确，保留。这天然兼容 26% 无关键点目标（它们 v 全 0，不产生 pose 损失）。
4. **类别不均衡 ripe:unripe ≈ 1:5.3**：ultralytics 默认 BCE 无类别权重。建议：(a) 开 focal loss（`fl_gamma=1.5`）；或 (b) 监控 per-class AP，必要时对 unripe 降采样 / 对 ripe 过采样。

### 4.3 优化器与超参建议

- 优化器：SGD momentum=0.937（ultralytics 默认）起步；不稳可换 AdamW lr=1e-3。
- 输入尺寸：`imgsz=640` 起步（数据 1008×756，640 够用；果梗细节要求高可升 1024，别用 fork 脚本里的 1920，显存爆炸）。
- `overlap_mask=True`、`mask_ratio=4`（fork 默认）。
- `single_cls=False`（fork 的 yolo_practice.py 里写了 `single_cls=True`，草莓是 2 类，必须关掉）。

---

## 5. 模型输入输出

### 5.1 输入

- 单目 RGB，`640×640×3`（letterbox 保持比例 + 灰边填充）。
- 推理时可用 `imgsz=[640,1024]` 等矩形输入减少形变。

### 5.2 输出（一次前向 + 后处理）

对每个检测到的草莓实例：

| 字段 | 含义 |
|---|---|
| `bbox` | 包围框 (x1,y1,x2,y2)，像素坐标 |
| `cls` | 成熟度 0=ripe / 1=unripe |
| `conf` | 置信度 |
| `mask` | 实例分割掩码（二值，原图尺寸） |
| `keypoints` | 2 个点：fruit_top、picking_point（像素坐标 + 可见性） |

派生输出（给下游控制模块）：

- **采摘点像素坐标 (u, v)** = `picking_point`。
- **果梗倾角 θ** = `atan2(dy, dx)`，`d = picking_point − fruit_top`。
- **成熟度** = `cls`。
- **动作建议**（见 5.3）。

> fork 的推理输出结构是"分割 + 位姿"两条支路分别 NMS 后再合成 `Results`（`models/yolo/pose_segment/predict.py`）。这一步需要核对：NMS 后 seg 支路和 pose 支路的实例要**按 box 一一对应**，否则 mask 和关键点会对错实例。这是 fork 最需要仔细测试的地方。

### 5.3 动作门控（采 / 复采 / 跳过）

按置信度与关键点可见性分档（策划书口径，阈值后续标定）：

- `conf ≥ 0.5` 且 picking_point 可见（v≈2）→ **采**，输出 (u,v,θ)。
- `conf ∈ [0.3, 0.5)` 或 picking_point 遮挡（v=1）→ **复采**（换视角/二次确认）。
- `conf < 0.3` 或 ripe 目标无关键点 → **跳过**。

---

## 6. 训练流程（三阶段，来自策划书）

### 第一阶段：两个独立基线（论文对照组）

- YOLOv8-seg：只训分割（用 StrawDI 掩码转的 seg 标签）。
- YOLOv8-pose：只训关键点（用 Strawberry_YOLO_Pose 的 2 点标签）。
- 目的：给出单任务 mAP 基线，证明融合模型不掉点。

### 第二阶段：基础 Seg-Pose 融合模型

- 用 fork 的 PoseSegment，`nc=2`、`kpt_shape=[2,3]`，从 COCO 预训练权重微调（或从头训）。
- 目标：把分割 + 关键点 + 检测三条支路跑通，loss 全部收敛。

### 第三阶段：改进与消融

- 加 CTFM / BiFPN / MSCA，逐个消融，验证对采摘点精度和 mAP 的提升。
- 关键点加权损失（果柄局部特征增强）也放这阶段试。

---

## 7. 推理流程与后处理

1. 预处理：letterbox 到 640×640。
2. 前向：PoseSegment 输出（检测框 + 掩码原型/系数 + 关键点）。
3. NMS：对检测框做 NMS，得到保留实例。
4. 掩码解码：`process_mask` 用原型 × 系数生成实例掩码，resize 回原图。
5. 关键点解码：`scale_coords` 把关键点缩放回原图。
6. 派生：采摘点 (u,v) + 倾角 θ + 成熟度。
7. 动作门控输出"采/复采/跳过"。

---

## 8. 评价指标

### 8.1 检测 + 分割（复用 fork 的 PoseSegmentMetrics）

- Box：mAP50、mAP50-95（分 ripe / unripe 两类）。
- Mask：mAP50、mAP50-95（分两类）。

### 8.2 关键点（fork 现有 + 新增）

fork 现有：Pose mAP（基于 OKS 的 kpt_iou）。但 OKS 是人体姿态指标，对草莓采摘点**不够**。**必须新增两个面向落地的指标**（这是本项目的验收核心，参考你之前的产业口径）：

- **采摘点像素误差**：`‖pred_picking − gt_picking‖`，报告均值 / 中位数 / 命中率（如 <3px、<5px 比例）。
- **果梗倾角误差**：`|θ_pred − θ_gt|`（度），报告均值 / <10° 比例。

### 8.3 部署指标

- 参数量 / 模型大小：目标 <5 MB（戴硕改进版 4.4MB，可作为参照）。
- 推理速度：目标 ≥30 FPS（边缘端）。

---

## 9. 需修改的代码模块与配置项（清单）

fork 根目录：`Ulteraa-YOLOv8Plus_Joint_Pose_Segmentation/`

| # | 文件 | 改动 | 原因 |
|---|---|---|---|
| 1 | `yolov8-seg.yaml`（根目录） | 头参数 `[1,32,256]` → `[2,32,256]`，`kpt_shape:[17,3]` → `[2,3]` | nc=2、关键点 2 个 |
| 2 | 新建 `data/strawberry.yaml` | path、train/val/test、`nc:2`、`names:[ripe,unripe]`、`kpt_shape:[2,3]`、`flip_idx:[0,1]` | 数据集配置 |
| 3 | 新建 `build_dataset.py` | JSON + 掩码 → fork txt（§2.3） | 生成训练标签 |
| 4 | `ultralytics/data/utils.py::verify_image_label_seg_pos` | 确认 nkpt 从 yaml 读（已参数化）；修 `segment_list` 未定义 bug；决定保留/重写格式 | 标签解析 |
| 5 | `ultralytics/utils/loss.py::v8PoseSegmentLoss` | seg 增益改用独立 `hyp.seg`；关键点损失换 L1 或固定 sigma | 损失修正 |
| 6 | `ultralytics/utils/metrics.py` / `models/yolo/pose_segment/val.py` | 新增采摘点像素误差 + 倾角误差指标 | 落地验收 |
| 7 | `cfg/default.yaml` | 加 `seg` 增益项 | 支持 5 的独立增益 |
| 8 | `models/yolo/pose_segment/predict.py` | 核对 seg/pose 两支路 NMS 后实例对齐；kpt_shape 取 `self.model.kpt_shape` | 推理正确性 |
| 9 | `check_missing.py` | `len==51` → `len==6` | 17 点硬编码 |
| 10 | 训练脚本 `yolo_train.py`/`yolo_practice.py` | `single_cls=False`、`imgsz=640`、数据路径改本地 | 训练参数 |
| 11 | `nn/modules/head.py::PoseSegment` | `4 * 16` → `4 * self.reg_max`（规范，非必须） | 可维护性 |

**注意**：fork 里写死了 COCO 的 `person` 类名、17 关键点、`segmentation.yaml` 的 `/home/fariborz...` 绝对路径，这些都要换成草莓的本地配置。

---

## 10. 数据标注与效果验证重点

### 10.1 标注一致性（最容易踩坑的地方）

1. **关键点可见性语义要统一**：0=未标注、1=遮挡、2=可见。遮挡果梗点要标 v=1 且**给出估计坐标**，别标 v=0——否则坐标损失直接跳过，模型学不到遮挡场景的果梗位置。
2. **26% 无关键点目标**：这些目标 v 全 0，只监督检测/分割。要确认模型在这些目标上不会乱吐关键点（靠 kobj 损失学"无点"），否则推理时会输出置信度虚高的采摘点。
3. **掩码与 bbox/关键点按实例对齐**：StrawDI 掩码（实例 ID）和 LabelMe bbox 是两套标注，转 polygon 时若实例 ID 对错，mask 会贴到别的草莓上。1212 个被裁边界 bbox 的掩码也要同步裁。
4. **水平翻转**：fruit_top 和 picking_point 在果实中轴，flip 时坐标 x→1−x，但语义**不交换**，`flip_idx=[0,1]`。别写成 `[1,0]`（那是左右对称点的写法）。
5. **增强同步**：HSV/翻转/缩放/Mosaic 时 image+bbox+mask+keypoints 必须同矩阵变换。fork 的 `augment.py` 已支持 segment+keypoint 联合变换，但 MixUp 初期关闭、Copy-Paste 后期再试（策划书口径）。

### 10.2 效果验证

1. **先看可视化再看数字**：用 fork 的 `pose_segment_visualoizer.py` 逐张看 picking_point 是否落在果梗上、mask 是否贴合果实轮廓，而不是落在背景/果肉上。
2. **val 集偏小（99 张 / 568 目标）**：mAP 波动大，建议从 train 划 500 张做 val，或至少跑 3 次取均值。
3. **验收主指标是采摘点像素误差 + 倾角误差**，不是 mAP——mAP 高不代表采摘点准（正是你之前强调的"成功率/节拍"口径）。
4. **单类/分阶段对比**：单独报告 ripe / unripe 的指标，unripe（青果、体积差异大、易受背景干扰）通常更差，重点看它。

---

## 11. 落地风险与优先级建议

| 风险 | 影响 | 建议 |
|---|---|---|
| fork 是 8.2.74 旧版 + 自造标签格式 | 调试成本高 | 先最小改动跑通，别急着重写 |
| 关键点 26% 缺失 + 类别 1:5 不均衡 | pose 监督不足、unripe 泛化差 | 监控 kobj 损失与 per-class AP，必要时补标 |
| seg/pose 两支路 NMS 实例错位 | mask 与采摘点对错实例 | 优先测 predict.py 的实例对齐 |
| 果梗方向只用 fruit_top→picking_point 近似 | 倾角有系统误差 | 若 θ 误差不达标，再考虑补标真 stem 点 |
| val 太小 | 指标不可信 | 扩 val 或多次取均值 |

**建议落地顺序**：① 写 `build_dataset.py` 生成草莓标签 → ② 改 yaml/config 跑通 fork 训练（nc=2、2 关键点）→ ③ 加像素误差/倾角指标做验收 → ④ 再上 CTFM/BiFPN/MSCA 消融。
