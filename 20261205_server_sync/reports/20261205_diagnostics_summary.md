# 2026-12-05 服务器同步 + 实验诊断总结

> 权重：`runs/pose_segment/train-8/weights/best.pt`（即 960 / bifpn-msca / batch16 的基线，`r960_sigfix` 同一权重）
> 数据：val 99 张 / 568 GT，test 199 张 / 1127 GT；imgsz=960，conf=0.001，匹配 IoU≥0.5

---

## 0. 本次交付物

| 内容 | 位置 | 说明 |
|---|---|---|
| 服务器代码快照 | `20261205_server_sync/code_snapshot_20261205.tar.gz`、`server_code/` | **22 个文件与本地逐字节一致（md5 全部相同），没有需要合并的改动** |
| 诊断报告（val/test） | `20261205_server_sync/diagnostics/baseline_val/report.md`、`.../baseline_test/report.md` | 含最差案例表和 100 张叠加图/组 |
| 逐实例指标 | `.../baseline_val/per_instance.csv`、`.../baseline_test/per_instance.csv` | 每条 GT/预测的 box/mask/kp 误差 |
| 叠加图 | `.../baseline_val/preds/`、`.../baseline_test/preds/` | 各 100 张：kp/box/mask/FN 最差案例 |
| 12-04 运行结果 | `runs/20261205_server_results/results_20261204.tar.gz`（及解压目录） | p2_grip / p3_p2 / p4_kptw 完整 run + best.pt + 日志 |
| 全部 run 的轻量结果 | `runs/20261205_server_results/runs_lean_20261205.tar.gz`（及 `runs_lean/`） | 所有 run 的 args/results/曲线 + train-6/train-8 的 best.pt |
| 数据 yaml + grip 标签 | `20261205_server_sync/data_artifacts/` | 服务器三份数据集 yaml + `labels_grip/`（train/val/test） |
| 诊断脚本 | `20261205_server_sync/scripts/diag_all.py` | 可复跑：框/掩膜/关键点全量诊断 + 最差案例出图 |

服务器已执行关机（见文末）。

---

## 1. 一句话结论

**模型能看见果柄这条线（垂直方向误差只有 8.3–8.5px、角度误差 9–11°），但沿柄方向几乎输出一个常数：预测采摘点距 kp0 约 48–50px，而这个数正好是 train 集的标注均值（50.8px）。val/test 的标注均值只有 39.3/37.5px，比 train 短 11–13px。于是这 11–13px 的标注分布差直接变成沿柄误差 —— 13–15px 的 pick_err 主要不是网络容量问题，而是 train 与 val/test 的标注尺度不一致。**

这同时解释了 12-04 的所有"无效"实验：p2_grip 的确定性目标 `alpha = clip(0.3×框长,12,60)` 在 train 上的均值是 **44.8px**（val 44.3 / test 43.3），几乎就是模型已经在输出的 48–50px，所以这个"重定义目标"在数值上是个 no-op，误差当然不动。

---

## 2. 证据：train / val / test 的标注尺度不一致

### 2.1 标注几何（仅 kp0/kp1 双可见实例）

| split | 可见对数 | 柄长 mean | 柄长 median | 框顶 − mask 顶 (median) | kp1 在 mask 外距离 (median) |
|---|---|---|---|---|---|
| train | 11,905 | **50.8** | 47.4 | −37.8 | 46.1 |
| val | 374 | **39.3** | 34.5 | −31.0 | 36.4 |
| test | 771 | **37.5** | 33.6 | −28.9 | 36.1 |

- 同类内也存在差异：unripe 48.0 (train) vs 36.0 (val)；ripe 61.2 vs 50.6 —— **不是类别组成问题，是划分/标注批次问题**。
- val 只有 374 个可见对，柄长标准差 ~19px，均值标准误 ~1px；11px 的差异是 10σ 以上，不可能是随机波动。

### 2.2 模型沿柄预测 ≈ train 均值

| 指标 | val | test |
|---|---|---|
| GT 柄长 mean | 39.8 | 36.8 |
| **预测柄长 mean**（GT + 沿柄误差投影） | **49.6** | **47.6** |
| 预测柄长 p10/50/90 | 31.5 / 48.4 / 69.1 | 28.9 / 46.4 / 68.5 |
| corr(GT 柄长, 沿柄误差) | −0.61 | −0.37 |
| corr(GT 柄长, 预测柄长) | +0.76 | +0.70 |
| \|along\| mean（实际） | 13.3px | 13.8px |
| 最优常数预测的 MAE | 14.2px（常数 35.8） | 12.4px（常数 33.2） |

**读法：** 短柄（GT 0–26px）被预测成 +15px 太长，长柄（GT 48+）被预测成 −1.6px 太短；预测长度与 GT 相关 0.76（有信号），但斜率只有 ~0.6（被压缩），且整体偏移到 train 均值。最终沿柄误差 13.3px 与"直接输出一个常数"的 14.2px 几乎一样 —— 沿柄坐标基本没有被逐实例地学到。

### 2.3 与 p2_grip 的关系

| | train | val | test |
|---|---|---|---|
| grip 目标距离 `alpha` mean | 44.8 | 44.3 | 43.3 |
| 模型预测距离 mean | — | 49.6 | 47.6 |

grip 目标把沿柄方差压小了（所以 hit@5 从 11.2% 升到 15.6%），但目标均值仍落在模型已有输出附近（+4–6px 偏差），加上 ~8px 的垂直误差，点位误差仍是 13.8px。**这个实验不能用来否定"确定性目标"这条路，它本身没有真正改变模型的沿柄输出。**

---

## 3. 检测 / 分割 / 关键点误差画像

| 指标 | val | test |
|---|---|---|
| recall（IoU≥0.5，占全部 GT） | 91.0% (51 FN) | 90.9% (102 FN) |
| 框 IoU mean / median | 0.763 / 0.769 | 0.761 / 0.765 |
| 框 IoU≥0.75（占全部 GT） | 50.5% | 52.4% |
| 框中心误差 mean / median | 12.7 / 10.8 px | 12.0 / 9.8 px |
| 框宽 / 高相对误差 mean | 7.2% / 15.0% | 7.4% / 14.5% |
| 掩膜 IoU mean / median | 0.896 / 0.941 | 0.887 / 0.938 |
| 掩膜 IoU≥0.75（占全部 GT） | 81.3% | 80.7% |
| kp0 误差 mean / median | 11.8 / 10.6 px | 12.3 / 10.4 px |
| kp1 误差 mean / median | 14.9 / 12.8 px | 16.0 / 12.9 px |
| kp1 hit@3 / 5 / 10 | 4.7% / 10.9% / 34.6% | 4.3% / 10.3% / 33.5% |
| kp1 \|along\| / perp | 10.8 / 8.3 px | 11.7 / 8.5 px |
| 果柄向量误差 / 角度误差 | 16.2 px / 8.8°（<10° 64.8%） | 17.2 px / 11.0°（<10° 62.8%） |
| conf≥0.25 的 FP | 121 | 261 |

### 关键点
- **kp0 本身就有 11.8–12.3px 误差**，且系统性地向果实内偏（along −6 到 −7px）。任何从 kp0 出发的 grip/junction 公式都会把这份误差 1:1 带下去。
- kp1 的最差案例是"找错柄/叶片"：perp 30–55px（如 2437、1716、1979）。这说明有一部分样本不是"沿柄位置不准"，而是果柄方向就错了。
- 越大的果实 kp1 越差：val 框长 175+ 的桶 kp1 17.1px，0–58 的桶 13.0px（test 18.5 vs 12.3）—— 与"大果柄更长、标注更分散"一致。

### 框
- 9% 漏检，集中在小的、未熟的、被叶/果遮挡的实例（FN 例：1002、1099、1673）。
- 最差框 IoU ~0.50，主要是高或宽错了 35–46%（如 108、49、2094、1531）。
- 框顶边被 kp1 撑高 26–29px（双可见实例），所以**框高本身就耦合了 kp1 的标注**；"框不准"里有一部分其实是采摘点标注的不确定。

### 分割
- 中位 IoU 0.94，边界质量本身很好；最差案例是**密集簇里的实例合并**：IoU 0.23–0.44，预测面积是 GT 的 2–4 倍（856、2247、1686、363）。
- 小框（0–58px）mask IoU 只有 0.77（val）/0.76（test），大框 0.95+ —— 小/远果的分割是主要短板。

---

## 4. 精选最差案例（点击看图）

### 关键点（val）
| 图 | 详情 | 叠加图 |
|---|---|---|
| 2437 | kp1=62.0px，along −27.5，perp 55.6，kp0=38.4 | [kp_2437_g3.jpg](../diagnostics/baseline_val/preds/kp_2437_g3.jpg) |
| 1716 | kp1=51.0px，along −39.4，perp 32.4 | [kp_1716_g4.jpg](../diagnostics/baseline_val/preds/kp_1716_g4.jpg) |
| 1979 | kp1=45.6px，along −30.2，perp 34.1 | [kp_1979_g1.jpg](../diagnostics/baseline_val/preds/kp_1979_g1.jpg) |
| 2506 | kp1=45.4px，along +38.0，perp 24.9 | [kp_2506_g6.jpg](../diagnostics/baseline_val/preds/kp_2506_g6.jpg) |
| 567 | kp1=42.8px，along −22.2，perp 36.6 | [kp_567_g0.jpg](../diagnostics/baseline_val/preds/kp_567_g0.jpg) |

### 框（val）
| 图 | 详情 | 叠加图 |
|---|---|---|
| 108 | IoU 0.502，中心 34.7px，高错 43% | [box_108_g7.jpg](../diagnostics/baseline_val/preds/box_108_g7.jpg) |
| 49 | IoU 0.506，高错 35% | [box_49_g9.jpg](../diagnostics/baseline_val/preds/box_49_g9.jpg) |
| 2094 | IoU 0.506，宽错 34% | [box_2094_g3.jpg](../diagnostics/baseline_val/preds/box_2094_g3.jpg) |
| 1531 | IoU 0.511，宽错 43% | [box_1531_g3.jpg](../diagnostics/baseline_val/preds/box_1531_g3.jpg) |

### 分割（val）
| 图 | 详情 | 叠加图 |
|---|---|---|
| 856 | IoU 0.233，面积比 4.28×（合并） | [mask_856_g3.jpg](../diagnostics/baseline_val/preds/mask_856_g3.jpg) |
| 2247 | IoU 0.243，面积比 3.97× | [mask_2247_g0.jpg](../diagnostics/baseline_val/preds/mask_2247_g0.jpg) |
| 1686 | IoU 0.385，面积比 0.40×（漏一半） | [mask_1686_g0.jpg](../diagnostics/baseline_val/preds/mask_1686_g0.jpg) |
| 363 | IoU 0.391，面积比 2.13× | [mask_363_g3.jpg](../diagnostics/baseline_val/preds/mask_363_g3.jpg) |

> 全部 25+25+25 个最差案例（含 test）在 `diagnostics/*/preds/`，文件名前缀 `kp_` / `box_` / `mask_` / `fn_`。

---

## 5. 对已有实验结论的影响（重要）

1. **p2_grip / p3_p2 / p4_kptw 与基线的对比不能直接横比。**
   - p2_grip 用的是 `labels_grip`（目标定义变了），且目标均值 ≈ 模型已有输出（见 §2.3）。
   - p3/p4 的 `pose mAP50-95` 只有 0.015/0.018，是数据集 yaml 里 `kpt_oks_sigmas: [0.05, 0.025]` 造成的 val OKS 口径，不是模型崩了；train-8 的 0.651 是当时 yaml 还没有这个极小 sigma。**比较 pose mAP 前必须先统一 sigmas。**
   - 训练端已经固定 `sigmas=None`（不影响 loss），但 **val/OKS 仍读 yaml**，所以以后换 yaml 会改指标。
2. **12-04 的 "960 比 640 好" 在 box/mask 上是真的**（+0.04 mask mAP50-95，13σ），但 **pose/pick 的差异都在噪声内**：val 只有 ~374 个可见对，pick_err 均值标准误约 0.7px，13.26 vs 13.76 只有 0.7σ。要比较变体请用 **逐实例配对差值**，并在 test（771 对）上评估。
3. **p1_crop50（16.07px）比基线差**，但它的 run 目录/权重不在服务器上（只有本地 CSV）；如果还要走 crop 路线，需要重新在统一标签口径下跑。
4. 在标注分布对齐之前，**任何在 val/test 上的 pick_err 改进都不能当作模型改进**。当前模型的真实定位能力大约是：垂直方向 8px、角度 9–11°，沿柄方向基本是"输出 train 均值"。

---

## 6. 建议的下一步（按优先级）

1. **先对齐标注分布（最高优先级，实验完整性问题）**
   - 确认 train / val / test 是否来自不同标注批次/标注员；train 的柄长均值比 val/test 长 11–13px。
   - 三个选项：重标 val/test 到 train 规范；重标 train 到 val/test 规范；或从同一标注池**重新随机划分** train/val/test。
   - 在对齐之前，不要用 val/test 的 pick_err 做模型选择。
2. **人工一致性测试**（100–150 个实例，2 人盲标 kp0/kp1，隔天重标一次）
   - 给出标注噪声天花板；如果两人沿柄就差 10px+，那 13px 不能全怪模型。
   - 同时产出干净标签，供后面的确定性目标使用。
3. **如果要确定性目标，先检查目标均值**
   - junction（果柄-果实交界）或 `junction + 固定偏移`；避免再出现 `alpha≈44px ≈ 模型输出` 的 no-op。
   - 同时修沿柄回归本身：OKS 的 `area` 归一化会压低大框的梯度；关键点 decode 每个 anchor 只有 ±1.5 cell 的位移范围，当前仍有 14–15% 的 kp1 落在 GT 框外 → 长柄点可能不可达。可加**显式的沿柄距离损失**、或单独的距离回归头、或 RoIAlign/SimCC head。
4. **模型侧（标签修好后再做）**
   - 训练时打开 `pose_crop`（1.5–3×），推理用同样裁剪；当前 `p1_crop50` 的标签口径和参数需要复核。
   - s 尺度（12M）放最后。
5. **检测/分割**
   - mask 的主要失败是密集簇合并（面积比 2–4×），可尝试更细的 NMS/掩膜后处理或簇内实例增广。
   - FN 主要是小/未熟/遮挡果，可加小目标采样。
6. **汇报口径**
   - 同时报 along/perp 分解、以及"是否落在可见果柄段上/夹爪容差内"；单一 hit@5 对一个本身有 ±10px 标注分歧的目标意义有限。

---

## 7. 复现

诊断脚本：`20261205_server_sync/scripts/diag_all.py`（服务器上也有一份 `/root/autodl-tmp/diag_20261205/scripts/`）。

```bash
python scripts/diag_all.py \
  --weights runs/pose_segment/train-8/weights/best.pt \
  --images /path/to/images/val --labels /path/to/labels/val \
  --imgsz 960 --out <out_dir> --tag val --top 25
```

输出：`report.md`、`summary.json`、`summary.txt`、`per_instance.csv`、`preds/*.jpg`。

---

## 8. 文件清单

```
20261205_server_sync/
  code_snapshot_20261205.tar.gz     # 22 个服务器代码文件（与本地一致）
  server_code/                      # 解压后的快照
  diagnostics/
    baseline_val/                   # report.md + summary + per_instance.csv + preds/ (100)
    baseline_test/                  # 同上
    logs/                           # 服务器诊断日志
    scripts/diag_all.py
  data_artifacts/                   # 3 份数据集 yaml + labels_grip/{train,val,test}
  scripts/                          # 本地诊断/SSH 脚本
  reports/20261205_diagnostics_summary.md   # 本文件
runs/20261205_server_results/
  results_20261204.tar.gz           # 110MB，p2_grip/p3_p2/p4_kptw + weights + logs
  results_20261204/                 # 解压
  runs_lean_20261205.tar.gz         # 34MB，全部 run 的 args/results/曲线 + train-6/8 best.pt
  runs_lean/                        # 解压
```

服务器：任务结束后已执行 `shutdown -h now`。数据盘 `/root/autodl-tmp` 保留；下次开机端口会变，从 AutoDL 控制台取新端口。
