# 草莓 seg-pose 诊断报告 · baseline_val

- 权重：`runs/pose_segment/train-8/weights/best.pt`
- 数据：`/root/autodl-tmp/strawberry_segpose/images/val`（99 张图，568 个 GT 实例）
- imgsz=960，conf=0.001，匹配 IoU≥0.5，耗时 8.9s

## 1. 总体
| 指标 | 数值 |
|---|---|
| 匹配 / GT / FN / FP | 517 / 568 / 51 / 3385（conf≥0.25 的 FP 121；recall 91.0%） |
| 框 IoU（mean/median） | 0.763 / 0.769；占全部 GT：IoU≥0.5 91.0%，≥0.75 50.5% |
| 框中心误差 / 宽误差 / 高误差 | 12.7 / 10.8 (p10 1.5, p90 27.2, n=517) px / 7.2% / 15.0% |
| 掩膜 IoU（mean/median） | 0.896 / 0.941；占全部 GT：IoU≥0.5 88.9%，≥0.75 81.3% |
| kp0 误差（mean/median） | 11.8 / 10.6 px |
| kp0 沿柄 / 垂直 | mean -7.2 px（|along| 8.8）/ perp 5.8 px |
| kp1 误差（mean/median） | 14.9 / 12.8 px；hit@3/5/10 4.7% / 10.9% / 34.6% |
| kp1 沿柄 / 垂直 | mean +2.6 px（|along| 10.8）/ perp 8.3 px |
| 果柄向量误差 / 角度误差 | 16.2 px / 8.8°（<10° 64.8%） |

## 2. 标签几何（这批数据本身的问题）
- kp1 在自身 mask 外：**100.0%**，到轮廓距离 41.0 / 36.4 (p10 20.5, p90 67.4, n=374) px
- kp0 到 mask 轮廓距离（外侧）：5.5 / 1.8 (p10 0.0, p90 17.1, n=396) px
- kp0→kp1 柄长：39.3 / 34.5 (p10 20.3, p90 64.6, n=374) px
- **框顶边 − mask 顶边**：全部实例 -21.3 / -13.0 (p10 -54.6, p90 -1.5, n=568) px；仅 kp0/kp1 双可见（n=374） -31.0 / -29.0 (p10 -62.0, p90 -1.5, n=374) px（负值=框被 kp1 撑到果实上方）
- kp1 落在 GT 框外的比例：14.2%
- 可见度组合 (kp0,kp1) 计数：{'v0_0_v1_0': 172, 'v0_1_v1_2': 99, 'v0_2_v1_2': 97, 'v0_1_v1_1': 127, 'v0_1_v1_0': 20, 'v0_2_v1_1': 51, 'v0_2_v1_0': 2}

## 3. 误差按框大小分组
| 框长边 (px) | n | box IoU | mask IoU | kp1 err (px) | kp1 hit@5 |
|---|---|---|---|---|---|
| 0–58 | 129 | 0.773 | 0.773 | 13.0 | 16.7% |
| 58–118 | 128 | 0.733 | 0.904 | 12.0 | 16.7% |
| 118–175 | 130 | 0.780 | 0.938 | 15.1 | 8.8% |
| 175–∞ | 130 | 0.765 | 0.966 | 17.1 | 7.9% |

## 4. 误差按 kp1 离 mask 的距离分组
| kp1 在 mask 外 (px) | n | kp1 err (px) | along (px) | perp (px) |
|---|---|---|---|---|
| 0–36 | 171 | 15.1 | +6.4 | 8.6 |
| 36–50 | 85 | 12.8 | +3.9 | 7.1 |
| 50–69 | 51 | 15.0 | -1.5 | 9.0 |
| 69–∞ | 34 | 19.4 | -13.9 | 8.6 |

## 5. 最差案例
### 关键点最差（kp1 误差）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 2437.png | kp1=62.0px along=-27.5 perp=55.6  kp0=38.4 | [看](preds/kp_2437_g3.jpg) |
| 1716.png | kp1=51.0px along=-39.4 perp=32.4  kp0=35.5 | [看](preds/kp_1716_g4.jpg) |
| 1979.png | kp1=45.6px along=-30.2 perp=34.1  kp0=10.3 | [看](preds/kp_1979_g1.jpg) |
| 2506.png | kp1=45.4px along=+38.0 perp=24.9  kp0=21.1 | [看](preds/kp_2506_g6.jpg) |
| 567.png | kp1=42.8px along=-22.2 perp=36.6  kp0=28.7 | [看](preds/kp_567_g0.jpg) |
| 7.png | kp1=42.6px along=-18.3 perp=38.5  kp0=34.5 | [看](preds/kp_7_g1.jpg) |
| 759.png | kp1=40.2px along=+35.1 perp=19.5  kp0=4.9 | [看](preds/kp_759_g2.jpg) |
| 1272.png | kp1=39.4px along=-38.7 perp=7.1  kp0=11.8 | [看](preds/kp_1272_g2.jpg) |
| 2561.png | kp1=39.3px along=+37.5 perp=11.6  kp0=21.3 | [看](preds/kp_2561_g3.jpg) |
| 3064.png | kp1=38.5px along=-38.2 perp=5.4  kp0=37.4 | [看](preds/kp_3064_g5.jpg) |
| 363.png | kp1=36.4px along=-22.4 perp=28.6  kp0=16.5 | [看](preds/kp_363_g2.jpg) |
| 363.png | kp1=35.2px along=+29.8 perp=18.8  kp0=7.9 | [看](preds/kp_363_g8.jpg) |
| 404.png | kp1=34.2px along=+10.4 perp=32.6  kp0=17.0 | [看](preds/kp_404_g5.jpg) |
| 2970.png | kp1=34.0px along=-32.6 perp=9.5  kp0=16.6 | [看](preds/kp_2970_g2.jpg) |
| 117.png | kp1=33.9px along=+31.2 perp=13.4  kp0=9.5 | [看](preds/kp_117_g5.jpg) |
| 1685.png | kp1=33.8px along=-18.2 perp=28.5  kp0=20.3 | [看](preds/kp_1685_g2.jpg) |
| 2780.png | kp1=33.7px along=+25.7 perp=21.8  kp0=9.6 | [看](preds/kp_2780_g1.jpg) |
| 2746.png | kp1=33.5px along=+21.8 perp=25.4  kp0=13.7 | [看](preds/kp_2746_g1.jpg) |
| 2506.png | kp1=33.1px along=+32.9 perp=3.1  kp0=9.6 | [看](preds/kp_2506_g9.jpg) |
| 363.png | kp1=32.7px along=+1.1 perp=32.7  kp0=25.4 | [看](preds/kp_363_g6.jpg) |
| 1561.png | kp1=32.6px along=-29.6 perp=13.6  kp0=8.8 | [看](preds/kp_1561_g0.jpg) |
| 1561.png | kp1=32.1px along=-32.1 perp=2.1  kp0=10.1 | [看](preds/kp_1561_g1.jpg) |
| 363.png | kp1=32.1px along=-16.0 perp=27.8  kp0=13.1 | [看](preds/kp_363_g1.jpg) |
| 1813.png | kp1=31.7px along=+28.7 perp=13.4  kp0=7.4 | [看](preds/kp_1813_g4.jpg) |
| 1029.png | kp1=31.4px along=+2.1 perp=31.3  kp0=15.4 | [看](preds/kp_1029_g1.jpg) |

### 框最差（IoU 最低）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 108.png | boxIoU=0.502 ctr=34.7px w/h err=0.10/0.43 | [看](preds/box_108_g7.jpg) |
| 49.png | boxIoU=0.506 ctr=4.6px w/h err=0.04/0.35 | [看](preds/box_49_g9.jpg) |
| 2094.png | boxIoU=0.506 ctr=9.5px w/h err=0.34/0.01 | [看](preds/box_2094_g3.jpg) |
| 1531.png | boxIoU=0.511 ctr=12.1px w/h err=0.43/0.08 | [看](preds/box_1531_g3.jpg) |
| 1029.png | boxIoU=0.513 ctr=20.8px w/h err=0.09/0.41 | [看](preds/box_1029_g5.jpg) |
| 916.png | boxIoU=0.521 ctr=15.9px w/h err=0.44/0.07 | [看](preds/box_916_g8.jpg) |
| 526.png | boxIoU=0.524 ctr=5.0px w/h err=0.04/0.46 | [看](preds/box_526_g0.jpg) |
| 3026.png | boxIoU=0.529 ctr=11.9px w/h err=0.36/0.09 | [看](preds/box_3026_g4.jpg) |
| 2121.png | boxIoU=0.531 ctr=17.1px w/h err=0.40/0.08 | [看](preds/box_2121_g2.jpg) |
| 1783.png | boxIoU=0.542 ctr=14.7px w/h err=0.40/0.03 | [看](preds/box_1783_g0.jpg) |
| 108.png | boxIoU=0.546 ctr=16.7px w/h err=0.03/0.35 | [看](preds/box_108_g5.jpg) |
| 710.png | boxIoU=0.546 ctr=35.7px w/h err=0.23/0.35 | [看](preds/box_710_g3.jpg) |
| 1783.png | boxIoU=0.547 ctr=18.9px w/h err=0.08/0.40 | [看](preds/box_1783_g2.jpg) |
| 192.png | boxIoU=0.548 ctr=17.2px w/h err=0.37/0.07 | [看](preds/box_192_g2.jpg) |
| 2867.png | boxIoU=0.549 ctr=14.0px w/h err=0.35/0.15 | [看](preds/box_2867_g3.jpg) |
| 2247.png | boxIoU=0.552 ctr=11.2px w/h err=0.05/0.05 | [看](preds/box_2247_g0.jpg) |
| 2295.png | boxIoU=0.554 ctr=7.4px w/h err=0.11/0.32 | [看](preds/box_2295_g5.jpg) |
| 1803.png | boxIoU=0.558 ctr=26.2px w/h err=0.41/0.04 | [看](preds/box_1803_g1.jpg) |
| 1426.png | boxIoU=0.564 ctr=24.8px w/h err=0.15/0.34 | [看](preds/box_1426_g7.jpg) |
| 2236.png | boxIoU=0.564 ctr=22.1px w/h err=0.04/0.40 | [看](preds/box_2236_g0.jpg) |
| 2105.png | boxIoU=0.564 ctr=6.4px w/h err=0.25/0.25 | [看](preds/box_2105_g6.jpg) |
| 824.png | boxIoU=0.564 ctr=30.1px w/h err=0.02/0.41 | [看](preds/box_824_g2.jpg) |
| 49.png | boxIoU=0.568 ctr=7.2px w/h err=0.25/0.01 | [看](preds/box_49_g7.jpg) |
| 878.png | boxIoU=0.569 ctr=21.0px w/h err=0.35/0.10 | [看](preds/box_878_g0.jpg) |
| 1686.png | boxIoU=0.570 ctr=8.2px w/h err=0.15/0.18 | [看](preds/box_1686_g0.jpg) |

### 分割最差（mask IoU 最低）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 856.png | maskIoU=0.233 area ratio=4.28 | [看](preds/mask_856_g3.jpg) |
| 2247.png | maskIoU=0.243 area ratio=3.97 | [看](preds/mask_2247_g0.jpg) |
| 1686.png | maskIoU=0.385 area ratio=0.40 | [看](preds/mask_1686_g0.jpg) |
| 856.png | maskIoU=0.386 area ratio=1.51 | [看](preds/mask_856_g0.jpg) |
| 949.png | maskIoU=0.388 area ratio=2.55 | [看](preds/mask_949_g0.jpg) |
| 363.png | maskIoU=0.391 area ratio=2.13 | [看](preds/mask_363_g3.jpg) |
| 363.png | maskIoU=0.398 area ratio=1.99 | [看](preds/mask_363_g2.jpg) |
| 526.png | maskIoU=0.410 area ratio=0.62 | [看](preds/mask_526_g0.jpg) |
| 2506.png | maskIoU=0.413 area ratio=2.10 | [看](preds/mask_2506_g5.jpg) |
| 3026.png | maskIoU=0.444 area ratio=0.44 | [看](preds/mask_3026_g6.jpg) |
| 916.png | maskIoU=0.484 area ratio=1.91 | [看](preds/mask_916_g3.jpg) |
| 1029.png | maskIoU=0.487 area ratio=1.70 | [看](preds/mask_1029_g4.jpg) |
| 49.png | maskIoU=0.502 area ratio=1.11 | [看](preds/mask_49_g7.jpg) |
| 192.png | maskIoU=0.543 area ratio=1.70 | [看](preds/mask_192_g4.jpg) |
| 1717.png | maskIoU=0.543 area ratio=1.46 | [看](preds/mask_1717_g6.jpg) |
| 108.png | maskIoU=0.549 area ratio=1.19 | [看](preds/mask_108_g7.jpg) |
| 710.png | maskIoU=0.582 area ratio=1.69 | [看](preds/mask_710_g0.jpg) |
| 192.png | maskIoU=0.587 area ratio=1.62 | [看](preds/mask_192_g7.jpg) |
| 1367.png | maskIoU=0.596 area ratio=1.56 | [看](preds/mask_1367_g3.jpg) |
| 1478.png | maskIoU=0.597 area ratio=1.63 | [看](preds/mask_1478_g1.jpg) |
| 1286.png | maskIoU=0.598 area ratio=0.85 | [看](preds/mask_1286_g1.jpg) |
| 2247.png | maskIoU=0.606 area ratio=1.34 | [看](preds/mask_2247_g5.jpg) |
| 1685.png | maskIoU=0.610 area ratio=1.30 | [看](preds/mask_1685_g9.jpg) |
| 916.png | maskIoU=0.632 area ratio=1.53 | [看](preds/mask_916_g9.jpg) |
| 1147.png | maskIoU=0.636 area ratio=1.23 | [看](preds/mask_1147_g7.jpg) |

### 漏检（FN）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 1002.png | MISS  cls=1 | [看](preds/fn_1002_g5.jpg) |
| 108.png | MISS  cls=1 | [看](preds/fn_108_g0.jpg) |
| 108.png | MISS  cls=1 | [看](preds/fn_108_g1.jpg) |
| 1099.png | MISS  cls=1 | [看](preds/fn_1099_g0.jpg) |
| 1099.png | MISS  cls=0 | [看](preds/fn_1099_g2.jpg) |
| 1112.png | MISS  cls=1 | [看](preds/fn_1112_g1.jpg) |
| 1147.png | MISS  cls=1 | [看](preds/fn_1147_g0.jpg) |
| 1147.png | MISS  cls=1 | [看](preds/fn_1147_g2.jpg) |
| 117.png | MISS  cls=1 | [看](preds/fn_117_g2.jpg) |
| 1272.png | MISS  cls=1 | [看](preds/fn_1272_g0.jpg) |
| 1286.png | MISS  cls=1 | [看](preds/fn_1286_g0.jpg) |
| 1360.png | MISS  cls=0 | [看](preds/fn_1360_g0.jpg) |
| 1360.png | MISS  cls=0 | [看](preds/fn_1360_g2.jpg) |
| 1367.png | MISS  cls=1 | [看](preds/fn_1367_g4.jpg) |
| 1426.png | MISS  cls=0 | [看](preds/fn_1426_g0.jpg) |
| 1531.png | MISS  cls=1 | [看](preds/fn_1531_g0.jpg) |
| 1531.png | MISS  cls=1 | [看](preds/fn_1531_g5.jpg) |
| 1673.png | MISS  cls=1 | [看](preds/fn_1673_g1.jpg) |
| 1673.png | MISS  cls=1 | [看](preds/fn_1673_g2.jpg) |
| 1673.png | MISS  cls=1 | [看](preds/fn_1673_g7.jpg) |
| 1716.png | MISS  cls=0 | [看](preds/fn_1716_g1.jpg) |
| 1717.png | MISS  cls=1 | [看](preds/fn_1717_g0.jpg) |
| 1717.png | MISS  cls=1 | [看](preds/fn_1717_g2.jpg) |
| 1740.png | MISS  cls=1 | [看](preds/fn_1740_g1.jpg) |
| 1740.png | MISS  cls=0 | [看](preds/fn_1740_g7.jpg) |

## 6. 结论（自动生成）
- kp1 误差沿柄 10.8px、垂直 8.3px，各向差异不大。
- **kp0（fruit_top）误差 11.8px**，与 kp1 误差相关系数 +0.31；任何从 kp0 出发的 grip/junction 公式都会把这部分误差 1:1 带下去。
- 框高相对误差与 |kp1 along| 的相关系数：-0.03（框高误差会通过 0.3×框长 这类公式直接传到采摘点）。
- 框中心误差与 kp1 误差的相关系数：+0.03。
- 检测：recall 91.0%，FN 51，FP 3385；框 IoU 中位 0.769。
- 分割：mask IoU 中位 0.941。
- 标签：kp1 在 mask 外 100.0%（仅可见），双可见实例框顶比 mask 顶高 29px —— 检测框本身编码了 kp1 的位置。