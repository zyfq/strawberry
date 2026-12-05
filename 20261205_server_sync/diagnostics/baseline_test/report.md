# 草莓 seg-pose 诊断报告 · baseline_test

- 权重：`runs/pose_segment/train-8/weights/best.pt`
- 数据：`/root/autodl-tmp/strawberry_segpose/images/test`（199 张图，1127 个 GT 实例）
- imgsz=960，conf=0.001，匹配 IoU≥0.5，耗时 15.8s

## 1. 总体
| 指标 | 数值 |
|---|---|
| 匹配 / GT / FN / FP | 1025 / 1127 / 102 / 7077（conf≥0.25 的 FP 261；recall 90.9%） |
| 框 IoU（mean/median） | 0.761 / 0.765；占全部 GT：IoU≥0.5 90.9%，≥0.75 52.4% |
| 框中心误差 / 宽误差 / 高误差 | 12.0 / 9.8 (p10 1.6, p90 26.1, n=1025) px / 7.4% / 14.5% |
| 掩膜 IoU（mean/median） | 0.887 / 0.938；占全部 GT：IoU≥0.5 88.8%，≥0.75 80.7% |
| kp0 误差（mean/median） | 12.3 / 10.4 px |
| kp0 沿柄 / 垂直 | mean -6.2 px（|along| 9.1）/ perp 6.0 px |
| kp1 误差（mean/median） | 16.0 / 12.9 px；hit@3/5/10 4.3% / 10.3% / 33.5% |
| kp1 沿柄 / 垂直 | mean +4.5 px（|along| 11.7）/ perp 8.5 px |
| 果柄向量误差 / 角度误差 | 17.2 px / 11.0°（<10° 62.8%） |

## 2. 标签几何（这批数据本身的问题）
- kp1 在自身 mask 外：**99.4%**，到轮廓距离 39.3 / 36.1 (p10 17.9, p90 65.0, n=771) px
- kp0 到 mask 轮廓距离（外侧）：6.4 / 2.2 (p10 0.0, p90 18.3, n=788) px
- kp0→kp1 柄长：37.5 / 33.6 (p10 19.9, p90 61.3, n=771) px
- **框顶边 − mask 顶边**：全部实例 -20.6 / -14.0 (p10 -53.0, p90 -1.5, n=1127) px；仅 kp0/kp1 双可见（n=771） -28.9 / -26.0 (p10 -59.0, p90 -1.5, n=771) px（负值=框被 kp1 撑到果实上方）
- kp1 落在 GT 框外的比例：15.3%
- 可见度组合 (kp0,kp1) 计数：{'v0_1_v1_1': 281, 'v0_2_v1_1': 136, 'v0_2_v1_2': 174, 'v0_1_v1_2': 180, 'v0_0_v1_0': 339, 'v0_1_v1_0': 17}

## 3. 误差按框大小分组
| 框长边 (px) | n | box IoU | mask IoU | kp1 err (px) | kp1 hit@5 |
|---|---|---|---|---|---|
| 0–56 | 254 | 0.765 | 0.764 | 12.3 | 15.0% |
| 56–108 | 258 | 0.759 | 0.892 | 13.9 | 12.3% |
| 108–176 | 256 | 0.760 | 0.942 | 15.4 | 11.6% |
| 176–∞ | 257 | 0.761 | 0.947 | 18.5 | 7.1% |

## 4. 误差按 kp1 离 mask 的距离分组
| kp1 在 mask 外 (px) | n | kp1 err (px) | along (px) | perp (px) |
|---|---|---|---|---|
| 0–0 | 2 | 40.4 | -27.7 | 23.4 |
| 0–35 | 349 | 15.3 | +6.9 | 7.6 |
| 35–48 | 175 | 15.5 | +4.1 | 8.4 |
| 48–64 | 105 | 15.4 | +6.8 | 8.7 |
| 64–∞ | 71 | 21.1 | -8.5 | 12.1 |

## 5. 最差案例
### 关键点最差（kp1 误差）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 473.png | kp1=159.6px along=-144.7 perp=67.5  kp0=76.1 | [看](preds/kp_473_g1.jpg) |
| 905.png | kp1=121.7px along=+119.5 perp=23.3  kp0=97.9 | [看](preds/kp_905_g6.jpg) |
| 238.png | kp1=120.6px along=-118.4 perp=22.8  kp0=83.9 | [看](preds/kp_238_g0.jpg) |
| 721.png | kp1=93.5px along=-65.6 perp=66.7  kp0=41.2 | [看](preds/kp_721_g1.jpg) |
| 2114.png | kp1=75.5px along=-67.2 perp=34.4  kp0=49.3 | [看](preds/kp_2114_g9.jpg) |
| 2461.png | kp1=71.7px along=-65.2 perp=29.9  kp0=66.1 | [看](preds/kp_2461_g0.jpg) |
| 858.png | kp1=70.0px along=-59.5 perp=36.9  kp0=77.2 | [看](preds/kp_858_g7.jpg) |
| 473.png | kp1=66.5px along=-36.0 perp=55.9  kp0=32.5 | [看](preds/kp_473_g3.jpg) |
| 1669.png | kp1=65.7px along=-57.4 perp=31.9  kp0=11.8 | [看](preds/kp_1669_g6.jpg) |
| 637.png | kp1=65.3px along=+18.1 perp=62.8  kp0=54.4 | [看](preds/kp_637_g0.jpg) |
| 3056.png | kp1=64.2px along=+59.3 perp=24.6  kp0=38.7 | [看](preds/kp_3056_g3.jpg) |
| 1251.png | kp1=60.1px along=-54.3 perp=25.6  kp0=30.1 | [看](preds/kp_1251_g2.jpg) |
| 1873.png | kp1=59.6px along=+2.6 perp=59.6  kp0=36.2 | [看](preds/kp_1873_g3.jpg) |
| 2142.png | kp1=57.1px along=-56.0 perp=11.1  kp0=17.1 | [看](preds/kp_2142_g5.jpg) |
| 2422.png | kp1=54.0px along=-46.8 perp=26.9  kp0=29.0 | [看](preds/kp_2422_g3.jpg) |
| 920.png | kp1=54.0px along=+36.0 perp=40.2  kp0=31.5 | [看](preds/kp_920_g2.jpg) |
| 1539.png | kp1=52.5px along=-36.7 perp=37.5  kp0=35.3 | [看](preds/kp_1539_g0.jpg) |
| 1669.png | kp1=50.2px along=+40.7 perp=29.3  kp0=41.3 | [看](preds/kp_1669_g0.jpg) |
| 2941.png | kp1=47.7px along=-30.5 perp=36.6  kp0=26.3 | [看](preds/kp_2941_g1.jpg) |
| 2651.png | kp1=43.4px along=+33.3 perp=27.9  kp0=5.9 | [看](preds/kp_2651_g1.jpg) |
| 1704.png | kp1=42.7px along=+42.5 perp=4.2  kp0=30.1 | [看](preds/kp_1704_g0.jpg) |
| 1080.png | kp1=42.6px along=-42.6 perp=1.3  kp0=34.6 | [看](preds/kp_1080_g3.jpg) |
| 1992.png | kp1=42.4px along=+41.9 perp=6.6  kp0=30.9 | [看](preds/kp_1992_g7.jpg) |
| 1899.png | kp1=42.0px along=+41.2 perp=8.3  kp0=26.8 | [看](preds/kp_1899_g3.jpg) |
| 2452.png | kp1=42.0px along=+41.3 perp=7.3  kp0=10.8 | [看](preds/kp_2452_g3.jpg) |

### 框最差（IoU 最低）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 238.png | boxIoU=0.500 ctr=18.7px w/h err=0.42/0.14 | [看](preds/box_238_g0.jpg) |
| 8.png | boxIoU=0.501 ctr=7.2px w/h err=0.44/0.09 | [看](preds/box_8_g6.jpg) |
| 2796.png | boxIoU=0.509 ctr=22.3px w/h err=0.22/0.34 | [看](preds/box_2796_g7.jpg) |
| 1135.png | boxIoU=0.510 ctr=12.7px w/h err=0.30/0.00 | [看](preds/box_1135_g4.jpg) |
| 3058.png | boxIoU=0.512 ctr=16.4px w/h err=0.31/0.26 | [看](preds/box_3058_g3.jpg) |
| 2402.png | boxIoU=0.512 ctr=3.7px w/h err=0.08/0.04 | [看](preds/box_2402_g11.jpg) |
| 1899.png | boxIoU=0.514 ctr=20.1px w/h err=0.43/0.10 | [看](preds/box_1899_g2.jpg) |
| 44.png | boxIoU=0.514 ctr=32.3px w/h err=0.05/0.43 | [看](preds/box_44_g2.jpg) |
| 699.png | boxIoU=0.518 ctr=8.5px w/h err=0.43/0.09 | [看](preds/box_699_g2.jpg) |
| 1587.png | boxIoU=0.519 ctr=18.0px w/h err=0.44/0.05 | [看](preds/box_1587_g3.jpg) |
| 2656.png | boxIoU=0.519 ctr=23.5px w/h err=0.02/0.28 | [看](preds/box_2656_g1.jpg) |
| 1784.png | boxIoU=0.522 ctr=3.1px w/h err=0.42/0.08 | [看](preds/box_1784_g10.jpg) |
| 443.png | boxIoU=0.523 ctr=14.1px w/h err=0.21/0.32 | [看](preds/box_443_g4.jpg) |
| 2972.png | boxIoU=0.523 ctr=11.8px w/h err=0.37/0.05 | [看](preds/box_2972_g4.jpg) |
| 2731.png | boxIoU=0.526 ctr=1.3px w/h err=0.27/0.50 | [看](preds/box_2731_g3.jpg) |
| 809.png | boxIoU=0.526 ctr=46.0px w/h err=0.37/0.23 | [看](preds/box_809_g1.jpg) |
| 1669.png | boxIoU=0.536 ctr=32.9px w/h err=0.32/0.21 | [看](preds/box_1669_g6.jpg) |
| 1992.png | boxIoU=0.538 ctr=33.4px w/h err=0.27/0.12 | [看](preds/box_1992_g6.jpg) |
| 2532.png | boxIoU=0.540 ctr=6.7px w/h err=0.15/0.37 | [看](preds/box_2532_g0.jpg) |
| 2210.png | boxIoU=0.543 ctr=6.8px w/h err=0.24/0.28 | [看](preds/box_2210_g3.jpg) |
| 787.png | boxIoU=0.544 ctr=31.4px w/h err=0.42/0.10 | [看](preds/box_787_g2.jpg) |
| 2461.png | boxIoU=0.545 ctr=36.7px w/h err=0.22/0.01 | [看](preds/box_2461_g0.jpg) |
| 2114.png | boxIoU=0.547 ctr=9.1px w/h err=0.10/0.58 | [看](preds/box_2114_g7.jpg) |
| 3099.png | boxIoU=0.547 ctr=17.6px w/h err=0.18/0.33 | [看](preds/box_3099_g1.jpg) |
| 721.png | boxIoU=0.547 ctr=17.5px w/h err=0.42/0.05 | [看](preds/box_721_g0.jpg) |

### 分割最差（mask IoU 最低）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 8.png | maskIoU=0.000 area ratio=1.81 | [看](preds/mask_8_g6.jpg) |
| 809.png | maskIoU=0.000 area ratio=10.05 | [看](preds/mask_809_g1.jpg) |
| 2155.png | maskIoU=0.047 area ratio=20.98 | [看](preds/mask_2155_g3.jpg) |
| 2532.png | maskIoU=0.075 area ratio=1.19 | [看](preds/mask_2532_g1.jpg) |
| 2422.png | maskIoU=0.113 area ratio=0.65 | [看](preds/mask_2422_g3.jpg) |
| 2210.png | maskIoU=0.140 area ratio=1.55 | [看](preds/mask_2210_g3.jpg) |
| 2085.png | maskIoU=0.172 area ratio=3.37 | [看](preds/mask_2085_g11.jpg) |
| 223.png | maskIoU=0.188 area ratio=2.66 | [看](preds/mask_223_g6.jpg) |
| 1135.png | maskIoU=0.192 area ratio=4.61 | [看](preds/mask_1135_g4.jpg) |
| 2461.png | maskIoU=0.234 area ratio=4.27 | [看](preds/mask_2461_g0.jpg) |
| 905.png | maskIoU=0.287 area ratio=1.22 | [看](preds/mask_905_g1.jpg) |
| 1669.png | maskIoU=0.301 area ratio=1.20 | [看](preds/mask_1669_g0.jpg) |
| 2656.png | maskIoU=0.339 area ratio=2.65 | [看](preds/mask_2656_g3.jpg) |
| 2085.png | maskIoU=0.356 area ratio=1.20 | [看](preds/mask_2085_g5.jpg) |
| 2422.png | maskIoU=0.359 area ratio=2.74 | [看](preds/mask_2422_g0.jpg) |
| 609.png | maskIoU=0.365 area ratio=2.58 | [看](preds/mask_609_g2.jpg) |
| 2059.png | maskIoU=0.367 area ratio=2.56 | [看](preds/mask_2059_g1.jpg) |
| 2731.png | maskIoU=0.367 area ratio=2.66 | [看](preds/mask_2731_g3.jpg) |
| 926.png | maskIoU=0.392 area ratio=2.33 | [看](preds/mask_926_g0.jpg) |
| 787.png | maskIoU=0.403 area ratio=2.28 | [看](preds/mask_787_g2.jpg) |
| 1467.png | maskIoU=0.434 area ratio=2.19 | [看](preds/mask_1467_g4.jpg) |
| 2603.png | maskIoU=0.467 area ratio=2.11 | [看](preds/mask_2603_g1.jpg) |
| 514.png | maskIoU=0.490 area ratio=1.03 | [看](preds/mask_514_g7.jpg) |
| 514.png | maskIoU=0.497 area ratio=1.95 | [看](preds/mask_514_g8.jpg) |
| 1784.png | maskIoU=0.502 area ratio=0.50 | [看](preds/mask_1784_g10.jpg) |

### 漏检（FN）

| 图 | 详情 | 叠加图 |
|---|---|---|
| 1135.png | MISS  cls=1 | [看](preds/fn_1135_g3.jpg) |
| 1156.png | MISS  cls=0 | [看](preds/fn_1156_g0.jpg) |
| 1218.png | MISS  cls=1 | [看](preds/fn_1218_g3.jpg) |
| 1263.png | MISS  cls=1 | [看](preds/fn_1263_g2.jpg) |
| 1323.png | MISS  cls=0 | [看](preds/fn_1323_g0.jpg) |
| 1366.png | MISS  cls=1 | [看](preds/fn_1366_g0.jpg) |
| 1366.png | MISS  cls=1 | [看](preds/fn_1366_g5.jpg) |
| 1395.png | MISS  cls=1 | [看](preds/fn_1395_g0.jpg) |
| 1412.png | MISS  cls=1 | [看](preds/fn_1412_g3.jpg) |
| 1467.png | MISS  cls=1 | [看](preds/fn_1467_g1.jpg) |
| 15.png | MISS  cls=1 | [看](preds/fn_15_g1.jpg) |
| 15.png | MISS  cls=1 | [看](preds/fn_15_g2.jpg) |
| 1539.png | MISS  cls=1 | [看](preds/fn_1539_g1.jpg) |
| 1578.png | MISS  cls=1 | [看](preds/fn_1578_g1.jpg) |
| 1580.png | MISS  cls=1 | [看](preds/fn_1580_g0.jpg) |
| 1580.png | MISS  cls=1 | [看](preds/fn_1580_g3.jpg) |
| 1587.png | MISS  cls=1 | [看](preds/fn_1587_g6.jpg) |
| 1621.png | MISS  cls=1 | [看](preds/fn_1621_g6.jpg) |
| 1628.png | MISS  cls=1 | [看](preds/fn_1628_g2.jpg) |
| 1633.png | MISS  cls=1 | [看](preds/fn_1633_g3.jpg) |
| 1669.png | MISS  cls=1 | [看](preds/fn_1669_g8.jpg) |
| 1670.png | MISS  cls=1 | [看](preds/fn_1670_g1.jpg) |
| 1670.png | MISS  cls=1 | [看](preds/fn_1670_g2.jpg) |
| 1715.png | MISS  cls=1 | [看](preds/fn_1715_g3.jpg) |
| 1773.png | MISS  cls=1 | [看](preds/fn_1773_g8.jpg) |

## 6. 结论（自动生成）
- kp1 误差沿柄 11.7px、垂直 8.5px，各向差异不大。
- **kp0（fruit_top）误差 12.3px**，与 kp1 误差相关系数 +0.65；任何从 kp0 出发的 grip/junction 公式都会把这部分误差 1:1 带下去。
- 框高相对误差与 |kp1 along| 的相关系数：-0.16（框高误差会通过 0.3×框长 这类公式直接传到采摘点）。
- 框中心误差与 kp1 误差的相关系数：-0.01。
- 检测：recall 90.9%，FN 102，FP 7077；框 IoU 中位 0.765。
- 分割：mask IoU 中位 0.938。
- 标签：kp1 在 mask 外 99.4%（仅可见），双可见实例框顶比 mask 顶高 26px —— 检测框本身编码了 kp1 的位置。