# Catalog and inversion parameter comparison

[中文](#中文)

| Parameter | PSO point estimate | Bayesian median [95% posterior interval] |
|---|---:|---:|
| UTM easting x | 606.593 km | 606.124 km[603.608 km, 609.858 km] |
| UTM northing y | 3831.533 km | 3831.614 km[3829.919 km, 3832.325 km] |
| Strike | 276.3° | 272.9°[262.7°, 293.7°] |
| Dip | 66.0° | 74.9°[66.2°, 88.5°] |
| Fault top depth | 1.60 km | 2.01 km[0.46 km, 4.35 km] |
| Down-dip width | 14.10 km | 15.67 km[4.48 km, 33.84 km] |
| Along-strike length | 13.02 km | 7.90 km[2.05 km, 25.46 km] |

Intervals span the 2.5th to 97.5th posterior percentiles. The Bayesian distributed-slip inversion uses the joint MAP geometry. The run failed its mixing diagnostic, so the quantiles are exploratory.

### Model point estimates and earthquake catalogs

| Source | ID / solution | Mw | M₀ (N·m) | Hypocentral depth (km) | Centroid depth (km) | Fault top depth (km) | Strike / dip / rake (°) |
|---|---|---:|---:|---:|---:|---:|---|
| PSO uniform | 20180825_Mw6p0 | 5.74 | 5.148e+17 | — | 8.04 | 1.60 | 276.34 / 66.00 / 43.00 |
| PSO distributed | 20180825_Mw6p0 | 5.93 | 9.891e+17 | — | 7.18 | 0.00 | 276.34 / 66.00 / 19.80 |
| Bayesian MAP uniform | 20180825_Mw6p0 | 5.98 | 1.161e+18 | — | 8.60 | 1.98 | 267.68 / 83.40 / 5.44 |
| Bayesian MAP distributed | 20180825_Mw6p0 | 5.99 | 1.227e+18 | — | 8.47 | 0.00 | 267.68 / 83.40 / 10.19 |
| GCMT | C201808252213A NP1 | 6.00 | 1.265e+18 | 10.00 | 16.00 | — | 359.00 / 73.00 / -176.00 |
| GCMT | C201808252213A NP2 | 6.00 | 1.265e+18 | 10.00 | 16.00 | — | 268.00 / 86.00 / -17.00 |
| USGS event | us1000ghda mww | 6.00 | — | 10.00 | — | — | — / — / — |
| USGS mechanism | us_1000ghda_mww NP1 | 6.00 | 1.200e+18 | — | 13.50 | — | 359.61 / 58.88 / -170.72 |
| USGS mechanism | us_1000ghda_mww NP2 | 6.00 | 1.200e+18 | — | 13.50 | — | 264.78 / 82.06 / -31.46 |

| Source | Location type | Longitude (°) | Latitude (°) |
|---|---|---:|---:|
| PSO uniform | Slip centroid | 46.16656 | 34.64578 |
| PSO distributed | Slip centroid | 46.18222 | 34.64073 |
| Bayesian MAP uniform | Slip centroid | 46.19328 | 34.62855 |
| Bayesian MAP distributed | Slip centroid | 46.18784 | 34.62829 |
| GCMT | Reference hypocenter | 46.24000 | 34.61000 |
| GCMT | Centroid | 46.10000 | 34.49000 |
| USGS | Hypocenter | 46.24220 | 34.61110 |
| USGS mechanism | Centroid | 46.26620 | 34.87200 |

PSOKINV centroids are weighted by scalar moment across subfaults. Distributed rake is computed from the area-weighted slip vector. The tables distinguish catalog hypocentral and centroid depths from fault top depth. NP1 and NP2 are the catalog nodal planes.

## 中文

| 参数 | PSO 点估计 | 贝叶斯中位数 [95% 后验区间] |
|---|---:|---:|
| UTM 东向 x | 606.593 km | 606.124 km[603.608 km, 609.858 km] |
| UTM 北向 y | 3831.533 km | 3831.614 km[3829.919 km, 3832.325 km] |
| 走向 | 276.3° | 272.9°[262.7°, 293.7°] |
| 倾角 | 66.0° | 74.9°[66.2°, 88.5°] |
| 断层顶深 | 1.60 km | 2.01 km[0.46 km, 4.35 km] |
| 沿倾向宽度 | 14.10 km | 15.67 km[4.48 km, 33.84 km] |
| 沿走向长度 | 13.02 km | 7.90 km[2.05 km, 25.46 km] |

各区间为第 2.5%–97.5% 分位数。贝叶斯分布滑动反演采用联合 MAP 几何。 本次采样未通过预设混合诊断，区间供探索。

#### 模型点估计与地震目录

| 来源 | ID / 解 | Mw | M₀ (N·m) | 震源深度 (km) | 质心深度 (km) | 断层顶深 (km) | 走向 / 倾角 / 滑动角 (°) |
|---|---|---:|---:|---:|---:|---:|---|
| PSO 均匀 | 20180825_Mw6p0 | 5.74 | 5.148e+17 | — | 8.04 | 1.60 | 276.34 / 66.00 / 43.00 |
| PSO 分布 | 20180825_Mw6p0 | 5.93 | 9.891e+17 | — | 7.18 | 0.00 | 276.34 / 66.00 / 19.80 |
| 贝叶斯 MAP 均匀 | 20180825_Mw6p0 | 5.98 | 1.161e+18 | — | 8.60 | 1.98 | 267.68 / 83.40 / 5.44 |
| 贝叶斯 MAP 分布 | 20180825_Mw6p0 | 5.99 | 1.227e+18 | — | 8.47 | 0.00 | 267.68 / 83.40 / 10.19 |
| GCMT | C201808252213A NP1 | 6.00 | 1.265e+18 | 10.00 | 16.00 | — | 359.00 / 73.00 / -176.00 |
| GCMT | C201808252213A NP2 | 6.00 | 1.265e+18 | 10.00 | 16.00 | — | 268.00 / 86.00 / -17.00 |
| USGS 事件 | us1000ghda mww | 6.00 | — | 10.00 | — | — | — / — / — |
| USGS 机制 | us_1000ghda_mww NP1 | 6.00 | 1.200e+18 | — | 13.50 | — | 359.61 / 58.88 / -170.72 |
| USGS 机制 | us_1000ghda_mww NP2 | 6.00 | 1.200e+18 | — | 13.50 | — | 264.78 / 82.06 / -31.46 |

| 来源 | 位置类型 | 经度 (°) | 纬度 (°) |
|---|---|---:|---:|
| PSO 均匀 | 滑动质心 | 46.16656 | 34.64578 |
| PSO 分布 | 滑动质心 | 46.18222 | 34.64073 |
| 贝叶斯 MAP 均匀 | 滑动质心 | 46.19328 | 34.62855 |
| 贝叶斯 MAP 分布 | 滑动质心 | 46.18784 | 34.62829 |
| GCMT | 参考震源 | 46.24000 | 34.61000 |
| GCMT | 质心 | 46.10000 | 34.49000 |
| USGS | 震源 | 46.24220 | 34.61110 |
| USGS 机制 | 质心 | 46.26620 | 34.87200 |

PSOKINV 质心按各子断层标量地震矩加权，分布滑动角按面积加权滑动矢量计算。目录的震源深度、质心深度和断层顶深分别列出。NP1 与 NP2 为目录给出的两个节面。
