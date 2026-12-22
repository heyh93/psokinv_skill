# 20180825_Mw6p0 · PSO and Bayesian inversion

[中文](#中文)

Interferograms are T6 20180822–20180903, T72 20180820–20180901 and T174 20180821–20180827. The inputs use prepared phase from the 20180825EQ processing, including ERA5 correction, a coherence threshold of 0.3 and two GMT N6r passes. They retain the example native grid and incidence/heading geometry. The northern T6 limit is 34.77°N. Phase rows were reordered from north to south to align with the viewing geometry, preserving values without interpolation. The per-track VCM was estimated before downsampling. [Noise models](covariance/native_manifest.json)

## Distributed-slip selection

**Selected slip model: distributed slip on the Bayesian MAP geometry, α = 1, sampled LOS RMS = 0.593988 cm.**
Each branch uses its own mesh and α scan. The unweighted RMS uses the same 6,970 valid samples in both branches. Within each branch, select the largest α with RMS within 0.2% of the branch minimum, including the upper limit. Then compare the two selected models on the same points.

| Geometry source | Sampled uniform RMS (cm) | Patch size (km) | Patches | Minimum distributed RMS (cm) | Tolerance limit (cm) | Selected α | Selected distributed RMS (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PSO | 0.767362 | 1.5 × 1.5 | 306 | 0.626759 | 0.628013 | 1 | 0.627659 |
| Bayesian MAP | 0.623658 | 1.5 × 1.5 | 238 | 0.593988 | 0.595176 | 1 | 0.593988 |

| α | PSO distributed RMS (cm) | Bayesian MAP distributed RMS (cm) |
|---:|---:|---:|
| 0.1 | 0.626759 | 0.594794 |
| 0.5 | 0.627302 | 0.594589 |
| 1 | 0.627659 | 0.593988 |
| 3 | 0.629406 | 0.596436 |
| 10 | 0.637901 | 0.611871 |

## Parameter comparison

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


## Full-grid LOS fit

| Track | Valid nodes | PSO uniform RMS (cm) | PSO distributed RMS (cm) | Bayesian uniform RMS (cm) | Bayesian distributed RMS (cm) |
|---|---:|---:|---:|---:|---:|
| T72 | 2,286,734 | 0.85316 | 0.62132 | 0.79309 | 0.73943 |
| T174 | 2,985,408 | 0.61523 | 0.57111 | 0.53395 | 0.49431 |
| T6 | 1,847,321 | 0.87871 | 0.73375 | 0.52157 | 0.56267 |

LOS panels show observed, simulated and residual displacement, with a color scale in cm. Black arrows show the flight direction and red arrows show the horizontal look direction. The slip color scale in metres is set independently from each branch's peak slip and is shared by its 2D and 3D figures. [Slip color scales](analysis/slip_colorbars.json)

[PSO uniform fit](analysis/uniform_pso_fit.png) · [PSO distributed fit](analysis/distributed_pso_fit.png) · [PSO slip distribution](analysis/distributed_pso_slip.png) · [PSO 3D slip](analysis/distributed_pso_slip_3d.png) · [PSO α scan](analysis/smoothing_pso_tradeoff.png)

[Bayesian uniform fit](analysis/uniform_bayes_fit.png) · [Bayesian distributed fit](analysis/distributed_bayes_fit.png) · [Bayesian slip distribution](analysis/distributed_bayes_slip.png) · [Bayesian 3D slip](analysis/distributed_bayes_slip_3d.png) · [Bayesian α scan](analysis/smoothing_bayes_tradeoff.png)

![Final slip distribution](analysis/distributed_slip.png)

## Bayesian diagnostics and numerical checks

Inference of Bayesian geometry uses track-specific VCM weighting on 900 observations. The likelihood profiles uniform slip at each geometry under fixed covariance. Both distributed-slip solutions use equal point weights in the bundled psmest inversion.

- The Bayesian sampling did not pass the mixing diagnostic. The posterior geometry intervals are exploratory. Maximum split R̂ is 2.55.
- The PSO dip and rake reached their configured bounds. See the model parameters JSON.

[Geometry posteriors and diagnostics](bayesian/SUMMARY.md) · [Posterior corner plot](bayesian/corner.png) · [Sampling traces](bayesian/trace.png) · [Model parameters](analysis/model_parameters.json) · [Selection record](distributed/selection.json) · [Numerical checks](analysis/qa.json)

At the fixed 0.6.6 PSO geometry, direct nonnegative least squares on the LOS equations gave 0.595397 cm RMS. The bundled solver gave 0.829155 cm on the same samples and rake basis. See the [uniform-slip check](../EXAMPLE.md) before interpreting changes relative to 0.6.6.

## 中文

**20180825_Mw6p0 · PSO 与贝叶斯反演**

T6 20180822–20180903；T72 20180820–20180901；T174 20180821–20180827。使用各轨 20180825EQ 中 ERA5、相干性≥0.3、两轮 GMT N6r 的校正相位，沿用示例原生网格及入射角/航向角；T6 北界 34.77°N。将相位纬度顺序翻为北到南以匹配示例几何，未插值或改变相位值。输入为已做长波校正的相位网格。降采样前估计逐轨 VCM。参见[噪声模型](covariance/native_manifest.json)。

### 滑动分布选取

**最终选用 贝叶斯 MAP 几何的分布滑动解，α = 1，采样 LOS RMS = 0.593988 cm。**
两套几何各自选择网格并扫描 α，使用同一批 6,970 个有效采样点计算未加权 RMS。每套在自身 RMS 最小值的 0.2% 容差内取最大的 α（含上限），再比较两套入选结果的 RMS。

| 几何来源 | 均匀采样 RMS (cm) | 子断层 (km) | 块数 | 最小分布 RMS (cm) | 容差上限 (cm) | 入选 α | 入选分布 RMS (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PSO | 0.767362 | 1.5 × 1.5 | 306 | 0.626759 | 0.628013 | 1 | 0.627659 |
| 贝叶斯 MAP | 0.623658 | 1.5 × 1.5 | 238 | 0.593988 | 0.595176 | 1 | 0.593988 |

| α | PSO 几何分布 RMS (cm) | 贝叶斯 MAP 几何分布 RMS (cm) |
|---:|---:|---:|
| 0.1 | 0.626759 | 0.594794 |
| 0.5 | 0.627302 | 0.594589 |
| 1 | 0.627659 | 0.593988 |
| 3 | 0.629406 | 0.596436 |
| 10 | 0.637901 | 0.611871 |

### 参数对比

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


### 全网格 LOS 拟合

| 轨道 | 有效节点 | PSO 均匀 RMS (cm) | PSO 分布 RMS (cm) | 贝叶斯均匀 RMS (cm) | 贝叶斯分布 RMS (cm) |
|---|---:|---:|---:|---:|---:|
| T72 | 2,286,734 | 0.85316 | 0.62132 | 0.79309 | 0.73943 |
| T174 | 2,985,408 | 0.61523 | 0.57111 | 0.53395 | 0.49431 |
| T6 | 1,847,321 | 0.87871 | 0.73375 | 0.52157 | 0.56267 |

各 LOS 图依次展示观测、模拟和残差，色标为 cm。黑箭头表示飞行方向，红箭头表示地面侧视方向。两套滑动图分别按各自的峰值滑动确定以米为单位的色标，二维和三维图在同一分支内共用该范围。 [滑动色标记录](analysis/slip_colorbars.json)

[PSO 均匀拟合](analysis/uniform_pso_fit.png) · [PSO 分布拟合](analysis/distributed_pso_fit.png) · [PSO 滑动分布](analysis/distributed_pso_slip.png) · [PSO 三维滑动](analysis/distributed_pso_slip_3d.png) · [PSO α 扫描](analysis/smoothing_pso_tradeoff.png)

[贝叶斯均匀拟合](analysis/uniform_bayes_fit.png) · [贝叶斯分布拟合](analysis/distributed_bayes_fit.png) · [贝叶斯滑动分布](analysis/distributed_bayes_slip.png) · [贝叶斯三维滑动](analysis/distributed_bayes_slip_3d.png) · [贝叶斯 α 扫描](analysis/smoothing_bayes_tradeoff.png)

![最终滑动分布](analysis/distributed_slip.png)

### 贝叶斯诊断与核验

贝叶斯几何用逐轨 VCM 对 900 个观测点加权。模型采用固定协方差的剖面似然，每组几何下优化均匀滑动。两套分布滑动都使用原版 psmest 的逐点同权解。

- 贝叶斯采样未通过预设混合诊断，参数区间供探索。最大 split R̂ 为 2.55。
- PSO 的倾角和滑动角达到搜索边界，见模型参数 JSON。

[几何后验与诊断](bayesian/SUMMARY.md) · [后验角图](bayesian/corner.png) · [采样轨迹](bayesian/trace.png) · [模型参数](analysis/model_parameters.json) · [选择记录](distributed/selection.json) · [核验](analysis/qa.json)

固定 0.6.6 的 PSO 几何并使用相同样本和滑动基直接做非负最小二乘，LOS RMS 为 0.595397 cm，包内均匀滑动求解器为 0.829155 cm。解读相对 0.6.6 的差异时可参照[均匀滑动数值核对](../EXAMPLE.md)。
