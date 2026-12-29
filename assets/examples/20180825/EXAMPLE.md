# 2018-08-25 three-track example

[中文](#中文)

The example starts from three full-frame ERA5-corrected unwrapped interferograms. T72 retains the historical −12° flight heading. See the [input archive paths and checksums](observations_manifest.json).

PSO and Bayesian geometry scoring use the same direct bounded solver for the two uniform-slip coefficients. The solver also supplies the exported uniform-slip models. [Methods](../../../METHOD.md)

| Track | Interferogram | Downsampled points |
|---|---|---:|
| T72 | 2018-08-20 to 2018-09-01 | 3,040 |
| T174 | 2018-08-21 to 2018-08-27 | 4,042 |
| T6 | 2018-08-22 to 2018-09-03 | 3,593 |

The preliminary fit uses an epicentral ±0.5° window and excludes the ±0.25° rectangle. Detection on those residuals gives the green outline. Its bounding rectangle expands 1 km on each side to form the black box. Both production fits exclude that box. The first restarts from the ERA5-corrected inputs in the ±0.5° window. The second fits the first-pass residuals in the black box expanded by 8 km on each side. That expanded window is also the default crop and the VCM sampling window. VCM excludes the black box. The fixed rake reference is −17°, with bounds [−77°, 43°].

The PSO and Bayesian MAP uniform models coincide at strike 267.59°, dip 86.16°, rake 5.18°, and slip 0.537 m. The weighted χ² is 983.82 on the 900 geometry points. Both distributed runs select α = 1 and give the same RMS of 0.545911 cm over 10,675 downsampled points. The workflow selects PSO on the tie. The selected solution has 182 patches and a peak slip of 0.563 m. The two Bayesian ensembles run 6,000 steps each and discard the first 3,000. The maximum split R̂ is 1.045 and the shortest retained chain spans 31.09 autocorrelation times, below the 50 required by the mixing diagnostics. Treat the posterior intervals as exploratory. [Full report](results/REPORT.md) · [LOS fit](results/analysis/distributed_fit.png) · [Slip distribution](results/analysis/distributed_slip.png)

## 中文

三轨从各自 `ERA5_COR_DIR` 中的全幅 ERA5 校正解缠干涉图开始。震中为 **46.24°E、34.61°N**，T72 沿用历史航向角 −12°。[数据来源及指纹](observations_manifest.json)

PSO 和贝叶斯使用同一个两变量直接有界求解器计算候选几何的均匀滑动，导出模型也沿用这套求解。 [方法说明](../../../METHOD.md#中文)

| 阶段 | 拟合或取样范围 | 排除区 |
|---|---|---|
| 用于形变检测的预校正 | 震中经纬度各 ±0.5° | 震中经纬度各 ±0.25° |
| 正式第一轮，从 ERA5 相位重新开始 | 震中经纬度各 ±0.5° | 检测黑框 |
| 正式第二轮，使用第一轮残差 | 黑框四边各外扩 8 km | 检测黑框 |
| 原生 VCM | 同第二轮拟合窗 | 检测黑框 |

绿线的包围矩形四边各外扩 1 km 得到黑框。检测黑框范围为 **45.92109–46.39537°E、34.44098–34.79705°N**。外扩窗为 **45.83386–46.48260°E、34.36886–34.86916°N**。示例默认按外扩窗将每轨裁为 1,801 行 × 2,336 列，每轨取 1,000 个原生像元估计 VCM。降采样后 T72、T174、T6 共保留 10,675 个点，其中每轨取 300 个点用于 VCM 加权的 PSO 搜索。

| 轨道 | ERA5 输入 LOS RMS (cm) | 第一轮后 (cm) | 第二轮后 (cm) |
|---|---:|---:|---:|
| T72 | 0.844 | 0.756 | 0.665 |
| T174 | 6.179 | 0.507 | 0.451 |
| T6 | 4.639 | 0.375 | 0.292 |

各行在第二轮拟合窗内、黑框外的同一组有效像元上计算。滑动角参考为 −17°，搜索范围为 [−77°, 43°]。

PSO 和贝叶斯 MAP 的均匀解相同，走向 267.59°、倾角 86.16°、滑动角 5.18°，滑动量 0.537 m，900 个几何反演点的加权 χ² 为 983.82。两套分布滑动均选 α = 1，在全部 10,675 个降采样点上的 LOS RMS 均为 0.545911 cm，按并列规则选用 PSO 分支。模型有 182 个子断层，峰值滑动 0.563 m。贝叶斯两组各采样 6,000 步，舍弃前 3,000 步。最大 split R̂ 为 1.045，最短保留链长约为 31.09 个自相关时间，低于混合诊断要求的 50。后验区间供探索。

[完整报告](results/REPORT.md) · [参数对比](results/analysis/catalog_comparison.md) · [形变检测](results/analysis/deformation_detection.png) · [反演前 LOS](results/analysis/pre_inversion_los.png) · [最终 LOS 拟合](results/analysis/distributed_fit.png) · [分布滑动](results/analysis/distributed_slip.png)

在 skill 根目录复现全流程：

```bash
python run.py --run-dir /work/20180825/era5_pad8_exact_bvls
```
