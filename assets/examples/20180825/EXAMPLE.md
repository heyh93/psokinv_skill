# 2018-08-25 three-track example

[中文](#中文)

| Track | Interferogram | Downsampled points |
|---|---|---:|
| T6 | 20180822–20180903 | 1,833 |
| T72 | 20180820–20180901 | 2,226 |
| T174 | 20180821–20180827 | 2,911 |

Version 1.0 includes the archived 0.6.8 inversion. The run used phase grids prepared with ERA5 correction, coherence masking and two GMT N6r passes. Its case uses `prepared` with cropping disabled. The 0.6.6 comparison uses the same observations, sampled points, random seeds and 10 km VCM exclusion radius. The 0.6.8 run re-estimated the VCM and recomputed PSO, both Bayesian ensembles, distributed slip, forward LOS and figures. [Observation manifest](observations_manifest.json) · [Preprocessing record](preprocessing/manifest.json)

The case was initialized with `init-case --nodal-plane 2` and matched GCMT `C201808252213A`. Nodal plane 2 was chosen because its strike was closer to the previous uniform solution. The location bounds extend ±25 km along each UTM axis from the reference epicenter at 46.24°E, 34.61°N. Search bounds are strike 237.30–297.30° relative to UTM grid north, dip 66.00–89.90°, top depth 0.20–20.09 km, width 2.00–36.06 km, length 2.00–45.07 km and rake −77° to 43°. The top-depth and size estimates use the centroid depth, dip and Mw. The comparison uses the bundled catalog snapshots.

Each Bayesian ensemble used 40 walkers and 12,000 steps with 3,000 discarded. The distributed inversion tested α = 0.1, 0.5, 1, 3 and 10. Each branch selected the largest α within 0.2% of its minimum sampled LOS RMS.

| Geometry source | Uniform strike / dip / rake (°) | Patch size (km) | Patches | Selected α | Sampled distributed RMS (cm) | 0.6.6 sampled distributed RMS (cm) |
|---|---|---:|---:|---:|---:|---:|
| PSO | 276.34 / 66.00 / 43.00 | 1.5 × 1.5 | 306 | 1 | 0.627659 | 0.591821 |
| Bayesian MAP | 267.68 / 83.40 / 5.44 | 1.5 × 1.5 | 238 | 1 | 0.593988 | 0.589676 |

The final slip model uses **Bayesian MAP** geometry. The exported model and grid checks passed. The Bayesian mixing diagnostic failed (maximum split R̂ 2.55), so the posterior quantiles are exploratory. [Bayesian results](results/bayesian/SUMMARY.md)

[Case configuration](case.json) · [Report](results/REPORT.md) · [Catalog comparison](results/analysis/catalog_comparison.md) · [Final LOS fit](results/analysis/distributed_fit.png) · [PSO 3D slip](results/analysis/distributed_pso_slip_3d.png) · [Bayesian 3D slip](results/analysis/distributed_bayes_slip_3d.png) · [Progress log](results/terminal.log)

## Uniform-slip solver check

The 0.6.6 PSO geometry and rake are inside the 0.6.8 search bounds. At that fixed geometry, using the same samples and rake basis from the 0.6.8 configuration, the bundled solver gave 0.829155 cm RMS. Direct nonnegative least squares on the LOS equations gave 0.595397 cm, reproducing the 0.6.6 RMS at that geometry. In the Bayesian whitened equations, the corresponding weighted χ² values were 724.98 and 534.51. The comparisons show that the bundled uniform-slip solver did not reach the nonnegative least-squares optimum for these inputs. The archived result reflects the solver's actual behavior. [Solver comparison](uniform_objective_check.json)

To rerun, execute `python run.py --run-dir /work/20180825/run01` from the skill root. Results are exported to `run01/` and computation files to `run01.work/`.

## 中文

| 轨道 | 干涉对 | 降采样点数 |
|---|---|---:|
| T6 | 20180822–20180903 | 1,833 |
| T72 | 20180820–20180901 | 2,226 |
| T174 | 20180821–20180827 | 2,911 |

1.0 收录的是 0.6.8 的反演归档。该次运行使用经过 ERA5、相干性掩膜和两轮 GMT N6r 处理的三轨网格，采用 `prepared` 并关闭裁剪。与 0.6.6 对照时，沿用相同观测、采样点、随机种子及 10 km 的 VCM 排除半径。0.6.8 重新估计了 VCM，并重算 PSO、两组贝叶斯链、分布滑动、LOS 正演和制图。 [观测清单](observations_manifest.json) · [预处理记录](preprocessing/manifest.json)

通过 0.6.8 的 `init-case --nodal-plane 2` 在线匹配 GCMT `C201808252213A`。选择第二节面作为示例的搜索假设，其走向与上一版示例均匀解最接近。保留由参考震中 46.24°E、34.61°N 生成的东西、南北各 ±25 km 搜索范围。UTM 走向搜索区间 237.30–297.30°，倾角 66.00–89.90°，顶深 0.20–20.09 km，宽度 2.00–36.06 km，长度 2.00–45.07 km。滑动角搜索区间 −77° 至 43°。顶深及长宽由质心深度、倾角和 Mw 估算，均为反演搜索设置。目录对照使用包内快照。

贝叶斯每组 40 个 walker，各跑 12,000 步，舍弃前 3,000 步。分布滑动试算 α = 0.1、0.5、1、3、10，各分支在自身最小 RMS 的 0.2% 容差内取最大的 α。

| 几何来源 | 均匀走向 / 倾角 / 滑动角 (°) | 子断层尺寸 (km) | 块数 | 入选 α | 分布采样 RMS (cm) | 0.6.6 分布采样 RMS (cm) |
|---|---|---:|---:|---:|---:|---:|
| PSO | 276.34 / 66.00 / 43.00 | 1.5 × 1.5 | 306 | 1 | 0.627659 | 0.591821 |
| 贝叶斯 MAP | 267.68 / 83.40 / 5.44 | 1.5 × 1.5 | 238 | 1 | 0.593988 | 0.589676 |

最终分布滑动采用**贝叶斯 MAP** 几何。模型和网格数值核验通过。贝叶斯采样未通过混合诊断，最大 split R̂ 为 2.55，后验区间供探索。 [贝叶斯结果](results/bayesian/SUMMARY.md)

[示例配置](case.json) · [本次报告](results/REPORT.md) · [参数对比](results/analysis/catalog_comparison.md) · [最终 LOS 拟合](results/analysis/distributed_fit.png) · [PSO 三维滑动](results/analysis/distributed_pso_slip_3d.png) · [贝叶斯三维滑动](results/analysis/distributed_bayes_slip_3d.png) · [终端进度](results/terminal.log)

### 均匀反演数值核对

将 0.6.6 的 PSO 均匀几何代入 0.6.8 的新配置。该几何和原滑动方向均在新搜索范围内。使用同一批样本和同一组滑动基，包内求解器给出的 RMS 为 0.829155 cm，直接在 LOS 观测方程上做非负最小二乘的 RMS 为 0.595397 cm。后者复现了 0.6.6 在这组几何上的 RMS。同样的检查用于贝叶斯白化方程时，在旧均匀几何上的加权 χ² 约为 724.98 和 534.51。两项对照均表明当前包内均匀滑动求解在该输入下未达到非负最小二乘最优解，因此本次结果保留作 0.6.8 实际运行记录。 [求解对照数据](uniform_objective_check.json)

重新运行时，从 skill 根目录执行 `python run.py --run-dir /work/20180825/run01`。结果归档到 `run01/`，完整计算文件保存在 `run01.work/`。
