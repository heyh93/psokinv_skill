# Methods, configuration and outputs

[中文](#中文)

## Prepare a case

The [new-event guide](new_case/README.md) documents the folder layout and every `init-case` option.

```bash
python scripts/skill_cli.py init-case --event EVENT --event-utc 2020-01-01T00:00:00Z --track T1 --track T2 --cut y --out /path/to/case.json
```

Put the grids and RSC files into the data directory first. Without `--track`, the script discovers top-level `<track>.phs/inc/azi.grd` files and also accepts `.nc`, `.cdf` and `.nc4`. Repeat `--track` to select tracks. Phase headers can be named `<track>.phs.rsc` or `<track>.phs.grd.rsc`. The script prefills the wavelength in metres and look direction when all selected phase headers agree. It infers UTM when all phase footprints fit in a common zone. A supplied `--event-location LON LAT` takes priority and uses the epicenter's zone. Verify the inferred fields before inversion.

The script searches for a unique GCMT monthly catalog entry within 10 seconds of the event time. With phase footprints and no explicit location, it accepts a reference epicenter within 100 km of at least one footprint. With an explicit location, the 100 km filter is centered there. If the online match fails, it can use the corresponding GCMT or USGS records from `gcmt/` or `usgs/` next to the case or from the bundled snapshots. Local matching also uses the 10-second window and requires the location to lie inside at least one footprint if footprints are the only spatial input. An explicit location takes precedence, followed by the GCMT reference epicenter and then a matched local USGS origin. Without a location, run preparation derives the center from the common phase RSC footprint. Easting and northing search bounds extend ±25 km in UTM along each axis.

Geometry entries are `[initial value, lower bound, upper bound]`. PSO randomly initializes within the bounds when no warm start is supplied. Inspect the resolved run `case.json` and `configs/uniform.cfg` for the bounds used.

A GCMT match uses nodal plane 1 by default. Select plane 2 with `--nodal-plane 2`. Strike is converted from true north to UTM grid north before applying ±30°. Bounds remain continuous across 0°/360°. Dip bounds are ±20° clipped to 0.1–89.9°. Rake uses a range of ±60° around the selected mechanism's rake, or around a manually supplied `--rake-deg`. Run the two nodal planes as separate hypotheses.

The nominal GCMT-derived length and width for Mw 6 are 15 km and 12 km, scaled by `10^(0.5 × (Mw − 6))` with a scale factor limited to 0.25–6. Search bounds are 0.1–3 times the nominal size with a 2 km minimum. Initial top depth is centroid depth minus half the vertical extent of the down-dip width, with a 0.2 km minimum. Top-depth bounds use the dip and width bounds and a centroid-depth margin of `max(5 km, 0.3 × centroid depth)`. Fields without a GCMT-based estimate use the generic bounds. In the absence of a usable GCMT plane these are strike 0–360°, dip 10–89.9°, top depth 0.2–25 km, width 2–35 km and length 2–40 km. If neither a catalog mechanism nor manual rake is available, the rake bounds are −80° to 80°.

`--event-mw` supplies a known moment magnitude. The magnitude field uses Mw ±0.5 when available or the placeholder 0–10. The workflow runs with the magnitude constraint disabled. The Lamé parameters `lambda_pa` and `mu_pa` default to 32 GPa each. The automatic exclusion radius is 5 km plus the larger of 12 km and the estimated horizontal fault footprint radius, using magnitude scaling and catalog or default dip.

`parameter_sources` and `initialization_warnings` record the defaults and their provenance. Investigate any `Still to fill` fields and verify the deformation exclusion area. Complete inputs can run directly with `run.py`, which checks native-grid alignment. The model uses one rectangular fault in an elastic half-space and zero tensile opening. Additional planar backgrounds are disabled for both uniform and distributed inversions. Use a new run directory after changing inputs, sampling or geometry.

## Correction and native-grid VCM

`preprocessing.mode=longwave` runs `gmt_detrend_v2.sh` to fit and subtract a robust quadratic background with the deformation area masked. For previously corrected inputs use `prepared`. With `--cut y`, the workflow extracts existing pixels within the geographic window extending 25 km in all four cardinal directions from the epicenter after correction. The three grids and their RSC headers remain aligned. If the epicenter is unavailable, the center is the initial fault location. A track intersecting only part of the window uses its available intersection. `--cut n` preserves full coverage. `preprocessing/manifest.json` records the requested and actual extents. All downstream stages use the selected grid extents.

The covariance stage operates on each corrected native grid. Provide `preprocessing.deformation_bounds` as a west, south, east, north exclusion box in degrees. Long-wave inputs reuse the detrending exclusion box. If set, `bayesian.noise_exclusion_radius_km` also excludes pixels around the event center. Prepared inputs without an explicit box or radius use an exclusion area estimated from the initial fault geometry. Verify the far-field mask before interpreting the VCM.

The phase-to-LOS conversion is `−λ/(4π)` in metres per radian. Each track uses up to `bayesian.max_noise_points_per_track` native far-field pixels, default 1,000, covering the grid and including nearby pixel pairs. `insar_vcm.py` fits an empirical semivariogram with correlated variance σₛ², correlation length a and independent variance σₙ². The correlated covariance for separation d is σₛ² exp(−d/a). The independent variance contributes to the diagonal. Tracks are modeled independently.

- Before downsampling, the workflow saves `covariance/native_manifest.json`, each track's `*_native_vcm.npz` with C, whitening matrix W, locations and noise-model parameters for the selected native pixels, and semivariogram figures. The fitted covariance function represents the native grid.
- After downsampling, the fitted noise model is used to construct the observation covariance. `UNIFORM` evaluates the model at selected native pixels. `QUAD` propagates covariance through the actual block-average pixel weights A, yielding A C Aᵀ. Large blocks increase the cost of this propagation.
- Bayesian inversion uses `covariance/*_vcm.npz` and `joint_vcm.npz`. The joint file stores block-diagonal whitening across tracks. Native pixels used for noise fitting and downsampled points used for Bayesian inference are recorded separately.

## Inversion and results

The uniform inversion applies hybrid PSO/simplex to all downsampled data and solves bounded slip for each candidate geometry. The forward response uses Okada elastic half-space dislocations. The Bayesian branch selects spatially distributed samples from each track, up to 300 by default, and uses the fixed VCM to weight residuals. It uses a uniform prior inside the geometry bounds and a profile likelihood, reoptimizing slip at each candidate geometry. The seven sampled parameters are horizontal position, strike, dip, top depth, width and length. By default two 40-walker ensembles run 12,000 steps each, discarding the first 3,000 steps as burn-in. The MAP geometry is the best candidate from local optimization and retained sampling. Report geometry medians and 2.5%–97.5% posterior quantiles. The intervals are conditional on the single-fault model and estimated covariance and are exploratory when the mixing diagnostic fails. See the [scientific references](REFERENCES.md).

Run distributed-slip inversion separately on the PSO and Bayesian MAP geometries, with equal weights on all downsampled points. For each square patch size (0.5, 1, 1.5 and 2 km), divide the expanded fault length and width by that size, round each count up and multiply. Prefer a count within 200–400 and otherwise choose the nearest count to that interval. Ties favor smaller patches. Each branch scans α = 0.1, 0.5, 1, 3 and 10 on its selected mesh. Select the largest α with unrounded sampled LOS RMS no greater than `1.002 × minimum RMS` within that branch. Compare the two selected solutions on the same observation points and use the model with lower RMS, with PSO selected in a tie. Run preparation normalizes the candidate list to these five values.

`REPORT.md` compares uniform and distributed models, sampled and full-grid RMS, and GCMT/USGS solutions. Geometry intervals use the format `45.8°[44.6°, 47.1°]`. Rake, slip and magnitude are model point estimates. See `uniform/{pso,bayes}/` and `distributed/{pso,bayes}/` for the branch products, `distributed/selection.json` for the final choice and `distributed/best_distributed.simp` for the final slip model.

`analysis/` stores model parameters, QA and both sets of observation, simulation, residual and slip figures. `analysis/distributed_slip.png` shows the selected slip distribution. The computation directory `<run-dir>.work/forward/` stores simulations and observed-minus-simulated residuals in metres. LOS plot colorbars and reported RMS use centimetres. Each slip branch uses its own color scale from zero to a rounded upper bound covering its peak slip, in metres, shared between that branch's 2D and 3D figures. The 3D view is rotated 30° to the left from the down-dip side facing the strike and tilted down by 30°. The results directory's `bayesian/` contains posterior summaries, corner and trace figures and chain provenance. The full chains are in the computation directory.

## Provenance

`assets/runtime/source_manifest.json` records the collected PSOKINV programs, Bayesian extensions collected on December 8, 2026, and their SHA-256 checksums. Historical archive paths identify the sources. The packaged `pdsm.py` also records QUAD pixel support for covariance propagation. See the [observation manifest](assets/examples/20180825/observations_manifest.json), [preprocessing record](assets/examples/20180825/preprocessing/manifest.json) and [third-party notices](THIRD_PARTY_NOTICES.md).

## 中文

### 准备 case

包内 [新事件目录框架](new_case/README.md) 说明输入、case 及自动生成的配置文件位置。

```bash
python scripts/skill_cli.py init-case --event EVENT --event-utc 2020-01-01T00:00:00Z --track T1 --track T2 --cut y --out /path/to/case.json
```

先把各轨网格和 RSC 放入数据目录。省略 `--track` 会发现顶层符合 `<轨道>.phs/inc/azi.grd` 命名的文件，也支持 `.nc`、`.cdf`、`.nc4`。可重复指定 `--track` 选轨。读取相位的 `.phs.rsc` 或 `.phs.grd.rsc` 等同名头文件。当所选轨道的头文件一致时，预填 `WAVELENGTH`（m）和 `LOOKDIR` / `LOOKINGDIR`。UTM 通常从全部相位网格范围推定，范围跨区时留空。可传 `--event-location 经度 纬度`，用已知震中所在区先填写 UTM，并把震中坐标写入 `event_location`。核对这些值与实际投影一致。

`init-case` 按 `--event-utc` 在 case 同级的 `gcmt/`、`usgs/` 及包内目录快照中寻找唯一匹配，接受发震时间相差不超过 10 秒的记录。给定震中时筛选距震中 100 km 内的记录。只有网格覆盖时，匹配位置需落在至少一轨覆盖内。支持与报告共用的 GCMT NDK / JSON 和 USGS GeoJSON / JSON。手动提供的位置优先，其次用目录参考震中（优先 GCMT），写入 `event_location`。

`init-case` 按 `--event-utc` 查询在线 GCMT 月目录，使用时间相差不超过 10 秒、距任一输入相位 RSC 覆盖区不超过 100 km 的唯一匹配记录。提供 `--event-location 经度 纬度` 时，用手动坐标作为搜索中心和 100 km 的目录匹配基准。在线未匹配时尝试本地目录。将参考震中或手动坐标投影到 UTM，东西和南北各向两侧搜索 25 km。目录没有给出震中时，准备运行阶段用各轨相位 RSC 共同覆盖区中心补齐 `x/y`。各组三项依次为初值、下限、上限。无热启动时，PSO 在各自边界内随机初始化。最终搜索范围保存在运行目录的 `case.json` 和 `configs/uniform.cfg`。

GCMT 匹配成功时，按 `--nodal-plane` 选择节面，默认第一节面。走向先从真北转为 UTM 网格北，再取 ±30°。跨越 0°/360° 时保留连续数值。倾角取 ±20°，范围限制在 0.1–89.9°。滑动角取 ±60°，可用 `--rake-deg` 覆盖滑动角中心。目录同时给出的两套节面均可作为独立假设分别运行。

GCMT 的质心深度与 Mw 用于推算长宽和顶深。以 Mw 6 的 15 km 长、12 km 宽为基准，乘以 `10^(0.5 × (Mw − 6))`（系数限制在 0.25–6）。尺寸搜索区间取估计值的 0.1–3 倍，下限至少 2 km。顶深初值为质心深度减去沿倾向半宽的垂直分量，最浅取 0.2 km。顶深边界再考虑倾角、宽度范围和质心深度的余量 `max(5 km, 0.3 × 质心深度)`。这些是可编辑的搜索设置，目录缺少相应数据时沿用通用范围。无 GCMT 节面时，走向、倾角、顶深、宽度、长度的通用范围依次为 0–360°、10–89.9°、0.2–25 km、2–35 km、2–40 km。无可用震源机制且未指定滑动角时预填 −80° 至 80°。各字段来源见 `parameter_sources`。

可用 `--event-mw` 提供 Mw。震级栏填 Mw ±0.5 或通用占位 0–10，震级约束关闭。弹性参数 `lambda_pa` 和 `mu_pa` 各预填 32 GPa。预处理排除尺度使用 15 km 长、12 km 宽和目录或默认倾角估算水平范围，并按已知 Mw 缩放。这些估算用于生成排除区。

终端用英文提示生成成功和可编辑的预填参数。值的来源及提示保存在 `case.json` 的 `parameter_sources` 和 `initialization_warnings`。可按需调整滑动角范围及形变排除区。用 `--preprocessing longwave|prepared` 和 `--data-preparation "预处理说明"` 可在生成时记录处理模式和输入历史。输入和必需字段齐全后可直接用 `run.py`，入口会检查网格配准。工作流采用单矩形断层、弹性半空间，无张裂，均匀和分布反演关闭额外平面背景项。修改采样或几何边界后新建实验。

### 校正和原生网格 VCM

`preprocessing.mode=longwave` 用 `gmt_detrend_v2.sh` 屏蔽形变区、在输入网格上拟合并扣除稳健二次背景。已校正的输入用 `prepared`。生成配置时必须指定 `--cut y` 或 `--cut n`。`y` 在校正后沿震中南北东西各取 25 km，以对应的经纬度边界提取现有像元，保持相位、入射角、航向角和 RSC 对齐。没有已知震中时以断层位置初值为中心，可用 `--event-location 经度 纬度` 指定。若某轨只覆盖窗口的一部分，使用其与窗口的交集。`n` 保留每轨全幅。裁剪范围和实得网格范围记录在 `preprocessing/manifest.json`。启用裁剪时，VCM、降采样、反演和全网格正演及制图都使用裁剪后的网格。

`covariance` 对校正后、用于反演的原生网格逐轨操作。优先使用 `preprocessing.deformation_bounds` 作为排除框（西、南、东、北，度）。待校正输入沿用长波校正的形变排除框。若配置 `bayesian.noise_exclusion_radius_km`，还排除事件中心周围指定半径内的像元。已校正输入若没有指定排除框或半径，则按初始断层几何自动划定。运行前应核对远场掩膜。

按 `-λ/(4π)` 将有效远场像元的相位转为 LOS（m）。每轨取最多 `bayesian.max_noise_points_per_track`（默认 1000）个原生远场像元，兼顾整体覆盖和近邻像元对。用 `insar_vcm.py` 拟合经验半变异函数，得到相关方差 σₛ²、相关长度 a 和独立方差 σₙ²。对距离 d 的两点，空间相关项是 σₛ² exp(−d/a)，独立项只加在对角线上。每轨独立建模。

- 降采样前保存 `covariance/native_manifest.json`、每轨 `*_native_vcm.npz`（估计用原生像元的矩阵 C、白化矩阵 W、像元位置和模型参数）及半变异函数图。整幅干涉图用协方差函数表示。
- 降采样后使用早先的噪声模型构造反演观测的矩阵。`UNIFORM` 直接按所选像元位置计算。`QUAD` 按各块内实际参与均值的像元传播协方差，计算 A C Aᵀ，A 是块平均权重。对大块，求取块间平均协方差需要更多计算。
- 贝叶斯阶段使用 `covariance/*_vcm.npz` 和 `joint_vcm.npz`。后者保存按轨拼接的白化矩阵。拟合噪声用的原生像元与贝叶斯使用的降采样点各有记录。

### 反演和结果

均匀反演在全部降采样点上用 PSO 和单纯形做非线性几何搜索，给定几何用有界最小二乘求滑动。正演使用 Okada 弹性半空间位错解。每次均运行贝叶斯反演，从各轨降采样点中按空间覆盖取点（默认每轨最多 300），用固定 VCM 对残差加权，以几何边界为均匀先验。贝叶斯阶段用剖面似然采样两个水平坐标、走向、倾角、顶深、宽度和长度。默认两组采样各 12,000 步，每组 40 个 walker，舍弃各组前 3,000 步。每套几何下重新优化滑动，从局部优化和保留样本中选取最优的 MAP 几何，并输出后验中位数和 2.5%–97.5% 分位区间。区间以单矩形断层和估计的协方差模型为条件。采样混合诊断不通过时，分位数按探索性结果展示。 [科学参考文献](REFERENCES.md)

PSO 最优几何与贝叶斯联合 MAP 几何分别运行分布滑动反演。每套分布反演都使用全部降采样点逐点同权求解。按扩展后的断层走向长度和倾向宽度除以边长后分别向上取整，在 0.5、1、1.5、2 km 的正方形尺寸中优先选 200–400 块，超出则取距区间最近的尺寸，距离相同取较小尺寸。每套固定各自网格后扫描 α = 0.1、0.5、1、3、10，按未舍入的采样 LOS RMS 计算该分支的容差上限（最小 RMS 乘以 1.002），在小于或等于此上限的候选中取最大的 α。两套各自选出 α 后，再按同一批观测点上两套入选模型的 RMS 选最终滑动分布，同值取 PSO。旧 case 中的 α 列表在准备新运行时自动更新为这五档。

`REPORT.md` 比较两套均匀和分布模型、采样和全分辨率 RMS，并给出 GCMT / USGS 对照。参数表以 `45.8°[44.6°, 47.1°]` 这样的格式展示几何参数的贝叶斯后验中位数和 2.5%–97.5% 分位区间。滑动角、滑动量和震级按相应模型显示点估计。模型文件保存在 `uniform/{pso,bayes}/` 和 `distributed/{pso,bayes}/`。最终选择见 `distributed/selection.json`，最终模型为 `distributed/best_distributed.simp`。 `analysis/` 包含两套拟合、滑动图、参数和 QA，`analysis/distributed_slip.png` 对应最终模型。计算目录 `<run-dir>.work/forward/` 存放两套模型各自的模拟及残差网格（m），LOS 拟合色标和报告 RMS 用 cm。PSO 和贝叶斯滑动图分别从零到覆盖自身峰值的刻度上限（m），每一套的二维和三维使用相同范围，见 `analysis/slip_colorbars.json`。三维视角以从倾向侧正对断层走向为基准，向左偏转 30° 并向下俯视 30°。结果目录的 `bayesian/` 保存分位数、角图、轨迹图和链的校验记录，完整采样链保存在计算目录。

### 来源

`assets/runtime/source_manifest.json` 记录收录的 PSOKINV 算法和 2026-12-08 收录的贝叶斯扩展及 SHA-256。历史归档路径标明源码来源。包内的 `pdsm.py` 记录 QUAD 像元支持范围，用于传播协方差。示例观测及长波处理来源见[观测清单](assets/examples/20180825/observations_manifest.json)和[预处理记录](assets/examples/20180825/preprocessing/manifest.json)。GCMT / USGS 快照保留原目录来源。收录代码、示例数据和外部依赖的授权见[第三方声明](THIRD_PARTY_NOTICES.md)。
