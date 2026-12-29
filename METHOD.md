# Methods, configuration and outputs

[中文](#中文)

## Prepare a case

The [new-event guide](new_case/README.md) documents the folder layout and every `init-case` option.

```bash
python scripts/skill_cli.py init-case --event EVENT --event-utc 2020-01-01T00:00:00Z --track T1 --track T2 --out /path/to/case.json
```

Put the grids and RSC files into the data directory first. Without `--track`, the script discovers top-level `<track>.phs/inc/azi.grd` files and also accepts `.nc`, `.cdf` and `.nc4`. Repeat `--track` to select tracks. Phase headers can be named `<track>.phs.rsc` or `<track>.phs.grd.rsc`. The script prefills the wavelength in metres and look direction when all selected phase headers agree.

`init-case` matches GCMT and USGS separately using the UTC origin time and the supplied epicenter, or the phase footprints read from the RSC files. It accepts a unique match within ±120 seconds and 100 km of the epicenter or a phase footprint. It checks available local records and queries the GCMT monthly catalog and USGS FDSN event service when needed. For a USGS event it retrieves the detail record to obtain the mechanism. The epicenter used for preprocessing comes from `--event-location` first, then GCMT, then USGS. Successful matches are retained in the case and checked at preview. The report links to `analysis/catalog_matches.json`, which records event IDs, sources, candidates and lookup errors.

The x/y defaults use the projected phase RSC footprints. Use the overlap when available, or the bounding extent of all tracks otherwise. The footprint center gives the initial x/y, and its projected extent gives the bounds. For footprints spanning zones, use the zone of that center. If usable RSC extents are unavailable, a known event location provides the UTM center and bounds of ±25 km on each axis.

Geometry entries are `[initial value, lower bound, upper bound]`. Defaults are strike `[180, 0, 360]°`, dip `[49, 1, 89.9]°`, top depth `[8, 0.01, 15] km`, width `[10, 0.1, 25] km` and length `[10, 0.1, 25] km`. Each PSO search seeds one particle from the initial geometry or the configured warm start and draws the others across the bounds. Inspect the resolved `case.json` and `covariance/geometry.cfg` for the settings used.

The pre-inversion review lists strike, dip and rake for both available GCMT nodal planes. The selected strike supplies the initial value and a ±60° arc on the 0–360° circle. A center of 20° is saved as `uniform.geometry.strike = [20, 320, 80]`, meaning [320°, 360°] and [0°, 80°]. PSO and Bayesian sampling use the continuous representation [320°, 440°], and physical models use strike modulo 360°. The selected rake supplies `uniform.rake_initial_deg` and a ±60° arc on the −180–180° circle. For a 173° reference, `uniform.rake_basis_deg = [113, -127]` means [113°, 180°] and [−180°, −127°]. Both endpoints are retained as the two boundary directions of the nonnegative slip basis. A first endpoint greater than the second denotes an arc across ±180°. `None` or missing usable GCMT planes sets strike to `[180, 0, 360]` and rake to `[−180°, 180°]`, using signed slip on orthogonal basis directions. `--rake-deg` keeps manual geometry bounds and sets the rake reference.

`--event-mw` supplies a known moment magnitude. The magnitude field uses Mw ±0.5 when available or the placeholder 0–10. The workflow runs with the magnitude constraint disabled. The Lamé parameters `lambda_pa` and `mu_pa` default to 32 GPa each.

`parameter_sources` and `initialization_warnings` record the defaults and their provenance. Investigate any `Still to fill` fields and verify the deformation exclusion area. Complete inputs can run directly with `run.py`, which checks native-grid alignment. The model uses one rectangular fault in an elastic half-space and zero tensile opening. Additional planar backgrounds are disabled for both uniform and distributed inversions. Use a new run directory after changing inputs, sampling or geometry.

## Correction and native-grid VCM

Deformation detection aggregates the preliminary corrected or prepared phase grids into 0.5 km LOS cells and uses optional coherence (default ≥0.3). It evaluates difference-of-Gaussians responses at 1.25, 2.5 and 5 km, normalizes each scale with far-field median and MAD, and grows contiguous candidates from high-amplitude seeds. The detector uses nearby cross-track support and association with the event to select a joint footprint. Yellow lines show track-specific candidates. The green outline uses a 1 km buffer around the merged mask. The black box extends the green outline bounding rectangle by 1 km on each side. Cyan marks the expanded window. Magenta marks the historical box when provided. `analysis/deformation_detection.json` records settings, calibration and bounds. If detection finds no box, the workflow saves the diagnostics and stops unless `preprocessing.deformation_bounds` provides a fallback in west, south, east, north order.

`longwave` crops the native grids to ±0.5° in longitude and latitude around the epicenter. If the case has no epicenter, it uses the initial fault location. A preliminary GMT N6r fit excludes ±0.25° on each axis and supplies the inputs for detection. The production fits start over from the input phase, with the detected black box as their common exclusion. The first fit uses the ±0.5° window. The second fits first-pass residuals in a window 8 km beyond each side of the black box. The WGS84 expansion uses meridional distances for the north and south sides and the midpoint latitude for the east and west sides. GMT receives a 0/1 weight grid. The fitting copy also masks zero-weight pixels so the exclusion persists through robust reweighting. Both trends are evaluated on the grid covering the two fit windows where observations exist. Native VCM samples corrected pixels inside the expanded window and outside the black box. `prepared` uses previously corrected phases directly for detection and uses the same VCM sampling and exclusion windows. New runs default to the expanded crop. Use `--cut 42.5,43,34,35` to specify west, east, south and north limits in degrees. The crop is limited by native observation coverage. Use `--cut=WEST,EAST,SOUTH,NORTH` when WEST is negative. The selected inversion crop controls downsampling, inversion and simulation. `preprocessing/manifest.json` records all fits, before/after background statistics, cropping and covariance input paths.

`analysis/pre_inversion_los.png` displays corrected observed LOS before downsampling. `run.py` opens this image in a Tk window when a graphical display is available. Without a display, the terminal provides the saved image path. The workflow generates simulated LOS and residuals after inversion. It records the GCMT reference and plane choice in `analysis/rake_reference.json` and `analysis/rake_selection.json` where applicable and saves the resolved strike and rake bounds in the exported `case.json`.

The phase-to-LOS conversion is `−λ/(4π)` in metres per radian. Each track uses up to `bayesian.max_noise_points_per_track` native far-field pixels, default 1,000, covering the grid and including nearby pixel pairs. `insar_vcm.py` fits an empirical semivariogram with correlated variance σₛ², correlation length a and independent variance σₙ². The correlated covariance for separation d is σₛ² exp(−d/a). The independent variance contributes to the diagonal. Tracks are modeled independently.

- Before downsampling, the workflow saves `covariance/native_manifest.json`, each track's `*_native_vcm.npz` with C, whitening matrix W, locations and noise-model parameters for the selected native pixels, and semivariogram figures. The fitted covariance function represents the native grid.
- After downsampling, the fitted noise model is used to construct the observation covariance. `UNIFORM` evaluates the model at selected native pixels. `QUAD` propagates covariance through the actual block-average pixel weights A, yielding A C Aᵀ. Large blocks increase the cost of this propagation.
- PSO and Bayesian inversion share `covariance/*_vcm.npz` and `joint_vcm.npz`. The joint file stores block-diagonal whitening across tracks. Native pixels used for noise fitting and downsampled points used for geometry inversion are recorded separately.

## Inversion and results

For each uniform geometry, the workflow solves the two slip coefficients by batch QR reduction of the whitened design. It uses the unconstrained minimum when feasible. Otherwise it evaluates the minimum along each of the four box edges, including the corners. PSO scoring, Bayesian scoring and uniform model export use this same bounded solution.

PSO/simplex and Bayesian inference use the same spatial subset of the downsampled data, up to 300 per track by default (`bayesian.max_points_per_track`). Both whiten the LOS data and Okada Green functions before solving constrained uniform slip. PSO ranks all restarts by weighted χ². Bayesian inference uses a uniform geometry prior and the fixed-covariance profile likelihood for the two horizontal coordinates, strike, dip, top depth, width and length. By default two 40-walker ensembles run 6,000 steps each, discarding the first 3,000 steps as burn-in. The MAP geometry is the best candidate from local optimization and retained sampling. The intervals are conditional on the single-fault model and estimated covariance and are exploratory when the mixing diagnostic fails. See the [scientific references](REFERENCES.md).

Run distributed-slip inversion separately on the PSO and Bayesian MAP geometries, with equal weights on all downsampled points. For full-frame datasets, `psmest.py` forms the normal equations by applying the diagonal weights as column scales to the transposed design matrix. For each square patch size (0.5, 1, 1.5 and 2 km), divide the expanded fault length and width by that size, round each count up and multiply. Prefer a count within 200–400 and otherwise choose the nearest count to that interval. Ties favor smaller patches. Each branch scans α = 0.1, 0.5, 1, 3 and 10 on its selected mesh. Select the largest α with unrounded sampled LOS RMS no greater than `1.002 × minimum RMS` within that branch. Compare the two selected solutions on the same observation points and use the model with lower RMS, with PSO selected in a tie. Run preparation normalizes the candidate list to these five values.

`REPORT.md` compares uniform and distributed models, sampled and full-grid RMS, and GCMT/USGS solutions. Geometry intervals show the midpoint ± half-length of the 2.5%–97.5% interval, for example `(45.85 ± 1.25)°`. Rake, slip and magnitude are model point estimates. See `uniform/{pso,bayes}/` and `distributed/{pso,bayes}/` for the branch products, `distributed/selection.json` for the final choice and `distributed/best_distributed.simp` for the final slip model.

`analysis/` stores model parameters, QA and both sets of observation, simulation, residual and slip figures. `analysis/distributed_slip.png` shows the selected slip distribution. The computation directory `<run-dir>.work/forward/` stores simulations and observed-minus-simulated residuals in metres. LOS plot colorbars and reported RMS use centimetres. Each slip branch uses its own color scale from zero to a rounded upper bound covering its peak slip, in metres, shared between that branch's 2D and 3D figures. The 3D view is rotated 30° to the left from the down-dip side facing the strike and tilted down by 30°. The results directory's `bayesian/` contains posterior summaries, corner and trace figures and chain provenance. The full chains are in the computation directory.

## Provenance

`assets/runtime/source_manifest.json` records the collected PSOKINV programs, Bayesian extensions collected on December 8, 2026, and their SHA-256 checksums. Historical archive paths identify the sources. The packaged `pdsm.py` also records QUAD pixel support for covariance propagation. See the [observation manifest](assets/examples/20180825/observations_manifest.json), [preprocessing record](assets/examples/20180825/results/preprocessing/manifest.json) and [third-party notices](THIRD_PARTY_NOTICES.md).

## 中文

### 准备 case

包内 [新事件目录框架](new_case/README.md) 说明输入、case 及自动生成的配置文件位置。

```bash
python scripts/skill_cli.py init-case --event EVENT --event-utc 2020-01-01T00:00:00Z --track T1 --track T2 --out /path/to/case.json
```

先把各轨网格和 RSC 放入数据目录。省略 `--track` 会发现顶层符合 `<轨道>.phs/inc/azi.grd` 命名的文件，也支持 `.nc`、`.cdf`、`.nc4`。可重复指定 `--track` 选轨。读取相位的 `.phs.rsc` 或 `.phs.grd.rsc` 等同名头文件。当所选轨道的头文件一致时，预填 `WAVELENGTH`（m）和 `LOOKDIR` / `LOOKINGDIR`。

`init-case` 按 UTC 发震时间分别匹配 GCMT 和 USGS。时间容差为 ±120 秒，空间容差为距已知震中或任一相位 RSC 覆盖区 100 km，候选必须唯一。优先读取本地记录，必要时查询在线 GCMT 月目录及 USGS FDSN 事件服务，并读取 USGS 事件详情中的震源机制产品。`event_location` 优先用手动震中，其次为 GCMT 参考震中、USGS 震中。成功匹配会随 case 保存并在反演前复核。报告中的 `analysis/catalog_matches.json` 记录目录编号、来源、候选和检索错误。

根据相位 RSC 投影生成 UTM 的 `x/y` 初值和边界。优先使用各轨共同覆盖区，轨道无重叠时使用全部覆盖区的外包范围。将覆盖区中心和边界投影到数据所在 UTM 带，跨带时用中心所在带。缺少可用的 RSC 范围时，备选方案使用已知震中的 UTM 坐标和两个方向各 ±25 km。

几何配置依次为初值、下限和上限。默认走向 `[180, 0, 360]°`、倾角 `[49, 1, 89.9]°`、顶深 `[8, 0.01, 15] km`、宽度和长度均为 `[10, 0.1, 25] km`。每组 PSO 将一个粒子设为配置初值或热启动几何，其余粒子在边界内随机初始化。实际设置见运行目录的 `case.json` 和 `covariance/geometry.cfg`。

反演前复核列出 GCMT 两个可用节面的走向、倾角和滑动角。所选走向作为初值，沿 0–360° 圆环搜索 ±60°。例如中心 20° 在 `uniform.geometry.strike` 中存为 `[20, 320, 80]`，表示 [320°, 360°] 和 [0°, 80°]。PSO 与贝叶斯均在连续的 [320°, 440°] 上计算，导出的物理模型按模 360° 表示。所选滑动角写入 `uniform.rake_initial_deg`，沿 −180–180° 圆环取 ±60°。例如参考角 173° 对应 `uniform.rake_basis_deg = [113, -127]`，表示 [113°, 180°] 和 [−180°, −127°]。首个端点大于第二个端点时表示跨过 ±180°。均匀滑动求解以两端的滑动方向为基，用非负系数表示范围内的滑动。选 `None` 或缺少可用 GCMT 节面时，走向用 `[180, 0, 360]`，滑动角用 [−180°, 180°]，由两个正交基的有符号滑动分量覆盖。用 `--rake-deg` 手动指定滑动角参考时，走向仍按手动配置。

可用 `--event-mw` 提供 Mw。震级栏填 Mw ±0.5 或通用占位 0–10，震级约束关闭。弹性参数 `lambda_pa` 和 `mu_pa` 各预填 32 GPa。

终端用英文提示生成成功和可编辑的预填参数。值的来源及提示保存在 `case.json` 的 `parameter_sources` 和 `initialization_warnings`。可按需调整滑动角范围及形变排除区。用 `--preprocessing longwave|prepared` 和 `--data-preparation "预处理说明"` 可在生成时记录处理模式和输入历史。输入和必需字段齐全后可直接用 `run.py`，入口会检查网格配准。工作流采用单矩形断层、弹性半空间，无张裂，均匀和分布反演关闭额外平面背景项。修改采样或几何边界后新建实验。

### 校正和原生网格 VCM

探测先将各轨预校正后或已有校正的相位聚合成 0.5 km 的 LOS 单元。有相干性输入时，默认使用相干性 ≥0.3 的像元。算法用远场中位数和 MAD 分别标准化 1.25、2.5、5 km 的高斯差分响应，从高阈值种子生长连通区，并按跨轨邻近支持和震中关联确定联合形变区。黄线为各轨候选。绿线为合并后缓冲 1 km 的掩膜边界，黑框取绿线包围矩形四边各外扩 1 km。青色虚线标出外扩窗口，品红虚线表示历史人工框。`analysis/deformation_detection.json` 保存探测参数、远场定标和边界。未检测到黑框时会保存诊断并停止。可用 `preprocessing.deformation_bounds` 提供备选框，顺序为西、南、东、北。

`longwave` 将各轨原生网格裁至震中经纬度各 ±0.5°。缺少震中坐标时使用断层位置初值。预校正采用 GMT N6r，排除经纬度各 ±0.25° 的矩形。检测从预校正残差生成黑框，随后从输入相位重新开始正式两轮校正，共用黑框作排除区。第一轮窗口为经纬度各 ±0.5°。第二轮对黑框四边各外扩 8 km 的窗口内的第一轮残差拟合。外扩按 WGS84 计算，南北用子午线距离，东西按黑框中纬度换算。GMT 使用 0/1 权重网格。拟合用的相位副本也掩掉零权重像元，避免稳健迭代重算权重时将这些像元纳入。两轮趋势在覆盖两个拟合窗的网格上求值，并从有效相位中扣除。原生 VCM 在外扩窗口内、黑框外取样。`prepared` 直接检测已有校正的相位，VCM 取样和排除区采用相同规则。新运行默认按外扩窗口裁剪。可用 `--cut 42.5,43,34,35` 按西、东、南、北指定自定义窗口，裁剪限于原生观测覆盖。西界为负值时使用 `--cut=西,东,南,北`。降采样、反演和正演使用选定范围内的原生像元和观测几何。`preprocessing/manifest.json` 记录预校正、正式两轮、窗口、排除区、残差统计、裁剪和协方差输入路径。

`analysis/pre_inversion_los.png` 显示降采样前校正后的观测 LOS。会话具备图形显示时，`run.py` 用 Tk 打开这个图窗。无图形显示时，终端会给出 PNG 路径。模拟 LOS 和残差在反演后生成。适用时，GCMT 参考和节面选择分别记在 `analysis/rake_reference.json` 和 `analysis/rake_selection.json`，归档的 `case.json` 写入实际走向和滑动角搜索范围。

按 `-λ/(4π)` 将有效远场像元的相位转为 LOS（m）。每轨取最多 `bayesian.max_noise_points_per_track`（默认 1000）个原生远场像元，兼顾整体覆盖和近邻像元对。用 `insar_vcm.py` 拟合经验半变异函数，得到相关方差 σₛ²、相关长度 a 和独立方差 σₙ²。对距离 d 的两点，空间相关项是 σₛ² exp(−d/a)，独立项只加在对角线上。每轨独立建模。

- 降采样前保存 `covariance/native_manifest.json`、每轨 `*_native_vcm.npz`（估计用原生像元的矩阵 C、白化矩阵 W、像元位置和模型参数）及半变异函数图。整幅干涉图用协方差函数表示。
- 降采样后使用早先的噪声模型构造反演观测的矩阵。`UNIFORM` 直接按所选像元位置计算。`QUAD` 按各块内实际参与均值的像元传播协方差，计算 A C Aᵀ，A 是块平均权重。对大块，求取块间平均协方差需要更多计算。
- PSO 与贝叶斯共用 `covariance/*_vcm.npz` 和 `joint_vcm.npz`。后者保存按轨拼接的白化矩阵。拟合噪声用的原生像元与几何反演使用的降采样点各有记录。

### 反演和结果

每组均匀几何的两个滑动系数通过批量 QR 分解白化后的设计矩阵求解。无约束解在边界内时直接采用。无约束解越界时，求四条边及角点上的最小残差。PSO 评分、贝叶斯评分和均匀模型导出共用这套求解。

PSO/单纯形与贝叶斯使用同一空间覆盖子集（默认每轨最多 300 点，由 `bayesian.max_points_per_track` 设置）。两者在约束求解均匀滑动前，对 LOS 观测和 Okada 格林函数采用同一逐轨 VCM 白化。PSO 按加权 χ² 比较全部重启候选。贝叶斯采用有界均匀先验和固定协方差剖面似然，采样两个水平坐标、走向、倾角、顶深、宽度和长度。默认两组各 40 个 walker，各运行 6,000 步并舍弃前 3,000 步。从局部优化和保留样本中选取最优的 MAP 几何。区间以单矩形断层和估计协方差为条件。采样混合诊断未通过时，区间供探索。 [科学参考文献](REFERENCES.md)

PSO 最优几何与贝叶斯联合 MAP 几何分别运行分布滑动反演。每套分布反演都使用全部降采样点逐点同权求解。按扩展后的断层走向长度和倾向宽度除以边长后分别向上取整，在 0.5、1、1.5、2 km 的正方形尺寸中优先选 200–400 块，超出则取距区间最近的尺寸，距离相同取较小尺寸。每套固定各自网格后扫描 α = 0.1、0.5、1、3、10，按未舍入的采样 LOS RMS 计算该分支的容差上限（最小 RMS 乘以 1.002），在小于或等于此上限的候选中取最大的 α。两套各自选出 α 后，再按同一批观测点上两套入选模型的 RMS 选最终滑动分布，同值取 PSO。旧 case 中的 α 列表在准备新运行时自动更新为这五档。

`REPORT.md` 比较两套均匀和分布模型、采样和全分辨率 RMS，并给出 GCMT / USGS 对照。参数表将几何参数的贝叶斯 2.5%–97.5% 分位区间写成「中点 ± 半长」，例如 `(45.85 ± 1.25)°`。滑动角、滑动量和震级按相应模型显示点估计。模型文件保存在 `uniform/{pso,bayes}/` 和 `distributed/{pso,bayes}/`。最终选择见 `distributed/selection.json`，最终模型为 `distributed/best_distributed.simp`。 `analysis/` 包含两套拟合、滑动图、参数和 QA，`analysis/distributed_slip.png` 对应最终模型。计算目录 `<run-dir>.work/forward/` 存放两套模型各自的模拟及残差网格（m），LOS 拟合色标和报告 RMS 用 cm。PSO 和贝叶斯滑动图分别从零到覆盖自身峰值的刻度上限（m），每一套的二维和三维使用相同范围，见 `analysis/slip_colorbars.json`。三维视角以从倾向侧正对断层走向为基准，向左偏转 30° 并向下俯视 30°。结果目录的 `bayesian/` 保存分位数、角图、轨迹图和链的校验记录，完整采样链保存在计算目录。

### 来源

`assets/runtime/source_manifest.json` 记录收录的 PSOKINV 算法和 2026-12-08 收录的贝叶斯扩展及 SHA-256。历史归档路径标明源码来源。包内的 `pdsm.py` 记录 QUAD 像元支持范围，用于传播协方差。示例观测及长波处理来源见[观测清单](assets/examples/20180825/observations_manifest.json)和[预处理记录](assets/examples/20180825/results/preprocessing/manifest.json)。GCMT / USGS 快照保留原目录来源。收录代码、示例数据和外部依赖的授权见[第三方声明](THIRD_PARTY_NOTICES.md)。
