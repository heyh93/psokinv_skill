---
name: psokinv-inversion
description: Run PSOKINV for coseismic InSAR, from long-wavelength correction and noise covariance estimation through PSO and Bayesian inversion, distributed slip, LOS simulation and mapping.
metadata:
  version: "1.0"
  authors: "Wanpeng Feng, Yuhao He"
---

# PSOKINV InSAR inversion

[中文](#中文)

Provide a co-registered unwrapped phase, incidence angle and flight heading grid with companion RSC headers for each track. Phase uses radians, angles use degrees, LOS and slip use metres internally, and fault dimensions and depths use kilometres.

1. Use `init-case --cut y|n` to generate a case. Event time and coverage in the phase RSC headers are used to match the GCMT monthly catalog. A match supplies editable UTM position bounds and search settings from the selected nodal plane, centroid depth and magnitude. Use `--nodal-plane 1|2` to choose a plane. New cases default to 12,000 steps per Bayesian ensemble with a 3,000-step burn-in. See the [new-event guide](new_case/README.md).
2. For uncorrected grids, apply one masked robust GMT N6r long-wavelength correction. With `--cut y`, crop the phase, incidence and heading together to the window extending 25 km in each cardinal direction from the epicenter. With `--cut n`, keep each track's full extent. Use `preprocessing.mode=prepared` to start with corrected grids.
3. Estimate per-track noise variance–covariance models from far-field LOS on the corrected native grids, excluding the deformation area. Save the native-grid covariance records before downsampling and PSO.
4. Downsample track by track with `pdsm.py`. Run the hybrid PSO/simplex uniform inversion with `psokinv.py` and VCM-weighted Bayesian geometry inference using `psokinv_bayes.py`. Save the PSO and Bayesian MAP uniform models.
5. Use `psmest.py` to invert slip on each geometry. The default mesh target is 200–400 patches. Test α = 0.1, 0.5, 1, 3 and 10. In each branch select the largest α whose sampled LOS RMS is within 0.2% of its minimum, then compare the two selected models on the same samples.
6. Simulate LOS at full resolution and compute observed minus simulated residuals. Export both sets of fit and slip figures, the Bayesian diagnostics and numerical checks. Each branch scales its slip colorbar to its own peak slip. Compare PSO point estimates with Bayesian medians and 95% posterior quantile intervals for geometry.

## Run

Use Linux or WSL2 with Python 3.11 recommended. Install NumPy, SciPy, xarray, netCDF4, pyproj, Matplotlib, GMT, Ghostscript and Bash. CUDA/CuPy is optional. Run from the skill root and use paths without spaces for the skill, data and outputs.

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /path/to/new_run
python run.py --case /path/to/case.json --run-dir /path/to/new_event_run
python run.py --resume --run-dir /path/to/interrupted_run
```

`run.py` checks the inputs, prepares the directories and shows progress in English, including the α scan and each Bayesian ensemble's updates at every 1,000 steps and at completion. Running without arguments uses the bundled example and writes to a new directory under `~/psokinv_runs/`. The result directory follows the example's `results/` layout. Full computation files live in the sibling `<run-dir>.work/`. Pass the original result directory when resuming. For stage-level debugging use `python scripts/skill_cli.py stage --run-dir /path/to/new_run.work --name STAGE`.

The stage order is `preprocess → covariance → downsample → uniform → bayesian → distributed → forward → report → finalize`. Use a fresh run directory after changing the case or code.

[Methods, configuration and outputs](METHOD.md) · [2018-08-25 example](assets/examples/20180825/EXAMPLE.md) · [References](REFERENCES.md)

## 中文

输入是地理坐标下同网格的解缠相位、入射角、航向角及配套 RSC。相位用 rad，角度用度，内部 LOS 和滑动用 m，断层长宽和深度用 km。

1. 用 `init-case --cut y|n` 生成新事件配置。根据事件 UTC 和 RSC 覆盖范围查询 GCMT 月目录。匹配后用参考震中设定 UTM 位置范围，用所选节面、质心深度和震级生成可编辑的几何与滑动角范围。可用 `--nodal-plane 1|2` 切换节面。新事件默认每组贝叶斯采样 12,000 步，舍弃前 3,000 步。参见 [目录框架](new_case/README.md)。
2. 对待处理网格先做一次形变区屏蔽的 GMT N6r 长波校正。`--cut y` 随后从震中沿四个方位各取 25 km，同步裁剪相位、入射角和航向角。`--cut n` 跳过裁剪。已校正网格可用 `preprocessing.mode=prepared` 直接进入裁剪判断。
3. 在校正后的原生网格上，逐轨排除形变区，用远场 LOS 拟合噪声协方差模型，保存每轨原生 VCM 和参数。此步骤在反演降采样和 PSO 之前完成。
4. 用 `pdsm.py` 逐轨降采样，再用 `psokinv.py` 做 PSO 和单纯形均匀反演。随后通过 `psokinv_bayes.py` 运行带 VCM 的贝叶斯反演，保留 PSO 与贝叶斯 MAP 两套均匀模型。
5. 用 `psmest.py` 在两套几何上各自划分子断层，试算 α = 0.1、0.5、1、3、10。默认网格目标为 200–400 块。每套几何在自身最小采样 LOS RMS 的 0.2% 容差内取最大的 α，再用同一批观测点上两套入选模型的 RMS 选最终滑动分布。
6. 逐轨全分辨率正演，保存观测减模拟的残差。输出两套 LOS 与滑动图件、贝叶斯诊断和核验报告。每套滑动图按各自的峰值滑动确定色标。几何参数表给出 PSO 点估计与贝叶斯中位数及 95% 后验分位区间。

### 运行

环境为 Linux 或 WSL2，建议用 Python 3.11，安装 NumPy、SciPy、xarray、netCDF4、pyproj、Matplotlib、GMT、Ghostscript 和 Bash。CUDA/CuPy 可选。命令从 skill 根目录运行，skill、数据和输出路径均使用无空格路径。

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /path/to/new_run
python run.py --case /path/to/case.json --run-dir /path/to/new_event_run
python run.py --resume --run-dir /path/to/interrupted_run
```

`run.py` 自动检查输入、准备目录并执行所有阶段，用英文在终端显示当前步骤、采样步数及 α 扫描进度。贝叶斯采样每组每 1,000 步更新一次进度，并记录结束步。直接执行 `python run.py` 运行包内示例，结果写到用户主目录的 `psokinv_runs/`。`--run-dir` 指定与示例 `results/` 同结构的结果目录。完整工作数据保存在同级的 `<run-dir>.work/`。续跑继续传原 `--run-dir`，按阶段调试时用 `python scripts/skill_cli.py stage --run-dir /path/to/new_run.work --name STAGE`。环境检查用 `python scripts/skill_cli.py doctor`。

完整顺序为 `preprocess → covariance → downsample → uniform → bayesian → distributed → forward → report → finalize`。修改 case 或运行代码后新建运行目录。

[方法、配置与输出](METHOD.md) · [2018-08-25 示例](assets/examples/20180825/EXAMPLE.md) · [参考文献](REFERENCES.md)
