---
name: psokinv-inversion
description: Run PSOKINV for coseismic InSAR, from long-wavelength correction and noise covariance estimation through PSO and Bayesian inversion, distributed slip, LOS simulation and mapping.
metadata:
  version: "1.2"
  authors: "Yuhao He, Wanpeng Feng"
---

# PSOKINV InSAR inversion

[中文](#中文)

Provide a co-registered unwrapped phase, incidence angle and flight heading grid with companion RSC headers for each track. Phase uses radians, angles use degrees, LOS and slip use metres internally, and fault dimensions and depths use kilometres.

1. Use `init-case` to generate a new case. Phase RSC footprints supply the UTM position and bounds. See the [geometry defaults](METHOD.md) and [new-event guide](new_case/README.md). A co-registered coherence grid is optional.
2. For `longwave`, use a preliminary GMT N6r fit within ±0.5° of the epicenter on both axes, excluding ±0.25° on both axes. Detect deformation on these residuals. The merged region buffered by 1 km forms the green outline. Extend its bounding rectangle by 1 km on each side to form the black box. Restart from the input phase and fit two GMT N6r trends with zero weights inside the black box. The first fit uses the ±0.5° window. The second fits the first-pass residuals in a window extending 8 km beyond each side of the black box. This outer window also sets the VCM sampling bounds and the default crop of every new run. VCM samples outside the black box. Pass `--cut WEST,EAST,SOUTH,NORTH` for a custom crop. Use `prepared` to detect directly on previously corrected inputs. The bundled example starts from full-frame ERA5-corrected interferograms.
3. Before downsampling, `run.py` opens the LOS preview in a separate Tk window when a graphical display is available. It saves `analysis/deformation_detection.png` and `analysis/pre_inversion_los.png`. For new cases with GCMT data, the terminal lists strike, dip and rake for each usable plane. Enter `NP1`, `NP2` or `None`. To review and continue separately, use `--preprocess-only`, then resume with `--nodal-plane NP1`, `NP2` or `None`. The selected GCMT plane sets the initial strike and rake, with a circular ±60° range for each. Strike can cross 0° and rake can cross ±180°. `None` or missing GCMT planes uses full strike and rake ranges. The bundled example uses fixed rake −17° with [−77°, 43°] and full strike. GCMT and USGS lookup records are saved in `analysis/catalog_matches.json`.
4. Downsample track by track with `pdsm.py`. Run hybrid PSO/simplex and Bayesian geometry inference using the same per-track VCM and spatial subset. Save the PSO and Bayesian MAP uniform models. The Bayesian default is 6,000 steps per ensemble.
5. Use `psmest.py` to invert slip on each geometry. The default mesh target is 200–400 patches. Test α = 0.1, 0.5, 1, 3 and 10. In each branch select the largest α whose sampled LOS RMS is within 0.2% of its minimum, then compare the two selected models on the same samples.
6. Simulate LOS at full resolution and compute observed minus simulated residuals. Export both sets of fit and slip figures, the Bayesian diagnostics and numerical checks. Each branch scales its slip colorbar to its own peak slip. Compare PSO point estimates with Bayesian 95% posterior geometry intervals displayed as midpoint ± half-length.

## Run

Use Linux or WSL2 with Python 3.11 recommended. Install NumPy, SciPy, xarray, netCDF4, pyproj, Matplotlib, rasterio, GMT, Ghostscript and Bash. CUDA/CuPy is optional. Run from the skill root and use paths without spaces for the skill, data and outputs.

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /path/to/new_run
python run.py --case /path/to/case.json --run-dir /path/to/new_event_run
python run.py --resume --run-dir /path/to/interrupted_run
```

`run.py` checks the inputs, prepares the directories and shows progress in English, including the α scan and each Bayesian ensemble's updates at every 1,000 steps and at completion. Running without arguments uses the bundled example and writes to a new directory under `~/psokinv_runs/`. The result directory follows the example's `results/` layout. Full computation files live in the sibling `<run-dir>.work/`. Pass the original result directory when resuming. For stage-level debugging use `python scripts/skill_cli.py stage --run-dir /path/to/new_run.work --name STAGE`.

The stage order is `preprocess → covariance → preview → downsample → uniform → bayesian → distributed → forward → report → finalize`. Use a fresh run directory after changing the case or code.

[Methods, configuration and outputs](METHOD.md) · [2018-08-25 example](assets/examples/20180825/EXAMPLE.md) · [References](REFERENCES.md)

## 中文

输入是地理坐标下同网格的解缠相位、入射角、航向角及配套 RSC。相位用 rad，角度用度，内部 LOS 和滑动用 m，断层长宽和深度用 km。

1. 用 `init-case` 生成新事件配置。按相位 RSC 覆盖范围确定 UTM 位置及边界。参见[默认参数](METHOD.md#中文)和[新事件指南](new_case/README.md#中文)。可提供配准后的相干性网格。
2. `longwave` 先在震中经纬度各 ±0.5° 的窗口内预校正，排除各 ±0.25° 的矩形。用预校正残差检测形变，合并后的区域缓冲 1 km 得到绿线。将绿线的包围矩形四边各外扩 1 km 得到黑框。从输入相位重新做两轮 GMT N6r，黑框内像元在两轮均赋零权重。第一轮在各 ±0.5° 窗口拟合。第二轮在黑框四边再各外扩 8 km 的窗口内拟合第一轮残差。该窗口也是 VCM 取样和所有新运行的默认裁剪范围。VCM 取样排除黑框。可用 `--cut 西,东,南,北` 自定义裁剪范围。`prepared` 直接检测已有校正的输入。包内示例使用全幅 ERA5 校正解缠相位。
3. 降采样前，`run.py` 在有图形显示的会话中打开独立的 Tk LOS 预览窗口，并保存 `analysis/deformation_detection.png` 和 `analysis/pre_inversion_los.png`。新事件在终端列出可用 GCMT 节面的走向、倾角和滑动角，输入 `NP1`、`NP2` 或 `None`。可先用 `--preprocess-only`，再以 `--resume --nodal-plane NP1`、`NP2` 或 `None` 续跑。所选节面提供走向和滑动角的初值，两者均沿圆环搜索 ±60°。走向可以跨 0°，滑动角可以跨 ±180°。选 `None` 或缺少可用 GCMT 节面时，走向和滑动角均用全范围。包内示例仍使用全走向和固定滑动角参考 −17°，范围 [−77°, 43°]。GCMT 和 USGS 的检索记录保存在 `analysis/catalog_matches.json`。
4. 用 `pdsm.py` 逐轨降采样。PSO/单纯形和贝叶斯几何反演使用同一逐轨 VCM 和样本子集，保留 PSO 与贝叶斯 MAP 两套均匀模型。贝叶斯默认每组采样 6,000 步。
5. 用 `psmest.py` 在两套几何上各自划分子断层，试算 α = 0.1、0.5、1、3、10。默认网格目标为 200–400 块。每套几何在自身最小采样 LOS RMS 的 0.2% 容差内取最大的 α，再用同一批观测点上两套入选模型的 RMS 选最终滑动分布。
6. 逐轨全分辨率正演，保存观测减模拟的残差。输出两套 LOS 与滑动图件、贝叶斯诊断和核验报告。每套滑动图按各自的峰值滑动确定色标。几何参数表并列显示 PSO 点估计和贝叶斯 95% 后验区间，区间用「中点 ± 半长」表示。

### 运行

环境为 Linux 或 WSL2，建议用 Python 3.11，安装 NumPy、SciPy、xarray、netCDF4、pyproj、Matplotlib、rasterio、GMT、Ghostscript 和 Bash。CUDA/CuPy 可选。命令从 skill 根目录运行，skill、数据和输出路径均使用无空格路径。

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /path/to/new_run
python run.py --case /path/to/case.json --run-dir /path/to/new_event_run
python run.py --resume --run-dir /path/to/interrupted_run
```

`run.py` 自动检查输入、准备目录并执行所有阶段，用英文在终端显示当前步骤、采样步数及 α 扫描进度。贝叶斯采样每组每 1,000 步更新一次进度，并记录结束步。直接执行 `python run.py` 运行包内示例，结果写到用户主目录的 `psokinv_runs/`。`--run-dir` 指定与示例 `results/` 同结构的结果目录。完整工作数据保存在同级的 `<run-dir>.work/`。续跑继续传原 `--run-dir`，按阶段调试时用 `python scripts/skill_cli.py stage --run-dir /path/to/new_run.work --name STAGE`。环境检查用 `python scripts/skill_cli.py doctor`。

完整顺序为 `preprocess → covariance → preview → downsample → uniform → bayesian → distributed → forward → report → finalize`。修改 case 或运行代码后新建运行目录。

[方法、配置与输出](METHOD.md) · [2018-08-25 示例](assets/examples/20180825/EXAMPLE.md) · [参考文献](REFERENCES.md)
