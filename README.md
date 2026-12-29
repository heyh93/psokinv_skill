# PSOKINV InSAR Inversion Skill 1.2

[中文](#中文)

**Authors** Yuhao He and Wanpeng Feng

This skill packages and extends the Python port of Wanpeng Feng’s MATLAB PSOKINV program. [Original MATLAB PSOKINV repository](https://github.com/wpfeng/psokinv)

## Scientific references

1. Feng, W., & Li, Z. (2010). A novel hybrid PSO/simplex algorithm for determining earthquake source parameters using InSAR observations. *Progress in Geophysics*, 25(4), 1189–1196. In Chinese. [DOI](https://doi.org/10.3969/j.issn.1004-2903.2010.04.007) · [University of Glasgow record](https://eprints.gla.ac.uk/48148/)
2. Feng, W., Li, Z., Elliott, J. R., Fukushima, Y., Hoey, T., Singleton, A., Cook, R., & Xu, Z. (2013). The 2011 M<sub>W</sub> 6.8 Burma earthquake: Fault constraints provided by multiple SAR techniques. *Geophysical Journal International*, 195(1), 650–660. [DOI](https://doi.org/10.1093/gji/ggt254)
3. Okada, Y. (1985). Surface deformation due to shear and tensile faults in a half-space. *Bulletin of the Seismological Society of America*, 75(4), 1135–1154. [DOI](https://doi.org/10.1785/BSSA0750041135)
4. Okada, Y. (1992). Internal deformation due to shear and tensile faults in a half-space. *Bulletin of the Seismological Society of America*, 82(2), 1018–1040. [DOI](https://doi.org/10.1785/BSSA0820021018)

## Workflow

PSOKINV InSAR Inversion Skill runs a single-fault earthquake source inversion from co-registered, unwrapped interferograms and viewing-geometry grids. It estimates noise covariance on corrected grids before downsampling and applies it to both PSO and Bayesian uniform-geometry searches. It inverts distributed slip on both geometries and exports full-resolution LOS fits, residuals and slip figures. For new events, the pre-inversion review shows the detected deformation and the corrected LOS and lets the user choose a GCMT nodal plane as the reference for strike and rake. New cases match GCMT and USGS using the UTC origin time and a known epicenter or the phase grid footprints. [Methods](METHOD.md) · [New-event guide](new_case/README.md)

## Get started

Use Linux or WSL2 with Python 3.11 recommended, NumPy, SciPy, xarray, netCDF4, pyproj, Matplotlib, rasterio, GMT, Ghostscript and Bash. Run the commands from the skill root and use paths without spaces for the package, data and outputs.

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /work/20180825/run01
```

The second command runs the bundled 2018-08-25 example from three full-frame ERA5-corrected unwrapped interferograms. It detects deformation after a preliminary detrend and uses the detected black box as the exclusion for both correction fits and VCM. The black box extends 1 km beyond the bounding rectangle of the green outline on each side. A window 8 km beyond each side of the black box sets the second fit, VCM sampling and default crop. The report and figures go to `run01/`. Computation files and logs go to `run01.work/`. See the [example workflow, residuals and inversion results](assets/examples/20180825/EXAMPLE.md). For another event, follow the [new-event guide](new_case/README.md) to create a case with `scripts/skill_cli.py init-case` and then pass it to `run.py --case`.

## Example data

The example data are stored separately to keep this repository small. Download the [2018-08-25 example data](https://github.com/heyh93/psokinv_skill/releases/tag/example-data-20180825) (about 550 MB) and extract the archive at the skill root. It restores `assets/examples/20180825/data/` with the 24 `.grd` and `.rsc` files used by the bundled example.

## Documentation

- [Skill and workflow](SKILL.md)
- [Methods, parameters and outputs](METHOD.md)
- [2018-08-25 example and numerical limitations](assets/examples/20180825/EXAMPLE.md)
- [Citations](REFERENCES.md) and [software citation metadata](CITATION.cff)
- [License and third-party notices](THIRD_PARTY_NOTICES.md)

The bundled example uses the fixed geometry presets and VCM weighting for both uniform branches. See the [example notes](assets/examples/20180825/EXAMPLE.md) for the run settings, results and diagnostics.

## 中文

**版本 1.2 · 作者** Yuhao He、Wanpeng Feng

本 skill 在 Wanpeng Feng 的 MATLAB 版 PSOKINV 移植到 Python 后的程序基础上整理并扩展。四篇论文列在本文开头。 [MATLAB 版 PSOKINV 仓库](https://github.com/wpfeng/psokinv) · [中文参考文献](REFERENCES.md#中文)

PSOKINV InSAR 反演 skill 使用同一轨内已配准的解缠干涉图和观测几何网格开展单断层震源反演。程序在校正后的网格上先估计噪声协方差，再降采样，协方差同时用于 PSO 和贝叶斯几何反演。两套几何分别求分布滑动，并输出 LOS 拟合、残差和断层滑动图。新事件按 UTC 发震时间及震中或干涉图覆盖范围匹配 GCMT 和 USGS。选定 GCMT 节面后，程序按该节面的走向和滑动角设置搜索范围。贝叶斯默认每组采样 6,000 步。

### 快速开始

使用 Linux 或 WSL2，推荐 Python 3.11，并安装 NumPy、SciPy、xarray、netCDF4、pyproj、Matplotlib、rasterio、GMT、Ghostscript 和 Bash。从 skill 根目录运行，程序包、数据和输出均使用无空格路径。

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /work/20180825/run01
```

第二条命令使用三轨全幅 ERA5 校正解缠干涉图运行包内 2018 年 8 月 25 日示例。先用预校正结果检测形变区，再从输入相位重新做两轮长波校正。两轮长波校正和 VCM 均排除检测黑框。绿线的包围矩形四边各外扩 1 km 得到黑框。黑框四边再各外扩 8 km，作为第二轮拟合、VCM 取样和默认裁剪窗口。报告和图件保存在 `run01/`，计算文件和日志保存在 `run01.work/`。见[示例流程、残差和反演结果](assets/examples/20180825/EXAMPLE.md#中文)。处理其他事件时，按[新事件指南](new_case/README.md)用 `scripts/skill_cli.py init-case` 创建配置，再用 `run.py --case` 运行。

### 示例数据

示例数据单独存放，以减小本仓库体积。请到[示例数据下载页](https://github.com/heyh93/psokinv_skill/releases/tag/example-data-20180825)下载 2018 年 8 月 25 日示例数据（约 550 MB），并在 skill 根目录解压。压缩包会恢复 `assets/examples/20180825/data/`，其中包含内置示例使用的 24 个 `.grd` 和 `.rsc` 文件。

### 文档

- [Skill 与工作流](SKILL.md)
- [方法、参数和输出](METHOD.md)
- [2018 年 8 月 25 日示例及数值限制](assets/examples/20180825/EXAMPLE.md)
- [参考文献](REFERENCES.md)与[软件引用元数据](CITATION.cff)
- [许可证和第三方声明](THIRD_PARTY_NOTICES.md)

包内示例使用固定几何默认值，两种均匀反演均采用 VCM 加权。运行设置、结果和诊断见[示例说明](assets/examples/20180825/EXAMPLE.md#中文)。
