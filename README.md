# PSOKINV InSAR Inversion Skill 1.0

[中文](#中文)

**Authors** Wanpeng Feng and Yuhao He

PSOKINV InSAR Inversion Skill runs a single-fault earthquake source inversion from co-registered, unwrapped interferograms and viewing-geometry grids. It estimates noise covariance on corrected grids before downsampling, runs separate PSO and Bayesian geometry branches, inverts distributed slip on both geometries, and exports LOS fits, residuals and fault-slip figures.

## Get started

Use Linux or WSL2 with Python 3.11 recommended, NumPy, SciPy, xarray, netCDF4, pyproj, Matplotlib, GMT, Ghostscript and Bash. Run the commands from the skill root and use paths without spaces for the package, data and outputs.

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /work/20180825/run01
```

The second command runs the bundled 2018-08-25 three-track example. The report and figures go to `run01/`. Computation files and logs go to `run01.work/`. See the [archived report](assets/examples/20180825/results/REPORT.md) for the example results and diagnostics. For another event, follow the [new-event guide](new_case/README.md) to create a case with `scripts/skill_cli.py init-case` and then pass it to `run.py --case`.

## Documentation

- [Skill and workflow](SKILL.md)
- [Methods, parameters and outputs](METHOD.md)
- [2018-08-25 example and numerical limitations](assets/examples/20180825/EXAMPLE.md)
- [Citations](REFERENCES.md) and [software citation metadata](CITATION.cff)
- [License and third-party notices](THIRD_PARTY_NOTICES.md)

The 1.0 release updates the packaged documentation and citation metadata. The bundled results record the 0.6.8 example run. Its Bayesian mixing diagnostic failed, and a fixed-geometry check identified a limitation of the bundled uniform-slip solver.

## 中文

**版本 1.0 · 作者** Wanpeng Feng、Yuhao He

PSOKINV InSAR 反演 skill 使用同一轨内已配准的解缠干涉图和观测几何网格开展单断层震源反演。程序在校正后的网格上先估计噪声协方差，再降采样，分别进行 PSO 和贝叶斯几何反演，在两套几何上求分布滑动，并输出 LOS 拟合、残差和断层滑动图。

### 快速开始

使用 Linux 或 WSL2，推荐 Python 3.11，并安装 NumPy、SciPy、xarray、netCDF4、pyproj、Matplotlib、GMT、Ghostscript 和 Bash。从 skill 根目录运行，程序包、数据和输出均使用无空格路径。

```bash
python scripts/skill_cli.py doctor
python run.py --run-dir /work/20180825/run01
```

第二条命令运行包内 2018 年 8 月 25 日三轨示例。报告和图件保存在 `run01/`，计算文件和日志保存在 `run01.work/`。可先查看[示例归档报告](assets/examples/20180825/results/REPORT.md)中的结果和诊断。处理其他事件时，按[新事件指南](new_case/README.md)用 `scripts/skill_cli.py init-case` 创建配置，再用 `run.py --case` 运行。

### 文档

- [Skill 与工作流](SKILL.md)
- [方法、参数和输出](METHOD.md)
- [2018 年 8 月 25 日示例及数值限制](assets/examples/20180825/EXAMPLE.md)
- [参考文献](REFERENCES.md)与[软件引用元数据](CITATION.cff)
- [许可证和第三方声明](THIRD_PARTY_NOTICES.md)

1.0 更新了包内说明文档和引用元数据，示例数值沿用 0.6.8 的运行记录。该示例的贝叶斯采样未通过混合诊断，固定几何的对照也显示包内均匀滑动求解器存在数值限制。
