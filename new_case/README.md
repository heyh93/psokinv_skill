# New-event workspace

[中文](#中文)

Use a separate directory without spaces on Linux or WSL2 for each event. Put each track's geographic unwrapped phase, incidence and flight heading grids and their RSC headers in `data/`. Phase is in radians and angles in degrees. The grids for one track must align. For T72 use `T72.phs.grd`, `T72.inc.grd`, `T72.azi.grd` and headers such as `T72.phs.rsc` or `T72.phs.grd.rsc`. To use coherence, add a `coherence` filename to the track in `case.json` and provide its aligned grid and RSC.

```bash
python scripts/skill_cli.py init-case \
  --event MY_EVENT --event-utc YYYY-MM-DDTHH:MM:SSZ \
  --track T72 --track T174 --out /work/MY_EVENT/case.json
python run.py --case /work/MY_EVENT/case.json \
  --run-dir /work/MY_EVENT/run01 --preprocess-only
```

| Option | Behavior |
|---|---|
| `--event`, `--event-utc`, `--out` | Required for `init-case`. Use an ASCII event label, an actual UTC origin time such as `2018-11-25T16:37:32.7Z`, and a new JSON path. |
| `--track`, `--data-root` | Repeat `--track` for selected tracks or omit it to discover standard filenames. The input directory defaults to `data/` next to the case. |
| `--cut` | Optional in `init-case` or `run.py`. New runs default to a window 8 km beyond each side of the detected black box. For custom cropping use `--cut 42.5,43,34,35` in west, east, south, north order, in degrees. |
| `--preprocessing longwave\|prepared` | `longwave` is the default. `prepared` accepts previously corrected input. |
| `--event-location LON LAT`, `--event-mw MW` | Set a known location and moment magnitude. The location guides catalog matching and deformation detection. |
| `--rake-deg ANGLE`, `--nodal-plane NP1\|NP2\|None` | Optional fixed manual rake, GCMT plane selection or full strike and rake ranges. |
| `--data-preparation TEXT` | Record previous corrections, masks and other input preparation in the case. |

Complete any fields printed under `Still to fill`, such as `looking_direction`. The preview is in `run01.work/analysis/`. Review `deformation_detection.png` and `pre_inversion_los.png`. The terminal and `rake_reference.json` list strike, dip and rake for the matched GCMT planes. The LOS preview opens in a separate window when the Linux or WSL session has a graphical display and Python Tk support. For SSH, use X11 forwarding and a local X server, or open the saved PNG. Then continue with the chosen plane.

```bash
python run.py --resume --run-dir /work/MY_EVENT/run01 --nodal-plane NP2
```

The selected plane sets the starting strike and rake. The strike search is ±60° on the circle. For a 20° reference it covers [0°, 80°] and [320°, 360°]. The rake interval is ±60° on the −180–180° circle. A 173° reference covers [113°, 180°] and [−180°, −127°]. The same rule applies to `--rake-deg`. Enter `None` or pass `--nodal-plane None` for full strike and rake ranges, also used when no plane is available. The catalog record in `analysis/catalog_matches.json` shows the results of matching the UTC origin time with the epicenter or the input footprints. Run without `--preprocess-only` to choose at the terminal prompt. The preliminary fit uses ±0.5° in longitude and latitude around the epicenter and excludes ±0.25° on both axes. The detector buffers the merged footprint by 1 km to obtain the green outline, then expands its bounding rectangle by 1 km on each side to obtain the black box. The two correction passes restart from the input phase and both exclude that box. The first fit uses the ±0.5° window. The second fits within a window 8 km beyond each side of the black box. Native-grid VCM samples corrected pixels within the expanded window and outside the black box. A custom crop selects the inversion and forward-modeling extent within the preprocessing coverage. The final case, models, `REPORT.md` and figures are exported to `run01/`. Full calculation files and logs remain in `run01.work/`. See [Methods](../METHOD.md) for detector parameters and the explicit fallback box.

## 中文

在 Linux 或 WSL2 上为每个新事件建立独立的无空格目录。把每轨配准后的地理解缠相位、入射角、航向角和配套 RSC 放在 `data/`，相位用 rad，角度用度。以 T72 为例，网格使用 `T72.phs.grd`、`T72.inc.grd`、`T72.azi.grd`，头文件可用 `T72.phs.rsc` 或 `T72.phs.grd.rsc`。如有同网格相干性数据，可在轨道配置中添加 `coherence` 文件名，并提供网格和 RSC。

```bash
python scripts/skill_cli.py init-case \
  --event MY_EVENT --event-utc YYYY-MM-DDTHH:MM:SSZ \
  --track T72 --track T174 --out /work/MY_EVENT/case.json
python run.py --case /work/MY_EVENT/case.json \
  --run-dir /work/MY_EVENT/run01 --preprocess-only
```

| 参数 | 用法 |
|---|---|
| `--event`、`--event-utc`、`--out` | `init-case` 必填。填写事件标识、UTC 发震时间（例如 `2018-11-25T16:37:32.7Z`）和新的 JSON 路径。 |
| `--track`、`--data-root` | 每个 `--track` 选择一轨。省略时按标准文件名发现轨道。数据目录默认是配置文件旁的 `data/`。 |
| `--cut` | 可在生成配置或运行时指定。默认按检测黑框四边各外扩 8 km 的窗口裁剪，`--cut 42.5,43,34,35` 按西、东、南、北自定义，单位为度。 |
| `--preprocessing longwave\|prepared` | 默认 `longwave`。已有长波校正的数据用 `prepared`。 |
| `--event-location LON LAT`、`--event-mw MW` | 用于填写已知震中和矩震级。震中用于目录匹配和形变检测。 |
| `--rake-deg ANGLE`、`--nodal-plane NP1\|NP2\|None` | 可选。手动指定滑动角参考、选择 GCMT 节面或使用走向和滑动角全范围。 |
| `--data-preparation TEXT` | 在 case 中记录已有校正、掩膜和其他输入准备工作。 |

若终端列出 `Still to fill`，先补齐 `looking_direction` 等字段。预处理完成后，先查看 `run01.work/analysis/` 内的 `deformation_detection.png` 和 `pre_inversion_los.png`。终端和 `rake_reference.json` 列出匹配的 GCMT 节面走向、倾角、滑动角。有图形显示且 Python 支持 Tk 时，终端会同时打开 LOS 预览窗口。通过 SSH 运行可使用 X11 转发和本地 X 服务器，也可直接打开保存的 PNG。以下命令选择第二节面并继续运行。

```bash
python run.py --resume --run-dir /work/MY_EVENT/run01 --nodal-plane NP2
```

所选走向和滑动角作为初值。走向沿圆环搜索 ±60°，例如参考走向 20° 对应 0–80° 和 320–360°。滑动角也沿圆环取 ±60°。例如参考滑动角 173° 对应 113–180° 和 −180 至 −127°。手动用 `--rake-deg` 指定参考角时使用相同规则。可在交互提示输入 `NP1`、`NP2` 或 `None`。选 `None` 或无可用 GCMT 节面时，两者都用全范围。程序按 UTC 发震时间加震中或相位 RSC 覆盖范围匹配目录，记录见 `analysis/catalog_matches.json`。去掉 `--preprocess-only` 可直接交互选择。先在震中经纬度各 ±0.5° 的窗口内预校正，排除各 ±0.25° 的矩形。用预校正结果检测形变后，将合并区域缓冲 1 km 得到绿线，再将其包围矩形四边各外扩 1 km 得到黑框。正式两轮从输入相位重新开始，共用黑框作排除区。第一轮拟合窗口为经纬度各 ±0.5°。第二轮使用黑框四边各外扩 8 km 的窗口。原生 VCM 在校正后的外扩窗口内、黑框外取样。降采样、反演和正演使用裁后的网格。最终配置、模型、报告和图件归档到 `run01/`，完整计算文件和日志保留在 `run01.work/`。检测参数和备用排除框见[方法说明](../METHOD.md#中文)。
