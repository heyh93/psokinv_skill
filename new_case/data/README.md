# Input grids and RSC headers

[中文](#中文)

Place each track's grids and headers here. For T72, use `T72.phs.grd`, `T72.inc.grd` and `T72.azi.grd`, with `T72.phs.rsc`, `T72.inc.rsc` and `T72.azi.rsc` or the equivalent `*.grd.rsc` names. Use a common geographic grid for all three files in a track. The phase RSC wavelength and look direction must agree with the case configuration.

`init-case` discovers standard filenames. Enter custom grid filenames under `tracks` in the generated case. See the [new-event guide](../README.md).

## 中文

把各轨的网格和头文件放在本目录。以 T72 为例，标准网格文件名为 `T72.phs.grd`、`T72.inc.grd`、`T72.azi.grd`，头文件可用 `T72.phs.rsc`、`T72.inc.rsc`、`T72.azi.rsc` 或对应的 `*.grd.rsc` 命名。同一轨的三张网格须在相同地理网格上配准，相位 RSC 的波长和视向须与配置一致。

`init-case` 自动识别标准文件名。使用自定义文件名时，在生成的配置的 `tracks` 中填写实际网格名。 [新事件指南](../README.md)
