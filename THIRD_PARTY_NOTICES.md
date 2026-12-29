# Source, data and license notices

[中文](#中文)

The [MIT license](LICENSE) covers the integration layer and its documentation. The numerical runtime, processed observations, derived example products and third-party catalog records retain their own terms.

- The skill builds on the Python port of Wanpeng Feng’s MATLAB PSOKINV. [Original MATLAB repository](https://github.com/wpfeng/psokinv)
- The collected PSOKINV sources and Bayesian/VCM extensions are listed with their provenance and SHA-256 checksums in the [runtime manifest](assets/runtime/source_manifest.json). The manifest records the local `pdsm.py` change for sampling support, the `psokinv.py` change for the weighted geometry adapter, the `psmest.py` diagonal-weight scaling update, and the native-grid forward changes in `py_insarfitting_LOSSIM.py`. The Okada implementation retains its upstream attribution in the source.
- The processed 2018-08-25 observations and example products have separate [observation provenance](assets/examples/20180825/observations_manifest.json) and [preprocessing records](assets/examples/20180825/results/preprocessing/manifest.json).
- Global CMT and USGS catalog snapshots retain original event IDs and source URLs. Cite the providers when using these records.
- Install NumPy, SciPy, xarray, netCDF4, pyproj, Matplotlib, rasterio, GMT, Ghostscript and Bash separately under their respective terms. The papers listed in [References](REFERENCES.md) are cited by bibliography and DOI.

The collected release files do not establish public redistribution permission for the bundled numerical runtime or processed example data and products. Verify the applicable terms with the rights holders before uploading the full archive to a public GitHub repository. Historical archive and run paths document provenance.

## 中文

[MIT 许可证](LICENSE)适用于集成层及对应说明文档。数值程序、处理后的观测、示例衍生成果和第三方目录记录分别适用其自身的授权条款。

- 本 skill 基于 Wanpeng Feng 的 MATLAB 版 PSOKINV 移植到 Python 后的程序整理。 [MATLAB 版 PSOKINV 仓库](https://github.com/wpfeng/psokinv)
- [运行源码清单](assets/runtime/source_manifest.json)记录了收录的 PSOKINV 源码、贝叶斯和 VCM 扩展、对应来源及 SHA-256 校验值。清单记录了 `pdsm.py` 的采样支持范围修改、`psokinv.py` 的加权几何接口修改、`psmest.py` 的对角权重缩放修改，以及 `py_insarfitting_LOSSIM.py` 的原生网格正演修改。Okada 实现保留了源码中的上游署名。
- 2018 年 8 月 25 日示例的已处理观测和产物有独立的[观测来源记录](assets/examples/20180825/observations_manifest.json)和[预处理记录](assets/examples/20180825/results/preprocessing/manifest.json)。
- Global CMT 和 USGS 的目录快照保留原始事件编号和来源网址。使用这些记录时应引用相应目录。
- NumPy、SciPy、xarray、netCDF4、pyproj、Matplotlib、rasterio、GMT、Ghostscript 和 Bash 按各自条款另行安装。[参考文献](REFERENCES.md)提供论文书目信息及 DOI。

收录材料中缺少可以确认数值程序、已处理示例数据及其产物允许公开再分发的授权。将完整压缩包上传到公开 GitHub 仓库前，请向权利人核实适用条款。历史归档和运行路径用于记录来源。
