# VCM-weighted Bayesian geometry inversion

[中文](#中文)

The run failed the mixing diagnostic. The quantiles are exploratory. The maximum split R̂ was 2.55.

|Parameter|MAP|Median|2.5%|97.5%|
|---|---:|---:|---:|---:|
|x(km)|609.41|606.12|603.61|609.86|
|y(km)|3831.7|3831.6|3829.9|3832.3|
|strike(deg)|267.68|272.88|262.7|293.75|
|dip(deg)|83.399|74.854|66.185|88.463|
|depth(km)|1.9838|2.0113|0.46261|4.3484|
|width(km)|13.316|15.666|4.4801|33.843|
|length(km)|8.5087|7.9039|2.0524|25.463|

The profile likelihood uses a fixed estimated covariance and optimizes slip at each geometry. Track covariance models are independent. The dense VCM uses a spatially distributed subset. The full collection of downsampled points is used for the PSO baseline, distributed inversion and RMS checks. Distributed slip uses equal point weights without VCM weighting.

## 中文

**VCM + 贝叶斯几何反演**

采样未通过预设混合诊断，最大 split R̂ 为 2.55，分位数仅供探索。

|参数|MAP|中位数|2.5%|97.5%|
|---|---:|---:|---:|---:|
|x(km)|609.41|606.12|603.61|609.86|
|y(km)|3831.7|3831.6|3829.9|3832.3|
|strike(deg)|267.68|272.88|262.7|293.75|
|dip(deg)|83.399|74.854|66.185|88.463|
|depth(km)|1.9838|2.0113|0.46261|4.3484|
|width(km)|13.316|15.666|4.4801|33.843|
|length(km)|8.5087|7.9039|2.0524|25.463|

剖面似然使用固定的估计协方差，并在每套几何下优化滑动。各轨协方差独立建模，密集 VCM 使用空间分布子集。PSO 基线、分布反演和 RMS 核验使用全部降采样点。分布反演对观测点等权求解。
