#!/usr/bin/env python3
"""Plot and verify outputs of the unchanged original PSOKINV programs."""
from pathlib import Path
import argparse
import json
import shutil
import sys

sys.dont_write_bytecode=True


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-dir',required=True);args=ap.parse_args()
    root=Path(args.run_dir).resolve()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from netCDF4 import Dataset
    from catalog_results import export_comparison
    from gmt_fit_maps import draw_fits
    from psokinv_workflow import BRANCHES, FIT_MODELS, SMOOTHING_RMS_TOLERANCE, select_smoothing
    c = load(root/'case.json')
    samples = load(root/'analysis/sampling.json')
    bayes_result = load(root/'bayesian/result.json')
    selection = load(root/'distributed/selection.json')
    winner = selection['selected_branch']
    summaries, meshes, models = {}, {}, {}
    for branch in BRANCHES:
        uniform = root/'uniform'/branch
        distributed = root/'distributed'/branch
        summaries[branch] = load(uniform/'best_uniform.json')
        meshes[branch] = load(distributed/'mesh.json')
        models[f'uniform_{branch}'] = np.load(uniform/'best_uniform_full_precision.npy')
        with np.load(distributed/'SMEST_selected.npz') as selected:
            faults = selected['disf'].copy()
            faults[:, 7:10] = selected['dismodel'][:, :, 0]
            models[f'distributed_{branch}'] = faults
    tracks = [t['name'] for t in c['tracks']]
    analysis = root/'analysis'
    best = selection['branches'][winner]

    def read(path):
        with Dataset(path) as ds:
            v=ds['z'];x=np.asarray(ds[v.dimensions[1]][:]);y=np.asarray(ds[v.dimensions[0]][:]);z=np.ma.asarray(v[:],dtype=float).filled(np.nan)
        return x,y,z

    def write(path,x,y,z):
        with Dataset(path,'w',format='NETCDF4_CLASSIC') as ds:
            ds.createDimension('lat',len(y));ds.createDimension('lon',len(x))
            vx=ds.createVariable('lon','f8',('lon',));vx[:]=x;vx.units='degrees_east'
            vy=ds.createVariable('lat','f8',('lat',));vy[:]=y;vy.units='degrees_north'
            v=ds.createVariable('z','f8',('lat','lon'),fill_value=np.nan,zlib=True);v[:]=z;v.units='m'

    def metrics(obs,pred):
        residual=obs-pred
        return dict(n=len(obs),rms_m=float(np.sqrt(np.mean(residual**2))),bias_m=float(np.mean(residual)),
            corr=float(np.corrcoef(obs,pred)[0,1]) if np.std(pred)>0 and np.std(obs)>0 else None)

    grid_metrics={};checks=[];factor=-c['wavelength_m']/(4*np.pi)
    for model in FIT_MODELS:
        grid_metrics[model]={}
        for i,t in enumerate(tracks):
            x,y,phase=read(root/'data'/f'{t}.phs.grd')
            sx,sy,simphase=read(root/'forward'/model/f'{t}_SIM.grd')
            if phase.shape!=simphase.shape or not np.allclose(x,sx,rtol=0,atol=1e-10) or not np.allclose(y,sy,rtol=0,atol=1e-10):
                raise ValueError('Forward output grid differs: '+t)
            valid=np.isfinite(phase)
            if not valid.any() or not np.isfinite(simphase[valid]).all():
                raise ValueError('Missing or invalid forward predictions: '+t)
            obs=phase*factor;pred=simphase*factor;residual=obs-pred
            grid_metrics[model][t]=dict(metrics(obs[valid],pred[valid]),native_grid_shape=list(phase.shape),metric_stride=1,background_mode='disabled')
            for name,z in [('total_LOS_m',pred),('residual_LOS_m',residual)]:
                write(root/'forward'/model/f'{t}_{name}.grd',x,y,np.where(valid,z,np.nan))
            _,_,saved_pred=read(root/'forward'/model/f'{t}_total_LOS_m.grd')
            _,_,saved_res=read(root/'forward'/model/f'{t}_residual_LOS_m.grd')
            err=float(np.max(np.abs(obs[valid]-saved_pred[valid]-saved_res[valid])))
            if err>1e-7:raise ValueError('Saved residual identity failed: '+t)
            checks.append(dict(model=model,track=t,valid_pixels=int(valid.sum()),residual_identity_max_error_m=err))

    draw_fits(root, c, models)
    scans = {}
    colorbars = {}
    for branch in BRANCHES:
        jobs = load(root/'distributed'/branch/'smoothing_comparison.json')
        if [job['alpha'] for job in jobs] != c['distributed']['alphas']:
            raise ValueError(f'{branch}: smoothing scan differs from the prepared case')
        best_for_branch = selection['branches'][branch]
        expected = select_smoothing(jobs)
        if any(best_for_branch[key] != expected[key] for key in ('alpha', 'rms_m', 'rms_cutoff_m', 'eligible_alphas')):
            raise ValueError(f'{branch}: recorded alpha violates the branch selection rule')
        scans[branch] = {job['alpha']: job['rms_m']*100 for job in jobs}
        colorbars[branch] = plot_slip(analysis, c, branch, models[f'uniform_{branch}'],
                                      models[f'distributed_{branch}'], meshes[branch], best_for_branch, jobs)
    for suffix in ('fit.png', 'slip.png', 'slip_3d.png'):
        shutil.copy2(analysis/f'distributed_{winner}_{suffix}', analysis/f'distributed_{suffix}')

    sys.path.insert(0, str(root/'runtime/original'))
    import psmest as original
    import psokinv as uniform_program
    for module in (original, uniform_program):
        if not Path(module.__file__).resolve().is_relative_to(root/'runtime/original'):
            raise ValueError('Numerical module loaded from an unexpected path')
    sampled = np.vstack([np.loadtxt(row['path'], ndmin=2) for row in samples['samples']])
    cfg = uniform_program.read_config(str(root/'configs/uniform.cfg'))
    if np.any(cfg['abccof'][:, 1:4] != 0):
        raise ValueError('Background unexpectedly enabled')
    uniform_rms = {}
    warnings = []
    if not bayes_result['diagnostics']['converged']:
        warnings.append('贝叶斯采样未通过预设混合诊断，参数区间供探索。')
    for branch in BRANCHES:
        uniform = models[f'uniform_{branch}']
        green = original.oksargreen(uniform, sampled, c['lambda_pa']/(c['lambda_pa']+c['mu_pa']))
        pred = green[:, 0]*uniform[0, 7] + green[:, 1]*uniform[0, 8]
        rms = float(np.sqrt(np.mean((sampled[:, 2]-pred)**2)))
        if abs(rms-summaries[branch]['rms_m']) > 1e-7:
            raise ValueError(f'{branch}: uniform sampled forward RMS mismatch')
        uniform_rms[branch] = rms
        result = selection['branches'][branch]
        with np.load(root/'distributed'/branch/'SMEST_selected.npz') as saved:
            if not np.array_equal(saved['input'], sampled):
                raise ValueError(f'{branch}: distributed observations changed')
            rms = float(np.sqrt(np.mean((sampled[:, 2]-saved['osim'][:, 0])**2)))
            if rms != result['rms_m']:
                raise ValueError(f'{branch}: distributed RMS mismatch')
        if result['rms_m'] > uniform_rms[branch]*1.05:
            warnings.append(f'{branch} 的分布 RMS 比该分支均匀 RMS 高出 5% 以上。')
        if summaries[branch]['near_bounds']:
            warnings.append(f"{branch} 的几何参数接近搜索边界，见模型参数 JSON。")
    if winner != min(BRANCHES, key=lambda branch: selection['branches'][branch]['rms_m']):
        raise ValueError('Final distributed model does not have the lowest RMS')
    for row in samples['samples']:
        if not row['matches_reference']:
            warnings.append(f"{row['track']} 点数与示例参考不同。")
    qa = dict(passed=True, native_grids=checks, selected_branch=winner,
              sampled_uniform_recomputed_rms_m=uniform_rms,
              distributed_observations_unchanged=True, bayesian_diagnostics_passed=bayes_result['diagnostics']['converged'],
              numerical_modules=dict(psokinv=uniform_program.__file__, psmest=original.__file__),
              warnings=warnings)
    for name, value in [('grid_metrics.json', grid_metrics), ('qa.json', qa),
                        ('slip_colorbars.json', colorbars)]:
        (analysis/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                                   encoding='utf-8')
    comparison = export_comparison(root, c, models, grid_metrics, summaries, meshes, selection, bayes_result)
    labels = {'pso': 'PSO', 'bayes': '贝叶斯 MAP'}
    rows = []
    for branch, label in labels.items():
        result, mesh = selection['branches'][branch], meshes[branch]
        rows.append(f"| {label} | {uniform_rms[branch]*100:.6f} | {mesh['patch_km']:g} × {mesh['patch_km']:g} | "
                    f"{mesh['patches']} | {result['minimum_rms_m']*100:.6f} | "
                    f"{result['rms_cutoff_m']*100:.6f} | {result['alpha']:g} | {result['rms_m']*100:.6f} |")
    branch_rows = '\n'.join(rows)
    alpha_rows = '\n'.join(f'| {alpha:g} | {scans["pso"][alpha]:.6f} | {scans["bayes"][alpha]:.6f} |'
                           for alpha in c['distributed']['alphas'])
    grid_rows = '\n'.join(f"| {track} | {grid_metrics[FIT_MODELS[0]][track]['n']:,} | "
                          + ' | '.join(f"{grid_metrics[model][track]['rms_m']*100:.5f}" for model in FIT_MODELS)
                          + ' |' for track in tracks)
    warning_text = '\n'.join('- '+w for w in warnings) or '通过预设核验。'
    preprocessing = load(root/'preprocessing/manifest.json')
    if preprocessing['mode'] == 'longwave':
        padding = preprocessing['window_padding_km']
        pre = ('先在震中经纬度各 ±0.5° 的窗口内预校正，排除各 ±0.25° 的矩形。'
               '用预校正残差检测形变，合并后的掩膜默认缓冲 1 km 得到绿线。'
               '绿线包围矩形的四边各外扩 1 km 得到黑框。'
               '从输入相位重新做两轮 GMT N6r，均用黑框赋零权重。'
               f'第一轮拟合范围为经纬度各 ±0.5°，第二轮拟合窗口为黑框四边各外扩 {padding:g} km。'
               '两轮趋势均在覆盖第一轮和第二轮拟合窗的网格上扣除。')
    else:
        pre = '形变检测使用已有校正的全幅相位。'
    if preprocessing['crop_bounds'] is not None:
        pre += '降采样和反演采用裁剪后的网格。'
    pre += ('原生 VCM 在外扩窗口内、黑框外的有效像元中取样。'
            '参见[检测图](analysis/deformation_detection.png)、[预处理记录](preprocessing/manifest.json)'
            '和[反演前 LOS](analysis/pre_inversion_los.png)。')
    residual_report = ''
    if preprocessing['mode'] == 'longwave':
        to_cm = c['wavelength_m'] * 100 / (4*np.pi)
        residual_rows = []
        for track in preprocessing['tracks']:
            first = track['longwave_passes'][0]
            shared = track['shared_background_comparison']
            fit_rms = ' → '.join(f"{first[key]*to_cm:.3f}" for key in (
                'background_rms_rad_before', 'background_rms_rad_after'))
            shared_rms = ' → '.join(f"{shared[key]['rms_rad']*to_cm:.3f}"
                                    for key in ('raw', 'pass1', 'pass2'))
            outer = shared.get('outside_second_fit_window')
            outer_std = ' → '.join(f"{outer[key]['std_rad']*to_cm:.3f}"
                                   for key in ('pass1', 'pass2')) if outer else '—'
            residual_rows.append(f"| {track['track']} | {fit_rms} | {shared_rms} | {outer_std} |")
        residual_report = (
            '\n## 长波校正残差\n\n'
            '数值用 LOS cm。每列在固定像元上比较，窗口外统计限于第一轮窗口内、黑框外的有效像元。\n\n'
            '| 轨道 | 第一轮拟合区 RMS：原始 → 第一轮 | 第二轮拟合区 RMS：原始 → 第一轮 → 第二轮 | '
            '第二轮窗口外标准差：第一轮 → 第二轮 |\n'
            '|---|---:|---:|---:|\n' + '\n'.join(residual_rows) + '\n'
        )
    purpose = ('安装自检采用抽稀数据和缩减搜索。' if c.get('case_purpose')=='installation-smoke-test' else '')
    report = f'''# {c['event']} · PSO 与贝叶斯反演

{purpose}

{c['data_preparation']}。{pre}降采样前估计逐轨 VCM。参见[噪声模型](covariance/native_manifest.json)。
{residual_report}

## 滑动分布选取

**最终选用 {labels[winner]} 几何的分布滑动解，α = {best['alpha']:g}，采样 LOS RMS = {best['rms_m']*100:.6f} cm。**
两套几何各自选择网格并扫描 α，使用同一批 {len(sampled):,} 个有效采样点计算未加权 RMS。每套在自身 RMS 最小值的 {SMOOTHING_RMS_TOLERANCE:.1%} 容差内取最大的 α（含上限），再比较两套入选结果的 RMS。

| 几何来源 | 均匀采样 RMS (cm) | 子断层 (km) | 块数 | 最小分布 RMS (cm) | 容差上限 (cm) | 入选 α | 入选分布 RMS (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
{branch_rows}

| α | PSO 几何分布 RMS (cm) | 贝叶斯 MAP 几何分布 RMS (cm) |
|---:|---:|---:|
{alpha_rows}

## 参数对比

{comparison}

## 全网格 LOS 拟合

| 轨道 | 有效节点 | PSO 均匀 RMS (cm) | PSO 分布 RMS (cm) | 贝叶斯均匀 RMS (cm) | 贝叶斯分布 RMS (cm) |
|---|---:|---:|---:|---:|---:|
{grid_rows}

各 LOS 图依次展示观测、模拟和残差，色标为 cm。黑箭头表示飞行方向，红箭头表示地面侧视方向。两套滑动图分别按各自的峰值滑动确定以米为单位的色标，二维和三维图在同一分支内共用该范围。 [滑动色标记录](analysis/slip_colorbars.json)

[PSO 均匀拟合](analysis/uniform_pso_fit.png) · [PSO 分布拟合](analysis/distributed_pso_fit.png) · [PSO 滑动分布](analysis/distributed_pso_slip.png) · [PSO 三维滑动](analysis/distributed_pso_slip_3d.png) · [PSO α 扫描](analysis/smoothing_pso_tradeoff.png)

[贝叶斯均匀拟合](analysis/uniform_bayes_fit.png) · [贝叶斯分布拟合](analysis/distributed_bayes_fit.png) · [贝叶斯滑动分布](analysis/distributed_bayes_slip.png) · [贝叶斯三维滑动](analysis/distributed_bayes_slip_3d.png) · [贝叶斯 α 扫描](analysis/smoothing_bayes_tradeoff.png)

![最终滑动分布](analysis/distributed_slip.png)

## 贝叶斯诊断与核验

PSO 和贝叶斯几何使用同一逐轨 VCM，对 {bayes_result['subset_points']:,} 个观测点加权。PSO 按加权 χ² 选解（{summaries['pso']['weighted_chi2']:.3f}），贝叶斯采用固定协方差的剖面似然（MAP χ² = {bayes_result['weighted_chi2']:.3f}）。两套分布滑动都使用原版 psmest 的逐点同权解。

{warning_text}

[几何后验与诊断](bayesian/SUMMARY.md) · [后验角图](bayesian/corner.png) · [采样轨迹](bayesian/trace.png) · [模型参数](analysis/model_parameters.json) · [选择记录](distributed/selection.json) · [核验](analysis/qa.json)
'''
    (root/'REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps(dict(report=str(root/'REPORT.md'), sample_rms_m=best['rms_m'],
                          warning_count=len(warnings)), ensure_ascii=False))


def plot_slip(analysis, c, branch, unif, f, mesh, best, jobs):
    import numpy as np
    import matplotlib.pyplot as plt

    st=np.deg2rad(f[0,2]);along=(f[:,:2]-unif[0,:2])@np.array([np.sin(st),np.cos(st)]);polygons=[];corners3=[];vectors=[];centers=[]
    for row,pos in zip(f,along):
        half=row[6]/2;top=row[4];bottom=top+row[5]*np.sin(np.deg2rad(row[3]))
        polygons.append([[pos-half,top],[pos+half,top],[pos+half,bottom],[pos-half,bottom]])
        strike,dip=np.deg2rad(row[2:4]);a=np.array([np.sin(strike),np.cos(strike),0.]);d=np.array([np.cos(strike)*np.cos(dip),-np.sin(strike)*np.cos(dip),-np.sin(dip)])
        p=np.array([row[0],row[1],-row[4]])
        corners3.append([p-row[6]/2*a,p+row[6]/2*a,p+row[6]/2*a+row[5]*d,p-row[6]/2*a+row[5]*d]);centers.append(p+row[5]/2*d);vectors.append(row[7]*a-row[8]*d)
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    slips=np.hypot(f[:,7],f[:,8])
    peak = float(slips.max())
    ticks = MaxNLocator(nbins=5).tick_values(0, peak if peak > 0 else .01)
    upper = max(peak, float(ticks[-1]))
    limits = Normalize(vmin=0, vmax=upper)
    color_options = dict(ticks=ticks[ticks >= 0], label='Slip magnitude (m)')
    fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True)
    poly=PolyCollection(polygons,array=slips,cmap='jet',norm=limits,edgecolors='gray',linewidths=.25)
    ax.add_collection(poly);ax.autoscale_view();ax.invert_yaxis()
    ax.set_xlabel('Along strike (km)');ax.set_ylabel('Depth (km)');ax.set_title(f"{c['event']} · {branch.upper()} slip distribution · α={best['alpha']:g}")
    fig.colorbar(poly,ax=ax,**color_options)
    for ext in ['png']:fig.savefig(analysis/f'distributed_{branch}_slip.{ext}',dpi=180)
    plt.close(fig)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(12,9));ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
    # The dip-side view faces the strike line. Orbit left and look down by 30 degrees.
    azimuth = (-float(f[0, 2]) - 30 + 180) % 360 - 180
    elevation = 30
    poly=Poly3DCollection(corners3,cmap='jet',norm=limits,edgecolors='gray',linewidths=.4,zorder=2);poly.set_array(slips);ax.add_collection3d(poly)
    if slips.max()>0:
        vectors=np.asarray(vectors)*(.7*mesh['patch_km']/slips.max())
        centers=np.asarray(centers)
        # Move arrows a fraction toward the viewer so projected patch faces do not cover them.
        angle, tilt = np.deg2rad([azimuth, elevation])
        toward_viewer = np.array([np.cos(tilt)*np.cos(angle), np.cos(tilt)*np.sin(angle), np.sin(tilt)])
        centers = centers + .018*toward_viewer
        ax.quiver(*centers.T,*vectors.T,arrow_length_ratio=.3,color='black',linewidth=.65,zorder=3)
    allcorners=np.asarray(corners3).reshape(-1,3);low=allcorners.min(axis=0);high=allcorners.max(axis=0);span=high-low
    ax.set_xlim(low[0]-2,high[0]+2);ax.set_ylim(low[1]-2,high[1]+2);ax.set_zlim(low[2]-1,0);ax.set_box_aspect([max(span[0]+4,1),max(span[1]+4,1),max(-low[2]+1,1)])
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_xlabel('UTM Easting (km)');ax.set_ylabel('UTM Northing (km)');ax.set_zlabel('Elevation (km)')
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.set_major_locator(MaxNLocator(4))
        fmt=ScalarFormatter(useOffset=False);fmt.set_scientific(False);axis.set_major_formatter(fmt)
    fig.subplots_adjust(left=.02,right=.76,bottom=.16,top=.90)
    ax.set_title(f"{c['event']} · {len(f)} subfaults")
    colorbar_ax = fig.add_axes([.85, .26, .022, .54])
    fig.colorbar(poly, cax=colorbar_ax, **color_options)
    for ext in ['png']:fig.savefig(analysis/f'distributed_{branch}_slip_3d.{ext}',dpi=170,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True);ax.plot([r['roughness'] for r in jobs],[r['rms_m']*1000 for r in jobs],'o-')
    for r in jobs:ax.annotate(str(r['alpha']),(r['roughness'],r['rms_m']*1000))
    if all(r['roughness']>0 for r in jobs):ax.set_xscale('log')
    ax.set_xlabel('Original psmest roughness');ax.set_ylabel('Sample RMS (mm)');ax.grid(alpha=.3);fig.savefig(analysis/f'smoothing_{branch}_tradeoff.png',dpi=170);plt.close(fig)

    return dict(min_m=0.0, max_m=upper, peak_slip_m=peak)


if __name__=='__main__':main()
