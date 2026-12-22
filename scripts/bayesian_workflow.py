#!/usr/bin/env python3
"""Per-track noise covariance and validated profile-posterior extension workflow.

The two collected extension modules and the original forward/BVLS code are
unchanged. This adapter fixes sampler scheduling, whitening/model export and
diagnostics; it does not claim a fully marginalized slip posterior.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode=True
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize
from psokinv_workflow import BAYES_DEFAULT_BURNIN, BAYES_DEFAULT_STEPS


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def modules(root):
    sys.path[:0]=[str(root/'runtime/extensions'),str(root/'runtime/original')]
    import psokinv_bayes as B
    import insar_vcm as V
    import psokinv as U
    import psmest as P
    for module,folder in [(B,'extensions'),(V,'extensions'),(U,'original'),(P,'original')]:
        if not Path(module.__file__).resolve().is_relative_to((root/'runtime'/folder).resolve()):
            raise ValueError('Wrong numerical module location: '+module.__file__)
    return B,V,U,P


def spatial_indices(xy,count):
    """Deterministic farthest-point covering; independent of measured displacement."""
    xy=np.asarray(xy,float)
    if len(xy)<=count:return np.arange(len(xy))
    chosen=[int(np.argmin(np.linalg.norm(xy-np.median(xy,axis=0),axis=1)))]
    dist=np.full(len(xy),np.inf)
    for _ in range(count-1):
        dist=np.minimum(dist,np.sum((xy-xy[chosen[-1]])**2,axis=1))
        dist[chosen]=-1
        chosen.append(int(np.argmax(dist)))
    return np.sort(chosen)


def prediction(P,f,data,alpha):
    g=P.oksargreen(f,data,alpha)
    return g[:,:len(f)]@f[:,7]+g[:,len(f):]@f[:,8]


def noise_pixels(valid, cap, seed):
    """Sample native far-field pixels with both broad coverage and nearby pairs."""
    candidates = np.flatnonzero(valid)
    if len(candidates) <= cap:
        return np.unravel_index(candidates, valid.shape)
    rng = np.random.default_rng(seed)
    anchors = rng.choice(candidates, cap // 2, replace=False)
    rows, cols = np.unravel_index(anchors, valid.shape)
    hops = rng.choice([1, 2, 4, 8, 16, 32], len(anchors)) * rng.choice([-1, 1], len(anchors))
    along_row = rng.integers(0, 2, len(anchors)).astype(bool)
    rr, cc = rows + along_row * hops, cols + ~along_row * hops
    inside = (rr >= 0) & (rr < valid.shape[0]) & (cc >= 0) & (cc < valid.shape[1])
    rr, cc = rr[inside], cc[inside]
    keep = valid[rr, cc]
    selected = np.union1d(anchors, np.ravel_multi_index((rr[keep], cc[keep]), valid.shape))
    pool = np.setdiff1d(rng.choice(candidates, cap, replace=False), selected)
    selected = np.sort(np.concatenate((selected, rng.choice(pool, cap-len(selected), replace=False))))
    return np.unravel_index(selected, valid.shape)


def covariance(root):
    """Fit each native-grid noise model immediately after long-wave correction."""
    _, V, _, _ = modules(root)
    from pdsm import ll2utm, read_nc_grid
    from preprocess_grids import event_location, rectangles
    from pyproj import Geod

    case = read(root/'case.json')
    settings = case.get('bayesian', {})
    pre = case['preprocessing']
    bounds = pre.get('deformation_bounds')
    radius = settings.get('noise_exclusion_radius_km')
    if bounds is None and (pre['mode'] == 'longwave' or radius is None):
        bounds, _ = rectangles(case, pre)
    lon, lat = event_location(case)
    geod = Geod(ellps='WGS84')
    out = root/'covariance'
    out.mkdir(exist_ok=True)
    tracks = []
    for i, track in enumerate(case['tracks']):
        name = track['name']
        phase_path = root/'data'/f'{name}.phs.grd'
        phase, (x, y) = read_nc_grid(phase_path)
        valid = np.isfinite(phase)
        if bounds is not None:
            west, south, east, north = bounds
            valid &= ~((y[:, None] >= south) & (y[:, None] <= north)
                       & (x >= west) & (x <= east))
        if radius is not None:
            # The bounding box limits geodesic distance evaluation to nearby pixels.
            in_y = np.flatnonzero(abs(y-lat) < radius/100)
            in_x = np.flatnonzero(abs(x-lon) < radius/(100*max(np.cos(np.radians(lat)), .01)))
            xx, yy = np.meshgrid(x[in_x], y[in_y])
            _, _, distance = geod.inv(np.full(xx.shape, lon), np.full(yy.shape, lat), xx, yy)
            valid[np.ix_(in_y, in_x)] &= distance >= radius*1000
        total = int(valid.sum())
        if total < 50:
            raise ValueError(f'{name}: fewer than 50 usable native far-field pixels; review the exclusion area')
        seed = settings.get('covariance_seed', 20261208) + i
        rr, cc = noise_pixels(valid, settings.get('max_noise_points_per_track', 1000), seed)
        e, n = ll2utm(x[cc], y[rr], case['utm_zone'])
        los = np.asarray(phase[rr, cc], dtype=float) * (-case['wavelength_m']/(4*np.pi))
        fit = V.estimate_vcm(e/1000, n/1000, los,
                            nbins=settings.get('variogram_bins', 24), max_pairs=200000, seed=seed)
        if not np.isfinite(fit['sill']) or fit['sill'] <= 0 or np.count_nonzero(np.isfinite(fit['g_emp'])) < 3:
            raise ValueError(f'{name}: insufficient far-field variance or occupied variogram bins')
        target = out/f'{name}_native_vcm.npz'
        np.savez_compressed(target, **fit, lon=x[cc], lat=y[rr], row0=rr, col0=cc)
        V.plot_variogram(fit, str(out/f'{name}_variogram'))
        tracks.append(dict(track=name, native_far_field_pixels=total, noise_points=len(rr),
                           phase_sha256=digest(phase_path), native_vcm_sha256=digest(target),
                           correlated_std_m=float(np.sqrt(fit['sigma_s2'])),
                           nugget_std_m=float(np.sqrt(fit['sigma_n2'])),
                           correlation_length_km=float(fit['a']), sill_m2=float(fit['sill'])))
        print('NATIVE_VCM', tracks[-1], flush=True)
    write(out/'native_manifest.json', dict(
        noise_source='corrected native-grid LOS outside deformation mask, before inversion downsampling',
        covariance_model='exponential spatial component plus independent nugget',
        exclusion_bounds=bounds, exclusion_center_lonlat=[lon, lat], exclusion_radius_km=radius,
        tracks=tracks))


def quad_covariance(root, name, indices, data, case, sigma_s2, a, sigma_n2):
    """Propagate native covariance through the exact QUAD block-mean weights."""
    from pdsm import ll2utm, read_nc_grid
    from scipy.spatial.distance import cdist

    phase, (x, y) = read_nc_grid(root/'data'/f'{name}.phs.grd')
    supports = []
    with np.load(root/'inp'/f'{name}_QUAD_blocks.npz') as blocks:
        if len(blocks['size']) != len(data):
            raise ValueError(f'{name}: QUAD support and input lengths differ')
        for i in indices:
            r, c, size = (int(blocks[k][i]) for k in ('row0', 'col0', 'size'))
            block = phase[r:r+size, c:c+size]
            rr, cc = np.where(np.isfinite(block) & (block != 0))
            expected = float(block[rr, cc].mean()) * (-case['wavelength_m']/(4*np.pi))
            if not len(rr) or not np.isclose(expected, data[i, 2], rtol=0, atol=1e-8):
                raise ValueError(f'{name}: could not match native support for QUAD row {i}')
            e, n = ll2utm(x[cc+c], y[rr+r], case['utm_zone'])
            supports.append(np.column_stack((e, n))/1000)
    C = np.empty((len(supports), len(supports)))
    for i, first in enumerate(supports):
        for j, second in enumerate(supports[:i+1]):
            total = 0.0
            batch = max(1, 1_000_000//len(second))
            for k in range(0, len(first), batch):
                distances = cdist(first[k:k+batch], second)
                distances *= -1/a
                np.exp(distances, out=distances)
                total += distances.sum()
            C[i, j] = C[j, i] = sigma_s2 * total/(len(first)*len(second))
        C[i, i] += sigma_n2/len(first)
    # QUAD leaf blocks are disjoint, so independent pixel noise contributes only on the diagonal.
    return C


def bind_vcm(root):
    """Apply the stored native-grid covariance models to the Bayesian observations."""
    _, V, _, _ = modules(root)
    c = read(root/'case.json')
    out = root/'covariance'
    native_path = out/'native_manifest.json'
    native = read(native_path)
    models = {row['track']: row for row in native['tracks']}
    sample = read(root/'analysis/sampling.json')['samples']
    cap = c['bayesian'].get('max_points_per_track', 300)
    manifests, blocks = [], []
    for row in sample:
        name = row['track']
        data = np.loadtxt(row['path'], ndmin=2)
        native_vcm = out/f'{name}_native_vcm.npz'
        model = models[name]
        if (digest(native_vcm) != model['native_vcm_sha256'] or
                digest(root/'data'/f'{name}.phs.grd') != model['phase_sha256']):
            raise ValueError(f'{name}: native VCM or source phase changed after estimation')
        idx = spatial_indices(data[:, :2], cap)
        points = data[idx]
        with np.load(native_vcm) as fit:
            sigma_s2, a, sigma_n2 = (float(fit[k]) for k in ('sigma_s2', 'a', 'sigma_n2'))
        if c['sampling']['algorithm'] == 'QUAD':
            C = quad_covariance(root, name, idx, data, c, sigma_s2, a, sigma_n2)
        else:
            C = V.build_vcm(points[:, 0], points[:, 1], sigma_s2, a, sigma_n2)
        W, jitter = V.whitening(C)
        error = float(np.max(np.abs(W @ (C+jitter*np.eye(len(C))) @ W.T - np.eye(len(C)))))
        if error > 1e-6:
            raise ValueError('Covariance whitening identity failed')
        target = out/f'{name}_vcm.npz'
        np.savez_compressed(target, C=C, W=W, input=points, indices=idx,
                            sigma_s2=sigma_s2, a=a, sigma_n2=sigma_n2, jitter=jitter)
        np.savetxt(out/f'{name}.inp', points, fmt='%.17g')
        blocks.append(W)
        manifests.append(dict(model, full_points=len(data), subset_points=len(idx), jitter_m2=jitter,
                              whitening_identity_max_error=error, input_sha256=digest(row['path']),
                              subset_sha256=digest(out/f'{name}.inp'), vcm_sha256=digest(target)))
    W = block_diag(*blocks)
    np.savez_compressed(out/'joint_vcm.npz', W=W)
    cfg = (root/'configs/uniform.cfg').read_text(encoding='utf-8')
    for row in sample:
        cfg = cfg.replace(row['path'], str(out/f"{row['track']}.inp"))
    (out/'bayesian.cfg').write_text(cfg, encoding='utf-8')
    write(out/'manifest.json', dict(tracks=manifests, cross_track_covariance='zero; independent tracks',
        sampling=c['sampling']['algorithm'], noise_source=native['noise_source'],
        native_manifest_sha256=digest(native_path), points=sum(r['subset_points'] for r in manifests),
        joint_vcm_sha256=digest(out/'joint_vcm.npz'), config_sha256=digest(out/'bayesian.cfg')))


def adapter_class(B,P):
    class ValidatedBayes(B.BayesInversion):
        """Same GLS equations, BLAS whitening and correct batch filtering/export."""
        def set_vcm(self,W):
            W=np.asarray(W,float)
            if W.shape!=(len(self.D),len(self.D)) or not np.isfinite(W).all():
                raise ValueError('Whitening must be finite square and match observation ordering')
            super().set_vcm(W);self.Dw=self.W@self.D

        def _lsq_vobj(self,A3,tf):
            if self.W is None:return super()._lsq_vobj(A3,tf)
            n,md,S=A3.shape
            A=(self.W@A3.reshape(n,-1)).reshape(n,md,S)
            AA=np.einsum('nks,nls->kls',A,A);DD=np.einsum('nms,n->ms',A,self.Dw)
            values=np.full(S,np.inf)
            for s in range(S):
                if not np.isfinite(AA[:,:,s]).all() or np.linalg.matrix_rank(AA[:,:,s])<self.m:continue
                coeff,_,_=P.cgls_bvls(AA[:,:,s],DD[:,s],self.lb,self.ub)
                values[s]=np.linalg.norm(self.Dw-A[:,:,s]@coeff)
            return values

        def log_prob(self,X,sigma):
            X=np.atleast_2d(np.asarray(X,float));out=np.full(len(X),-np.inf)
            good=np.isfinite(X).all(axis=1)&np.isfinite(self.log_prior(X))
            if good.any():
                values=self.obj_batch(X[good])
                out[good]=-.5*values**2/(1 if self.W is not None else sigma**2)
            return out

        def final_gls_model(self,x):
            tf=self.x2fpara(np.asarray(x)[None,:])[0]
            A=self._green_cols(tf[None,:,:])[:,:,0]
            Aw=self.W@A if self.W is not None else A
            D=self.Dw if self.W is not None else self.D
            coeff,_,_=P.cgls_bvls(Aw.T@Aw,Aw.T@D,self.lb,self.ub)
            tf[:,7:10]=0
            tf[:,7]=coeff[:self.nf]*np.cos(np.deg2rad(self.rakecons[:,0]))
            tf[:,8]=coeff[:self.nf]*np.sin(np.deg2rad(self.rakecons[:,0]))
            for j,k in enumerate(self.free):
                tf[k,7]+=coeff[self.nf+j]*np.cos(np.deg2rad(self.rakecons[k,1]))
                tf[k,8]+=coeff[self.nf+j]*np.sin(np.deg2rad(self.rakecons[k,1]))
            return tf,float(np.sum((D-Aw@coeff)**2))
    return ValidatedBayes


def sampler_class(B):
    class SplitEnsemble(B.EnsembleSampler):
        """Update halves against a frozen complementary ensemble (detailed balance)."""
        def _stretch_step(self,X,logp):
            X=X.copy();logp=logp.copy();accepted=0
            halves=np.split(self.rng.permutation(len(X)),2)
            for active,other in [halves,halves[::-1]]:
                partner=self.rng.choice(other,len(active))
                z=((self.a-1)*self.rng.rand(len(active))+1)**2/self.a
                proposed=X[partner]+z[:,None]*(X[active]-X[partner])
                lp=self.log_prob_fn(proposed)
                ok=np.log(self.rng.rand(len(active))) < (self.ndim-1)*np.log(z)+lp-logp[active]
                X[active[ok]]=proposed[ok];logp[active[ok]]=lp[ok];accepted+=int(ok.sum())
            return X,logp,accepted/len(X)
    return SplitEnsemble


def diagnostics(chains):
    """R-hat of independent ensemble means plus within-walker temporal IAT/ESS."""
    # chains: ensembles, steps, walkers, dimensions. Never flatten walkers into time.
    m,n,w,d=chains.shape
    means=chains.mean(axis=2)
    split=np.concatenate([means[:,:n//2],means[:,-n//2:]],axis=0)
    ns=split.shape[1];within=np.var(split,axis=1,ddof=1).mean(axis=0)
    between=ns*np.var(split.mean(axis=1),axis=0,ddof=1)
    rhat=np.sqrt(((ns-1)/ns*within+between/ns)/np.maximum(within,1e-30))
    tau=[]
    for k in range(d):
        series=chains[:,:,:,k].transpose(0,2,1).reshape(-1,n)
        series=series-series.mean(axis=1,keepdims=True)
        fft=np.fft.rfft(series,n=2*n,axis=1)
        ac=np.fft.irfft(fft*np.conj(fft),n=2*n,axis=1)[:,:n]
        variance=ac[:,0]
        if np.any(variance<=0):tau.append(float(n));continue
        ac=(ac/variance[:,None]).mean(axis=0)
        value=1.
        for lag in range(1,n-1,2):
            pair=ac[lag]+ac[lag+1]
            if pair<=0:break
            value+=2*pair
        tau.append(max(1.,value))
    tau=np.array(tau)
    return dict(split_rhat_ensemble_means=rhat.tolist(),integrated_autocorr_steps=tau.tolist(),
        approximate_effective_samples=(m*n*w/tau).tolist(),postburn_steps_per_autocorr=(n/tau).tolist(),
        converged=bool(np.max(rhat)<1.05 and np.min(n/tau)>=50),
        caveat='Ensemble walkers are dependent; ESS is approximate. Multi-mode coverage and fixed covariance uncertainty are not established.')


def sample(root):
    B,V,U,P=modules(root)
    c=read(root/'case.json');b=c['bayesian'];cov=root/'covariance';out=root/'bayesian';out.mkdir(exist_ok=True)
    manifest=read(cov/'manifest.json')
    for record in manifest['tracks']:
        track=record['track']
        if digest(cov/f'{track}.inp')!=record['subset_sha256'] or digest(cov/f'{track}_vcm.npz')!=record['vcm_sha256']:
            raise ValueError('VCM/subset changed after preparation: '+track)
    if digest(cov/'native_manifest.json') != manifest['native_manifest_sha256']:
        raise ValueError('Native VCM manifest changed after binding')
    if digest(cov/'joint_vcm.npz')!=manifest['joint_vcm_sha256'] or digest(cov/'bayesian.cfg')!=manifest['config_sha256']:
        raise ValueError('Joint covariance or Bayesian config changed')
    inv=adapter_class(B,P)(U.read_config(str(cov/'bayesian.cfg')),str(cov),batch=b.get('nwalkers',40))
    expected=np.vstack([np.loadtxt(cov/f'{r["track"]}.inp',ndmin=2) for r in manifest['tracks']])
    if not np.array_equal(inv.input,expected):raise ValueError('Bayesian observation order differs from the VCM order')
    inv.set_vcm(np.load(cov/'joint_vcm.npz')['W'])
    if inv.nf!=1 or inv.dm or np.any(inv.info['mwcoinfo'][:,3]!=0):
        raise ValueError('Bayesian adapter supports one fault, background off, magnitude constraint off')
    base=np.load(root/'uniform/pso/best_uniform_full_precision.npy')
    start=base.ravel(order='F')[inv.index]
    lb,ub=inv.scale.T;span=ub-lb
    def cost(z):return float(inv.obj_batch((lb+np.asarray(z)*span)[None,:])[0]**2)
    z0=(start-lb)/span
    optima=[]
    rng=np.random.RandomState(b.get('map_seed',20261208))
    for i in range(b.get('map_starts',3)):
        initial=z0 if i==0 else np.clip(z0+rng.normal(0,.015,len(z0)),.00001,.99999)
        opt=minimize(cost,initial,method='Nelder-Mead',bounds=[(0,1)]*len(z0),
            options=dict(maxiter=b.get('map_max_iterations',1800),xatol=1e-6,fatol=1e-6))
        optima.append(dict(x=(lb+opt.x*span).tolist(),chi2=float(opt.fun),success=bool(opt.success),message=str(opt.message)))
        write(out/'optimization.json',optima);print('GLS_MAP',i,opt.fun,opt.success,flush=True)
    best=min(optima,key=lambda r:r['chi2']);xmap=np.array(best['x'])
    Sampler=sampler_class(B);nsteps=b.get('nsteps',BAYES_DEFAULT_STEPS);burn=b.get('burnin',BAYES_DEFAULT_BURNIN);walkers=b.get('nwalkers',40)
    chains=[];lnps=[];acceptances=[]
    t0=time.time()
    for seed in b.get('seeds',[20261208,20261209]):
        target=out/f'ensemble_{seed}.npz';checkpoint=out/f'ensemble_{seed}_checkpoint.npz'
        if target.exists():
            loaded=np.load(target);chains.append(loaded['chain']);lnps.append(loaded['lnprob']);acceptances.append(loaded['accept']);continue
        rng=np.random.RandomState(seed)
        sampler=Sampler(lambda X:inv.log_prob(X,1.),len(start),walkers,rng)
        chain=np.zeros((nsteps,walkers,len(start)));lpchain=np.zeros((nsteps,walkers));accept=np.zeros(nsteps)
        if checkpoint.exists():
            loaded=np.load(checkpoint)
            done=int(loaded['done']);chain[:done]=loaded['chain'];lpchain[:done]=loaded['lnprob'];accept[:done]=loaded['accept']
            X=chain[done-1].copy();logp=lpchain[done-1].copy()
            state=json.loads(str(loaded['rng']));rng.set_state((state[0],np.array(state[1],dtype=np.uint32),*state[2:]))
        else:
            done=0;X=xmap+rng.normal(size=(walkers,len(start)))*span*b.get('initial_spread_fraction',.003)
            X=np.clip(X,lb+1e-9*span,ub-1e-9*span);logp=inv.log_prob(X,1.)
        for step in range(done,nsteps):
            X,logp,acc=sampler._stretch_step(X,logp);chain[step]=X;lpchain[step]=logp;accept[step]=acc
            if (step+1)%100==0 or step==done:
                print(f'MCMC seed={seed} step={step+1}/{nsteps} chi2={-2*logp.max():.4f} accept={acc:.3f} elapsed={time.time()-t0:.1f}s',flush=True)
            if (step+1)%250==0 or step+1==nsteps:
                state=list(rng.get_state());state[1]=state[1].tolist()
                np.savez(checkpoint,done=step+1,chain=chain[:step+1],lnprob=lpchain[:step+1],accept=accept[:step+1],rng=json.dumps(state))
            if (step+1)%1000==0 or step+1==nsteps:
                write(out/'progress.json',dict(seed=seed,step=step+1,total=nsteps,elapsed_s=time.time()-t0))
        np.savez_compressed(target,chain=chain,lnprob=lpchain,accept=accept,labels=B.param_labels(inv),burnin=burn)
        checkpoint.unlink();chains.append(chain);lnps.append(lpchain);acceptances.append(accept)
    chains=np.array(chains);lnps=np.array(lnps);post=chains[:,burn:];postlp=lnps[:,burn:]
    flat=post.reshape(-1,len(start));flatlp=postlp.ravel()
    ix=int(np.argmax(flatlp))
    if -2*flatlp[ix]<best['chi2']:xmap=flat[ix]
    f,chi2=inv.final_gls_model(xmap)
    if abs(chi2-inv.obj_one(xmap)**2)>1e-6:raise ValueError('Exported GLS slip differs from profile objective')
    np.save(out/'map_full_precision.npy',f);P.export_simp(f,str(out/'map.simp'),c['utm_zone'])
    full=np.vstack([np.loadtxt(row['path'],ndmin=2) for row in read(root/'analysis/sampling.json')['samples']])
    pred=prediction(P,f,full,inv.alpha);rms=float(np.sqrt(np.mean((full[:,2]-pred)**2)))
    pso_pred=prediction(P,base,inv.input,inv.alpha);pso_chi=float(np.sum((inv.W@(inv.D-pso_pred))**2))
    # Refit the P(S)O geometry with GLS slip for a fair weighted geometry comparison.
    _,pso_geom_chi=inv.final_gls_model(start)
    diag=diagnostics(post)
    diag['acceptance_by_ensemble']=[float(a[burn:].mean()) for a in acceptances]
    values = flat.copy()
    labels = B.param_labels(inv)
    strike = labels.index('strike(deg)')
    strike_reference = None
    if span[strike] >= 360 and np.ptp(values[:, strike]) > 180:
        strike_reference = float(xmap[strike])
        values[:, strike] = strike_reference + (values[:, strike]-strike_reference+180)%360-180
    percentile = np.percentile(values, [2.5, 16, 50, 84, 97.5], axis=0)
    result=dict(method='VCM Gaussian profile likelihood with fixed plug-in covariance and uniform box geometry prior',
        sampler='two-half complementary affine-invariant stretch move; unchanged extension base class',
        subset_points=len(inv.D),full_sample_points=len(full),full_sample_rms_m=rms,weighted_chi2=chi2,
        baseline_pso_same_subset_chi2=pso_chi,baseline_pso_geometry_gls_chi2=pso_geom_chi,
        map_geometry=xmap.tolist(), parameter_labels=labels, strike_quantile_reference_deg=strike_reference,
        parameter_quantiles={label:dict(zip(['p2_5','p16','median','p84','p97_5'],percentile[:,k].tolist())) for k,label in enumerate(B.param_labels(inv))},
        diagnostics=diag,noise_hyperparameters_sampled=False,slip_parameters_sampled=False,
        posterior_scope='Local initialization around weighted MAP; fixed-covariance profile pseudo-posterior, not full slip marginalization',
        distributed_scope='Original unweighted psmest on the full original sample set, conditional on MAP geometry for the Bayesian branch; VCM is not applied to distributed solve',
        source_extensions={name:digest(root/'runtime/extensions'/name) for name in ['insar_vcm.py','psokinv_bayes.py']})
    write(out/'result.json',result);np.savez_compressed(out/'posterior.npz',chain=chains,lnprob=lnps,flat=flat,flat_lnp=flatlp,labels=B.param_labels(inv))
    # Use the collected plotting helper, limiting only plotted points, not statistics.
    B.plot_corner(B.param_labels(inv),flat[::max(1,len(flat)//12000)],str(out/'corner.png'))
    plot_diagnostics(out,chains,lnps,burn,B.param_labels(inv),result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def plot_diagnostics(out,chains,lnps,burn,labels,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(labels),1,figsize=(12,2*len(labels)),sharex=True,layout='constrained')
    for k,ax in enumerate(axes):
        for j,chain in enumerate(chains):ax.plot(chain[:,:,k],alpha=.10,color=['tab:blue','tab:orange','tab:green'][j%3],lw=.4)
        ax.axvline(burn,color='black',ls='--');ax.set_ylabel(labels[k])
    axes[-1].set_xlabel('MCMC step (walkers remain separate)');fig.savefig(out/'trace.png',dpi=120);plt.close(fig)
    table=['|参数|MAP|中位数|2.5%|97.5%|','|---|---:|---:|---:|---:|']
    for k,label in enumerate(labels):
        q=result['parameter_quantiles'][label];table.append(f'|{label}|{result["map_geometry"][k]:.5g}|{q["median"]:.5g}|{q["p2_5"]:.5g}|{q["p97_5"]:.5g}|')
    status='通过预设混合诊断' if result['diagnostics']['converged'] else '未通过预设混合诊断；分位数仅为探索性结果，不能宣称可信区间已收敛'
    (out/'SUMMARY.md').write_text('# VCM + 贝叶斯几何反演\n\n'+status+'。\n\n'+'\n'.join(table)+
        '\n\n采用固定估计协方差的剖面似然，滑动在每个几何下优化而非积分。不同轨道协方差相互独立；密集 VCM 使用覆盖性子集，完整采样点用于 PSO 基线、分布反演及 RMS 核验。分布反演仍为原版全样本无 VCM 条件解。\n',encoding='utf-8')


if __name__=='__main__':
    actions = {'covariance': covariance, 'bind-vcm': bind_vcm, 'sample': sample}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=actions)
    ap.add_argument('--run-dir', required=True, type=Path)
    args = ap.parse_args()
    actions[args.action](args.run_dir.resolve())
