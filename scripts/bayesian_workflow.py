#!/usr/bin/env python3
"""Per-track noise covariance and validated profile-posterior extension workflow.

The geometry branches share covariance whitening and the same profile slip
solve. The Bayesian branch also adds complementary-ensemble sampling and
diagnostics for the profile posterior.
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
from workflow_options import strike_search_angle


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
    from preprocess_grids import box_mask

    case = read(root/'case.json')
    settings = case.get('bayesian', {})
    pre = read(root/'preprocessing/manifest.json')
    bounds = pre['covariance_sampling_bounds']
    exclusion = pre['covariance_exclusion_bounds']
    phase_sources = {t['track']: t['covariance_phase'] for t in pre['tracks']}
    out = root/'covariance'
    out.mkdir(exist_ok=True)
    tracks = []
    for i, track in enumerate(case['tracks']):
        name = track['name']
        phase_path = root/phase_sources[name]
        phase, (x, y) = read_nc_grid(phase_path)
        valid = np.isfinite(phase) & box_mask(x, y, bounds) & ~box_mask(x, y, exclusion)
        total = int(valid.sum())
        if total < 50:
            raise ValueError(f'{name}: fewer than 50 usable native VCM pixels inside the sampling box '
                             'and outside the detected deformation box')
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
        tracks.append(dict(track=name, phase_source=phase_sources[name], native_far_field_pixels=total, noise_points=len(rr),
                           phase_sha256=digest(phase_path), native_vcm_sha256=digest(target),
                           correlated_std_m=float(np.sqrt(fit['sigma_s2'])),
                           nugget_std_m=float(np.sqrt(fit['sigma_n2'])),
                           correlation_length_km=float(fit['a']), sill_m2=float(fit['sill'])))
        print('NATIVE_VCM', tracks[-1], flush=True)
    write(out/'native_manifest.json', dict(
        noise_source='corrected native-grid LOS inside the expanded window and outside the detected deformation box',
        covariance_model='exponential spatial component plus independent nugget',
        sampling_bounds=bounds, exclusion_bounds=exclusion,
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
    """Bind both geometry branches to one ordered, spatially selected VCM subset."""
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
                digest(root/model['phase_source']) != model['phase_sha256']):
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
    (out/'geometry.cfg').write_text(cfg, encoding='utf-8')
    write(out/'manifest.json', dict(tracks=manifests, cross_track_covariance='zero; independent tracks',
        sampling=c['sampling']['algorithm'], noise_source=native['noise_source'],
        native_manifest_sha256=digest(native_path), points=sum(r['subset_points'] for r in manifests),
        joint_vcm_sha256=digest(out/'joint_vcm.npz'), config_sha256=digest(out/'geometry.cfg')))


def bounded_slip_batch(designs, observations, lower, upper):
    """Solve box-constrained least squares for a batch of two-column designs."""
    coefficients = np.full((len(designs), 2), np.nan)
    residual_norms = np.full(len(designs), np.inf)
    indices = np.flatnonzero(np.isfinite(designs).all(axis=(1, 2)))
    if not indices.size:
        return coefficients, residual_norms

    # QR reduces each fit to two rows while preserving the constrained minimum.
    orthogonal, triangular = np.linalg.qr(designs[indices], mode='reduced')
    full_rank = np.linalg.matrix_rank(triangular) == 2
    if not full_rank.any():
        return coefficients, residual_norms
    indices = indices[full_rank]
    triangular = triangular[full_rank]
    projected = orthogonal[full_rank].swapaxes(1, 2) @ observations
    solution = np.linalg.solve(triangular, projected[..., None])[..., 0]

    outside = np.any((solution < lower) | (solution > upper), axis=1)
    if outside.any():
        design = triangular[outside]
        data = projected[outside]
        edges = np.empty((len(design), 4, 2))
        for fixed_column in range(2):
            free_column = 1 - fixed_column
            free_vector = design[:, :, free_column]
            free_norm_sq = np.einsum('ni,ni->n', free_vector, free_vector)
            for side, limit in enumerate((lower, upper)):
                edge = edges[:, 2 * fixed_column + side, :]
                edge[:, fixed_column] = limit[fixed_column]
                remaining = data - design[:, :, fixed_column] * limit[fixed_column]
                free = np.einsum('ni,ni->n', free_vector, remaining) / free_norm_sq
                edge[:, free_column] = np.clip(free, lower[free_column], upper[free_column])
        # Clipping the free coefficient includes the corners of the box.
        errors = np.linalg.norm(edges @ design.swapaxes(1, 2) - data[:, None, :], axis=2)
        solution[outside] = edges[np.arange(len(edges)), errors.argmin(axis=1)]

    coefficients[indices] = solution
    predicted = (designs[indices] @ solution[..., None])[..., 0]
    residual_norms[indices] = np.linalg.norm(predicted - observations, axis=1)
    return coefficients, residual_norms


def adapter_class(B,P):
    class WeightedGeometry(B.BayesInversion):
        """Same GLS equations, BLAS whitening and correct batch filtering/export."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.nf == 1 and np.array_equal(self.rakecons[0], [-180, 180]):
                # ±180° are the same Green column. Signed strike/dip slip spans all rakes.
                self.rakecons[0] = [0, 90]
                self.lb[:2] = -self.ub[:2]

        def set_vcm(self,W):
            W=np.asarray(W,float)
            if W.shape!=(len(self.D),len(self.D)) or not np.isfinite(W).all():
                raise ValueError('Whitening must be finite square and match observation ordering')
            super().set_vcm(W);self.Dw=self.W@self.D

        def x2fpara(self, X):
            faults = super().x2fpara(X)
            faults[..., 2] %= 360
            return faults

        def solve_weighted_slip(self, greens):
            observations, _, _ = greens.shape
            whitened = (self.W @ greens.reshape(observations, -1)).reshape(greens.shape)
            return bounded_slip_batch(whitened.transpose(2, 0, 1), self.Dw, self.lb, self.ub)

        def _lsq_vobj(self, A3, tf):
            if self.W is None:
                return super()._lsq_vobj(A3, tf)
            _, residual_norms = self.solve_weighted_slip(A3)
            return residual_norms

        def log_prob(self,X,sigma):
            X=np.atleast_2d(np.asarray(X,float));out=np.full(len(X),-np.inf)
            good=np.isfinite(X).all(axis=1)&np.isfinite(self.log_prior(X))
            if good.any():
                values=self.obj_batch(X[good])
                out[good]=-.5*values**2/(1 if self.W is not None else sigma**2)
            return out

        def final_gls_model(self,x):
            tf=self.x2fpara(np.asarray(x)[None,:])[0]
            greens = self._green_cols(tf[None, :, :])
            if self.W is None:
                design = greens[:, :, 0]
                coeff, _, _ = P.cgls_bvls(design.T @ design, design.T @ self.D, self.lb, self.ub)
                residual_norm = np.linalg.norm(design @ coeff - self.D)
            else:
                coefficients, residual_norms = self.solve_weighted_slip(greens)
                coeff, residual_norm = coefficients[0], residual_norms[0]
                if not np.isfinite(residual_norm):
                    raise ValueError('Cannot export a geometry with a degenerate slip fit')
            tf[:,7:10]=0
            tf[:,7]=coeff[:self.nf]*np.cos(np.deg2rad(self.rakecons[:,0]))
            tf[:,8]=coeff[:self.nf]*np.sin(np.deg2rad(self.rakecons[:,0]))
            for j,k in enumerate(self.free):
                tf[k,7]+=coeff[self.nf+j]*np.cos(np.deg2rad(self.rakecons[k,1]))
                tf[k,8]+=coeff[self.nf+j]*np.sin(np.deg2rad(self.rakecons[k,1]))
            return tf, float(residual_norm**2)

        def final_model(self, x):
            """Return the GLS slip model and unweighted RMS on the VCM subset."""
            tf, chi2 = self.final_gls_model(x)
            if not np.isclose(chi2, self.obj_one(x)**2, rtol=1e-10, atol=1e-6):
                raise ValueError('Exported GLS slip differs from profile objective')
            rms = float(np.sqrt(np.mean((self.D-prediction(P, tf, self.input, self.alpha))**2)))
            return tf, np.zeros(0), rms, rms

    return WeightedGeometry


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


def load_geometry_problem(root, B, U, P, batch, config):
    cov = root/'covariance'
    manifest=read(cov/'manifest.json')
    for record in manifest['tracks']:
        track=record['track']
        if digest(cov/f'{track}.inp')!=record['subset_sha256'] or digest(cov/f'{track}_vcm.npz')!=record['vcm_sha256']:
            raise ValueError('VCM/subset changed after preparation: '+track)
    if digest(cov/'native_manifest.json') != manifest['native_manifest_sha256']:
        raise ValueError('Native VCM manifest changed after binding')
    if digest(cov/'joint_vcm.npz')!=manifest['joint_vcm_sha256'] or digest(config)!=manifest['config_sha256']:
        raise ValueError('Joint covariance or weighted geometry config changed')
    inv=adapter_class(B,P)(U.read_config(str(config)),str(config.parent),batch=batch)
    expected=np.vstack([np.loadtxt(cov/f'{r["track"]}.inp',ndmin=2) for r in manifest['tracks']])
    if not np.array_equal(inv.input,expected):raise ValueError('Geometry observation order differs from the VCM order')
    with np.load(cov/'joint_vcm.npz') as joint:
        inv.set_vcm(joint['W'])
    if inv.nf != 1 or inv.m != 2 or inv.dm or np.any(inv.info['mwcoinfo'][:, 3] != 0):
        raise ValueError('Weighted geometry requires one fault, two slip coefficients, and no background or magnitude constraint')
    return inv


def pso(root, search_dir, seed, batch):
    B, _, U, P = modules(root)
    config = search_dir/'geometry.cfg'
    inv = load_geometry_problem(root, B, U, P, batch, config)
    return U.run(str(config), seed=seed, batch=batch, outdir=str(search_dir/'result'),
                 moddir=str(search_dir/'mod'), inversion=inv)


def sample(root):
    B,V,U,P=modules(root)
    c=read(root/'case.json');b=c['bayesian'];out=root/'bayesian';out.mkdir(exist_ok=True)
    inv = load_geometry_problem(root, B, U, P, b.get('nwalkers', 40), root/'covariance/geometry.cfg')
    base=np.load(root/'uniform/pso/best_uniform_full_precision.npy')
    start=base.ravel(order='F')[inv.index]
    lb,ub=inv.scale.T;span=ub-lb
    labels = B.param_labels(inv)
    strike = labels.index('strike(deg)')
    start[strike] = strike_search_angle(start[strike], lb[strike], ub[strike])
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
    # Verify that both branches profile the same slip objective at the PSO geometry.
    _,pso_geom_chi=inv.final_gls_model(start)
    pso_summary=read(root/'uniform/pso/best_uniform.json')
    if not np.allclose([pso_chi, pso_geom_chi], pso_summary['weighted_chi2'], rtol=1e-9, atol=1e-6):
        raise ValueError('PSO slip or weighted objective differs from the shared GLS calculation')
    diag=diagnostics(post)
    diag['acceptance_by_ensemble']=[float(a[burn:].mean()) for a in acceptances]
    values = flat.copy()
    strike_reference = None
    if ub[strike] > 360 or (span[strike] >= 360 and np.ptp(values[:, strike]) > 180):
        strike_reference = float(xmap[strike])
        values[:, strike] = strike_reference + (values[:, strike]-strike_reference+180)%360-180
        values[:, strike] -= strike_reference - strike_reference % 360
    displayed_map = xmap.copy()
    displayed_map[strike] %= 360
    percentile = np.percentile(values, [2.5, 16, 50, 84, 97.5], axis=0)
    result=dict(method='VCM Gaussian profile likelihood with fixed plug-in covariance and uniform box geometry prior',
        sampler='two-half complementary affine-invariant stretch move; unchanged extension base class',
        subset_points=len(inv.D),full_sample_points=len(full),full_sample_rms_m=rms,weighted_chi2=chi2,
        baseline_pso_same_subset_chi2=pso_chi,baseline_pso_geometry_gls_chi2=pso_geom_chi,
        map_geometry=displayed_map.tolist(), parameter_labels=labels,
        strike_quantile_reference_deg=None if strike_reference is None else strike_reference % 360,
        parameter_quantiles={label:dict(zip(['p2_5','p16','median','p84','p97_5'],percentile[:,k].tolist())) for k,label in enumerate(B.param_labels(inv))},
        diagnostics=diag,noise_hyperparameters_sampled=False,slip_parameters_sampled=False,
        posterior_scope='Local initialization around weighted MAP; fixed-covariance profile pseudo-posterior, not full slip marginalization',
        distributed_scope='Original unweighted psmest on the full original sample set, conditional on MAP geometry for the Bayesian branch; VCM is not applied to distributed solve',
        source_extensions={name:digest(root/'runtime/extensions'/name) for name in ['insar_vcm.py','psokinv_bayes.py']})
    write(out/'result.json',result);np.savez_compressed(out/'posterior.npz',chain=chains,lnprob=lnps,flat=flat,flat_lnp=flatlp,labels=B.param_labels(inv))
    # Use the collected plotting helper, limiting only plotted points, not statistics.
    B.plot_corner(labels,values[::max(1,len(values)//12000)],str(out/'corner.png'))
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
        '\n\n采用固定估计协方差的剖面似然，每组几何下优化均匀滑动。PSO 与贝叶斯使用相同的逐轨独立 VCM 和空间覆盖子集。分布滑动与 RMS 核验使用全部采样点，分布滑动逐点同权。\n',encoding='utf-8')


if __name__=='__main__':
    actions = {'covariance': covariance, 'bind-vcm': bind_vcm, 'sample': sample}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=(*actions, 'pso'))
    ap.add_argument('--run-dir', required=True, type=Path)
    ap.add_argument('--search-dir', type=Path)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--batch', type=int)
    args = ap.parse_args()
    if args.action == 'pso':
        if args.search_dir is None or args.seed is None or args.batch is None:
            ap.error('pso requires --search-dir, --seed and --batch')
        sys.exit(pso(args.run_dir.resolve(), args.search_dir.resolve(), args.seed, args.batch))
    actions[args.action](args.run_dir.resolve())
