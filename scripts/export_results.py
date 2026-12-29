"""Publish the report, plots, configs, and models from a completed workflow."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from psokinv_workflow import BAYES_DEFAULT_BURNIN, BAYES_DEFAULT_STEPS, BRANCHES, STAGES, read_json, sha, write_json
from preinvert_review import apply_resolved_rake


def export_results(work, destination):
    status = read_json(work/'status.json')
    qa = read_json(work/'analysis/qa.json')
    if status['stage'] != 'complete' or not all(
        status['stages'].get(stage, {}).get('state') == 'complete' for stage in STAGES
    ) or not qa['passed']:
        raise ValueError('Only completed and verified results can be exported')

    case = apply_resolved_rake(work, read_json(work/'case.json'))
    files = ['REPORT.md', 'case.json', 'preparation.json', 'status.json', 'terminal.log',
             'analysis/catalog_comparison.md', 'covariance/geometry.cfg', 'uniform/candidates.json',
             'covariance/manifest.json', 'covariance/native_manifest.json',
             'bayesian/SUMMARY.md', 'bayesian/result.json', 'bayesian/optimization.json',
             'bayesian/progress.json', 'bayesian/corner.png', 'bayesian/trace.png',
             'distributed/selection.json', 'distributed/best_distributed.json',
             'distributed/best_distributed.simp']
    for directory, patterns in {
        'analysis': ('*.json', '*.png'),
        'configs': ('*.cfg', 'downsample_manifest.json'),
        'covariance': ('*_variogram.png',),
        'preprocessing': ('manifest.json',),
    }.items():
        files.extend(path.relative_to(work) for pattern in patterns
                     for path in (work/directory).glob(pattern))
    for branch in BRANCHES:
        for kind in ('uniform', 'distributed'):
            files.extend(f'{kind}/{branch}/best_{kind}.{ext}' for ext in ('json', 'simp'))
        files.extend([f'distributed/{branch}/mesh.json',
                      f'distributed/{branch}/smoothing_comparison.json'])
        files.extend(f'distributed/{branch}/slip_alpha_{alpha:g}.cfg'
                     for alpha in case['distributed']['alphas'])
        files.extend(f'analysis/distributed_{branch}_{plot}.png'
                     for plot in ('fit', 'slip', 'slip_3d'))

    bayes = case['bayesian']
    seeds = bayes.get('seeds', [20261208, 20261209])
    chains = {f'ensemble_{seed}.npz': {
        'sha256': sha(work/f'bayesian/ensemble_{seed}.npz'),
        'shape': [bayes.get('nsteps', BAYES_DEFAULT_STEPS), bayes.get('nwalkers', 40), 7],
        'burnin': bayes.get('burnin', BAYES_DEFAULT_BURNIN),
    } for seed in seeds}
    with TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as temporary:
        staged = Path(temporary)/'results'
        for name in sorted({Path(name) for name in files}):
            target = staged/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work/name, target)
        write_json(staged/'case.json', case)
        write_json(staged/'analysis/reference_provenance.json', {
            'run': str(work),
            'stages': {name: status['stages'][name]['state'] for name in STAGES},
            'report_sha256': sha(staged/'REPORT.md'),
            'selection_sha256': sha(staged/'distributed/selection.json'),
        })
        write_json(staged/'bayesian/ensemble_provenance.json', {
            'run': str(work), 'chains': chains,
            'diagnostics_passed': qa['bayesian_diagnostics_passed'],
        })
        staged.rename(destination)
