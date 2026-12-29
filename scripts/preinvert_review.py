"""Render the inputs to inversion and record the GCMT choice."""
import argparse
import math
from pathlib import Path

from psokinv_workflow import read_json, write_json
from workflow_options import rake_intervals, rake_settings, strike_intervals, strike_settings


def make_review(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    from catalog_results import catalog_match
    from preprocess_grids import event_location, read_grid

    case = read_json(root/'case.json')
    pre = read_json(root/'preprocessing/manifest.json')
    center = event_location(case)
    scale = -100*case['wavelength_m']/(4*np.pi)
    panels = []
    for track in case['tracks']:
        name = track['name']
        x, y, phase, _ = read_grid(root/'data'/f'{name}.phs.grd')
        stride = max(1, math.ceil(max(phase.shape)/1200))
        los = phase[::stride, ::stride]*scale
        dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
        extent = (x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy)
        panels.append((name, extent, los))
    limit = max(.1, max((float(np.nanpercentile(np.abs(los), 98))
                         for _, _, los in panels if np.isfinite(los).any()), default=.1))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8*len(panels), 5.2), squeeze=False, layout='constrained')
    for ax, (name, extent, los) in zip(axes[0], panels):
        image = ax.imshow(los, origin='lower', extent=extent,
                          cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest')
        w, s, e, n = pre['deformation_bounds']
        ax.add_patch(Rectangle((w,s), e-w,n-s, ec='black', ls='--', fill=False, linewidth=.8))
        ax.plot(*center, '*', c='white', mec='black', ms=8)
        ax.set(title=name, xlabel='Longitude (°)', ylabel='Latitude (°)', aspect=1/np.cos(np.deg2rad(center[1])))
        ax.set_xlim(sorted(image.get_extent()[:2]))
        ax.set_ylim(sorted(image.get_extent()[2:]))
    fig.colorbar(image, ax=axes[0], label='Observed LOS (cm)', shrink=.75, extend='both')
    fig.suptitle(f'{case["event"]} · Observed LOS before downsampling')
    fig.savefig(root/'analysis/pre_inversion_los.png', dpi=165)
    plt.close(fig)

    reference = case.get('rake_reference', {})
    mode = reference.get('mode', 'fixed')
    result = dict(mode=mode, planes=[])
    catalogs = {name: catalog_match(root, name, case, case.get('catalogs', {}))
                for name in ('gcmt', 'usgs')}
    write_json(root/'analysis/catalog_matches.json', catalogs)
    if mode == 'gcmt':
        match = catalogs['gcmt']
        result.update(catalog=match, planes=match.get('parameters', {}).get('nodal_planes', []),
                      requested_plane=reference.get('nodal_plane'))
    write_json(root/'analysis/rake_reference.json', result)
    print(review_text(root, result), flush=True)


def usable_planes(review):
    return {i: plane for i, plane in enumerate(review['planes'], 1)
            if all(isinstance(plane.get(field), (int, float)) and math.isfinite(plane[field])
                   for field in ('strike_deg', 'dip_deg', 'rake_deg'))}


def show_los_window(path):
    try:
        import tkinter as tk
        from PIL import Image, ImageTk

        window = tk.Tk()
        window.title('Pre-inversion LOS')
        with Image.open(path) as image:
            image.thumbnail((int(window.winfo_screenwidth() * 0.92),
                             int(window.winfo_screenheight() * 0.85)), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image, master=window)
        tk.Label(window, image=photo).pack(fill='both', expand=True)
        window.bind('<Escape>', lambda event: window.destroy())
        window.mainloop()
    except (ImportError, OSError) as exc:
        print(f'Could not open the LOS window ({exc}). Open {path}.', flush=True)
    except tk.TclError as exc:
        print(f'Could not open the LOS window ({exc}). Open {path}.', flush=True)


def review_text(root, review):
    lines = [f'Pre-inversion LOS: {root/"analysis/pre_inversion_los.png"}',
             f'Deformation detection: {root/"analysis/deformation_detection.png"}']
    planes = usable_planes(review)
    if planes:
        lines.append(f'GCMT {review["catalog"]["event_id"]}')
        lines.extend(f'  NP{i}  strike {p["strike_deg"]:g}°, dip {p["dip_deg"]:g}°, rake {p["rake_deg"]:g}°'
                     for i, p in planes.items())
        lines.append('A listed plane sets circular ±60° ranges for strike and rake.')
        lines.append('Enter None for full strike [0°, 360°] and rake [-180°, 180°] ranges.')
    elif review['mode'] == 'gcmt':
        lines.append('GCMT planes unavailable. Using full strike [0°, 360°] and rake [-180°, 180°] ranges.')
    return '\n'.join(lines)


def plane_settings(review, selected):
    planes = usable_planes(review)
    if selected in planes:
        center, interval = rake_settings(planes[selected]['rake_deg'])
        strike = strike_settings(planes[selected]['strike_deg'])
        source = f'GCMT {review["catalog"]["event_id"]} NP{selected}'
    elif selected == 'none' or not planes:
        center, interval = rake_settings()
        strike = strike_settings()
        source = 'User selected None' if selected == 'none' else 'GCMT unavailable'
        selected = 'none' if selected == 'none' else None
    else:
        raise ValueError('Choose a GCMT nodal plane or None after reviewing analysis/pre_inversion_los.png')
    return dict(nodal_plane=selected, rake_initial_deg=center, rake_basis_deg=interval,
                rake_intervals_deg=rake_intervals(interval),
                strike=strike, strike_intervals_deg=strike_intervals(strike), source=source)


def resolved_rake(root):
    review = read_json(root/'analysis/rake_reference.json')
    if review['mode'] == 'fixed':
        return None
    selection = root/'analysis/rake_selection.json'
    selected = read_json(selection)['nodal_plane'] if selection.is_file() else review.get('requested_plane')
    return plane_settings(review, selected)


def choose_rake(root, nodal_plane):
    path = root/'analysis/rake_selection.json'
    review = read_json(root/'analysis/rake_reference.json')
    if review['mode'] != 'gcmt':
        raise ValueError('This case specifies a fixed rake reference')
    planes = usable_planes(review)
    if nodal_plane not in planes and nodal_plane != 'none':
        raise ValueError('Choose a listed GCMT nodal plane or None')
    if path.exists() and read_json(path)['nodal_plane'] != nodal_plane:
        raise ValueError('This run already has a different rake selection; start a new run')
    settings = plane_settings(review, nodal_plane)
    write_json(path, settings)
    for angle in ('strike', 'rake'):
        intervals = ' and '.join(f'[{lo:g}°, {hi:g}°]' for lo, hi in settings[f'{angle}_intervals_deg'])
        print(f'{angle.capitalize()} search: {intervals}', flush=True)


def apply_plane_settings(case, settings):
    uniform = case['uniform']
    uniform.update({key: settings[key] for key in ('rake_initial_deg', 'rake_basis_deg')})
    uniform.setdefault('geometry', {})['strike'] = settings['strike']
    selected = settings['nodal_plane']
    if selected is not None:
        case['rake_reference']['nodal_plane'] = selected
    sources = case.setdefault('parameter_sources', {})
    source = settings['source']
    sources['uniform.rake_basis_deg'] = (
        f'{source}, ±60° on the −180–180° circle' if selected in (1, 2) else f'{source}, full rake range')
    sources['uniform.geometry.strike'] = (
        f'{source}, ±60° on the 0–360° circle' if selected in (1, 2) else f'{source}, full strike range')


def apply_resolved_rake(root, case):
    settings = resolved_rake(root)
    if settings is not None:
        apply_plane_settings(case, settings)
    return case


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--show-los', action='store_true', help='Open the saved LOS plot in a window')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.show_los:
        show_los_window(root/'analysis/pre_inversion_los.png')
    else:
        make_review(root)
