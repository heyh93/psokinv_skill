#!/usr/bin/env python3
"""Detect a candidate coseismic footprint in aligned phase/coherence pairs.

Detection uses a common geographic grid with locally scaled kilometre axes.
Only the output rectangle is applied to the original phase and coherence grids.
"""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from netCDF4 import Dataset
import numpy as np
from pyproj import Geod
from rasterio.features import shapes
from rasterio.transform import from_origin
from scipy import ndimage as ndi


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                    encoding="utf-8")


@contextmanager
def grid(path):
    with Dataset(path) as ds:
        rasters = [value for value in ds.variables.values() if value.ndim == 2]
        if len(rasters) != 1:
            raise ValueError(f"Expected exactly one 2-D raster in {path}")
        values = rasters[0]
        y, x = (np.asarray(ds[k][:], dtype=float) for k in values.dimensions)
        for axis in (x, y):
            steps = np.diff(axis)
            if len(steps) == 0 or steps[0] == 0 or not np.allclose(steps, steps[0], rtol=1e-6):
                raise ValueError(f"Expected regular geographic axes in {path}")
        if np.any(abs(y) > 90) or np.any(abs(x) > 180):
            raise ValueError(f"Expected longitude and latitude in degrees in {path}")
        yield x, y, values, int(getattr(ds, "node_offset", getattr(values, "node_offset", 0)))


def grid_info(path):
    with grid(path) as (x, y, _, _):
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def fingerprint(path):
    stat = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "resolved": str(path.resolve()), "sha256": digest,
            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def headers(path):
    return dict(line.split(None, 1) for line in path.read_text(encoding="utf-8-sig").splitlines()
                if len(line.split(None, 1)) == 2)


def coarse_axes(bounds, center, step_km):
    geod = Geod(ellps="WGS84")
    lon, lat = center
    km_x = geod.inv(lon - 0.5, lat, lon + 0.5, lat)[2] / 1000
    km_y = geod.inv(lon, lat - 0.5, lon, lat + 0.5)[2] / 1000
    west, south, east, north = np.array(bounds)
    x_step, y_step = step_km / km_x, step_km / km_y
    x = lon + x_step * np.arange(np.floor((west-lon)/x_step), np.ceil((east-lon)/x_step) + 1)
    y = lat + y_step * np.arange(np.floor((south-lat)/y_step), np.ceil((north-lat)/y_step) + 1)
    return x, y, km_x, km_y


def coarse_los(track, x, y, coherence_min, min_fraction):
    """Aggregate original pixels without crossing masked gaps by interpolation."""
    coherence = grid(track["coherence"]) if track.get("coherence") else nullcontext()
    with grid(track["phase"]) as (px, py, phase, _), coherence as source:
        cx, cy, coh, _ = source if source is not None else (px, py, None, None)
        reverse_coherence_x = np.sign(cx[1]-cx[0]) != np.sign(px[1]-px[0])
        reverse_coherence_y = np.sign(cy[1]-cy[0]) != np.sign(py[1]-py[0])
        if not (px.shape == cx.shape and py.shape == cy.shape
                and np.allclose(px, cx[::-1] if reverse_coherence_x else cx, rtol=0, atol=1e-8)
                and np.allclose(py, cy[::-1] if reverse_coherence_y else cy, rtol=0, atol=1e-8)):
            raise ValueError(f"{track['name']}: phase and coherence pixel coordinates differ")
        dx, dy = x[1]-x[0], y[1]-y[0]
        cols = np.floor((px-x[0])/dx + 0.5).astype(int)
        rows = np.floor((py-y[0])/dy + 0.5).astype(int)
        if cols.min() < 0 or cols.max() >= len(x) or rows.min() < 0 or rows.max() >= len(y):
            raise ValueError("Detection grid does not enclose the native grids")
        total = np.zeros(len(x)*len(y))
        count = np.zeros_like(total)
        for lo in range(0, len(py), 256):
            hi = min(len(py), lo+256)
            z = np.ma.asarray(phase[lo:hi, :], dtype=np.float32).filled(np.nan)
            good = np.isfinite(z)
            if coh is not None:
                selection = slice(len(py)-hi, len(py)-lo) if reverse_coherence_y else slice(lo, hi)
                c = np.ma.asarray(coh[selection, :], dtype=np.float32).filled(np.nan)
                if reverse_coherence_y:
                    c = c[::-1]
                if reverse_coherence_x:
                    c = c[:, ::-1]
                good &= np.isfinite(c) & (c >= coherence_min)
            cell_ids = (len(x)*rows[lo:hi, None] + cols)[good]
            count += np.bincount(cell_ids, minlength=len(count))
            total += np.bincount(cell_ids, weights=z[good], minlength=len(count))
        n_per_cell = dx*dy / abs((px[1]-px[0])*(py[1]-py[0]))
    enough = count >= np.ceil(n_per_cell * min_fraction)
    los = np.full(count.shape, np.nan)
    scale = -100*track["wavelength_m"]/(4*np.pi)
    los[enough] = scale * total[enough] / count[enough]
    return los.reshape(len(y), len(x)), count.reshape(len(y), len(x))


def multiscale(los, distance_km, config):
    valid = np.isfinite(los)
    numerator = np.where(valid, los, 0.0)
    support = valid.astype(float)
    stats, responses = [], []
    for scale in config["scales_km"]:
        sig = scale/config["cell_km"]
        weight1 = ndi.gaussian_filter(support, sig, mode="constant")
        weight2 = ndi.gaussian_filter(support, sig*1.6, mode="constant")
        usable = valid & (weight1 >= 0.7) & (weight2 >= 0.7)
        first = ndi.gaussian_filter(numerator, sig, mode="constant")
        second = ndi.gaussian_filter(numerator, sig*1.6, mode="constant")
        band = np.full(los.shape, np.nan)
        band[usable] = first[usable]/weight1[usable] - second[usable]/weight2[usable]
        background = band[usable & (distance_km >= config["far_field_start_km"])]
        if len(background) < 200:
            continue
        center = np.median(background)
        noise = 1.4826*np.median(np.abs(background-center))
        if not np.isfinite(noise) or noise <= 1e-8:
            continue
        response = (band-center)/noise
        responses.append(response)
        stats.append({"scale_km": scale, "background_cells": len(background),
                      "background_median_cm": float(center), "background_mad_sigma_cm": float(noise)})
    if not responses:
        raise ValueError("Insufficient valid far-field pixels to calibrate any scale")
    return responses, stats


def component_mask(mask, min_cells, required=None):
    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(labels.ravel(), minlength=count+1) >= min_cells
    if required is not None:
        keep &= np.bincount(labels[required], minlength=count+1) > 0
    keep[0] = False
    return keep[labels]


def buffer_mask(mask, pixels):
    if not mask.any():
        return mask.copy()
    return ndi.distance_transform_edt(~mask) <= pixels


def disk(pixels):
    span = np.arange(-int(np.ceil(pixels)), int(np.ceil(pixels))+1)
    return np.hypot(span[:, None], span) <= pixels


def detect(bands, distance_km, config, seed_sigma):
    step = config["cell_km"]
    min_seed = int(np.ceil(config["min_seed_km2"]/step**2))
    min_region = int(np.ceil(config["min_region_km2"]/step**2))
    near = distance_km <= config["search_radius_km"]
    per_track = {}
    for track, responses in bands.items():
        result = np.zeros(near.shape, dtype=bool)
        for response in responses:
            for sign in (-1, 1):
                score = response * sign
                seed = component_mask((score >= seed_sigma) & near, min_seed)
                region = (score >= config["grow_sigma"]) & near
                result |= component_mask(region, min_region, seed)
        per_track[track] = result
    tolerant = np.stack([buffer_mask(mask, config["track_tolerance_km"]/step)
                        for mask in per_track.values()]).sum(axis=0)
    observed_candidate = np.logical_or.reduce(list(per_track.values()))
    shared = (tolerant >= config["required_tracks"]) & observed_candidate
    closed = ndi.binary_closing(shared, structure=disk(config["close_gap_km"]/step)) | shared
    all_shared = component_mask(closed, min_region)
    event_neighborhood = distance_km <= config["association_radius_km"]
    shared = component_mask(all_shared, min_region, event_neighborhood)
    # Keep nearby single-track flanks only where the observed candidates connect
    # to a region that has independent viewing support.
    nearby = buffer_mask(shared, config["flank_distance_km"]/step)
    footprint = shared | component_mask(nearby & observed_candidate, min_region, shared)
    exclusion = footprint.copy()
    if config.get("include_nearby_components_in_mask", False):
        # Preserve entire single-track components near the joint detection for
        # background exclusion, while keeping the detected footprint separate.
        for candidate in per_track.values():
            exclusion |= component_mask(candidate, min_region, nearby)
    mask = buffer_mask(exclusion, config["mask_buffer_km"]/step)
    return per_track, shared, footprint, mask, all_shared


def limits(mask, x, y, pad_x=0.0, pad_y=0.0):
    if not mask.any():
        return None
    rr, cc = np.where(mask)
    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    return [float(x[cc.min()]-dx-pad_x), float(y[rr.min()]-dy-pad_y),
            float(x[cc.max()]+dx+pad_x), float(y[rr.max()]+dy+pad_y)]


def rectangle_mask(bounds, x, y):
    west, south, east, north = bounds
    return ((x >= west) & (x <= east))[None, :] & ((y >= south) & (y <= north))[:, None]


def feature_collection(mask, x, y, label):
    dx, dy = x[1]-x[0], y[1]-y[0]
    transform = from_origin(x[0]-dx/2, y[-1]+dy/2, dx, dy)
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"label": label}, "geometry": geom}
        for geom, _ in shapes(mask[::-1].astype("uint8"), mask=mask[::-1], transform=transform)
    ]}


def crop_feature(bounds):
    features = []
    if bounds:
        west, south, east, north = bounds
        coordinates = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        features.append({"type": "Feature", "properties": {"label": "primary crop"},
                         "geometry": {"type": "Polygon", "coordinates": [coordinates]}})
    return {"type": "FeatureCollection", "features": features}


def slice_axis(axis, lower, upper):
    indices = np.flatnonzero((axis >= lower-1e-10) & (axis <= upper+1e-10))
    if not len(indices):
        raise ValueError(f"Requested crop ({lower}, {upper}) misses the native grid")
    return slice(int(indices[0]), int(indices[-1])+1)


def masked_values(var, yslice, xslice):
    return np.ma.asarray(var[yslice, xslice], dtype=np.float32).filled(np.nan)


def export_crop(source, target, bounds, units):
    west, south, east, north = bounds
    with grid(source) as (x, y, native, registration):
        rows, cols = slice_axis(y, south, north), slice_axis(x, west, east)
        xx, yy = x[cols], y[rows]
        if min(len(xx), len(yy)) < 2:
            raise ValueError(f"Crop too small for {source}")
        arr = masked_values(native, rows, cols)
    with Dataset(target, "w") as ds:
        ds.node_offset = registration
        ds.createDimension("lon", len(xx))
        ds.createDimension("lat", len(yy))
        lon = ds.createVariable("lon", "f8", ("lon",))
        lat = ds.createVariable("lat", "f8", ("lat",))
        lon.units, lat.units = "degrees_east", "degrees_north"
        lon[:], lat[:] = xx, yy
        z = ds.createVariable("z", "f4", ("lat", "lon"), zlib=True, complevel=3,
                              fill_value=np.float32(np.nan))
        z.units = units
        z[:] = arr
    with grid(target) as (tx, ty, actual, _):
        if not (np.array_equal(xx, tx) and np.array_equal(yy, ty)
                and np.array_equal(arr, masked_values(actual, slice(None), slice(None)), equal_nan=True)):
            raise ValueError(f"Crop failed native value/coordinate check: {target}")
    return {"source": str(source), "output": str(target), "native_shape": [len(y), len(x)],
            "output_shape": [len(yy), len(xx)], "row_slice0": [rows.start, rows.stop],
            "column_slice0": [cols.start, cols.stop],
            "actual_bounds_wsen": [float(xx.min()), float(yy.min()), float(xx.max()), float(yy.max())],
            "finite_pixels": int(np.isfinite(arr).sum()), "verified_native_values": True}, xx, yy


def write_rsc(path, fields, x, y):
    fields = dict(fields)
    fields.update(WIDTH=len(x), FILE_LENGTH=len(y), X_FIRST=x[0], Y_FIRST=y[0],
                  X_STEP=x[1]-x[0], Y_STEP=y[1]-y[0], X_MIN=x.min(), X_MAX=x.max(),
                  Y_MIN=y.min(), Y_MAX=y.max(), Z_MIN="NONE", Z_MAX="NONE")
    if "LENGTH" in fields:
        fields["LENGTH"] = len(y)
    path.write_text("".join(f"{key:<23}{val}\n" for key, val in fields.items()), encoding="utf-8")


def draw_boundary(ax, x, y, mask, color, linewidth):
    if mask.any():
        ax.contour(x, y, mask.astype(float), levels=[0.5], colors=[color], linewidths=linewidth)


def plot_result(path, datasets, x, y, config, focus):
    nrow = len(datasets)
    ncol = max(len(result["los"]) for result in datasets.values())
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.35*ncol, 3.8*nrow), squeeze=False,
                             layout="constrained")
    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    extent = (x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy)
    for row, (label, result) in zip(axes, datasets.items()):
        for ax in row[len(result["los"]):]:
            ax.set_visible(False)
        for ax, (track, los) in zip(row, result["los"].items()):
            window = rectangle_mask(focus, x, y) if focus else np.ones_like(los, dtype=bool)
            adjacent = los[window & np.isfinite(los)]
            centered = los - (np.median(adjacent) if len(adjacent) else 0)
            amplitude = np.percentile(abs(centered[window & np.isfinite(centered)]), 98) if len(adjacent) else 1
            amplitude = max(float(amplitude), 0.1)
            image = ax.imshow(centered, cmap="RdBu_r", origin="lower", extent=extent,
                              vmin=-amplitude, vmax=amplitude, interpolation="nearest")
            draw_boundary(ax, x, y, result["per_track"][track], "yellow", 0.85)
            draw_boundary(ax, x, y, result["mask"], "#53ed8e", 1.3)
            for bounds, color, style in (
                (result["crop"], "black", "-"),
                (config.get("historical_bounds"), "magenta", "--"),
                (config.get("expanded_bounds"), "#0099c2", "--"),
            ):
                if bounds:
                    w, s, e, n = bounds
                    ax.add_patch(Rectangle((w, s), e-w, n-s, fill=False,
                                           edgecolor=color, linestyle=style, linewidth=1.1))
            ax.scatter(*config["event_location"], marker="*", s=45, c="#ffffff",
                       edgecolors="#191919", linewidths=0.65, zorder=6)
            if focus:
                ax.set_xlim(focus[0], focus[2]); ax.set_ylim(focus[1], focus[3])
            ax.set_aspect(1/np.cos(np.deg2rad(config["event_location"][1])))
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_title(f"{label} · {track}")
            fig.colorbar(image, ax=ax, label=config.get("los_label", "Input LOS (cm, centered for display)"), shrink=0.76)
    legend = config.get("plot_legend", "Yellow: track candidates   Green: exclusion mask   Black: crop")
    if config.get("historical_bounds"):
        legend += "   Magenta: historical box"
    if config.get("expanded_bounds"):
        legend += "   Cyan: expanded window"
    fig.suptitle(legend)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def overlap(a, b):
    total = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b)/total) if total else None


def process(config, out):
    all_tracks = [t for tracks in config["datasets"].values() for t in tracks]
    inputs = {}
    for t in all_tracks:
        for key in ("phase", "coherence", "rsc"):
            t[key] = Path(t[key]).absolute()
            if t[key] not in inputs:
                inputs[t[key]] = fingerprint(t[key])
        t["header"] = headers(t["rsc"])
        t["wavelength_m"] = float(t["header"]["WAVELENGTH"])
        if t["wavelength_m"] <= 0 or not np.isfinite(t["wavelength_m"]):
            raise ValueError(f"{t['name']}: invalid radar wavelength")
    extents = np.array([grid_info(t["phase"]) for t in all_tracks])
    bounds = np.r_[extents[:, :2].min(axis=0), extents[:, 2:].max(axis=0)]
    lon, lat = config["event_location"]
    step = config["cell_km"]
    x, y, km_x, km_y = coarse_axes(bounds, (lon, lat), step)
    distance = np.hypot((x-lon)*km_x, (y[:, None]-lat)*km_y)
    datasets, summaries = {}, {}
    for label, tracks in config["datasets"].items():
        if len({t["name"] for t in tracks}) != len(tracks) or len(tracks) < config["required_tracks"]:
            raise ValueError(f"{label}: inconsistent track list")
        print(f"{label}: aggregate and calibrate {len(tracks)} full frames", flush=True)
        los, counts, bands, stats = {}, {}, {}, {}
        for t in tracks:
            name = t["name"]
            los[name], counts[name] = coarse_los(t, x, y, config["coherence_min"], config["min_valid_fraction"])
            bands[name], stats[name] = multiscale(los[name], distance, config)
        per_track, shared, footprint, mask, all_shared = detect(bands, distance, config, config["seed_sigma"])
        pad = config["crop_padding_km"]
        crop = limits(mask, x, y, pad/km_x, pad/km_y)
        datasets[label] = {"los": los, "per_track": per_track, "footprint": footprint,
                           "mask": mask, "crop": crop}
        track_results = {}
        for name, field in los.items():
            valid = np.isfinite(field)
            retained = rectangle_mask(crop, x, y) if crop else valid
            evaluated = valid & (distance <= config["search_radius_km"])
            z = np.full(field.shape, -np.inf)
            for band in bands[name]:
                z = np.fmax(z, abs(band))
            top = evaluated & (z >= config["seed_sigma"])
            track_results[name] = {
                "valid_detection_cells": int(np.count_nonzero(valid)),
                "native_pixels_in_qualified_cells": int(counts[name][valid].sum()),
                "candidate_area_km2": np.count_nonzero(per_track[name])*step**2,
                "seed_cells_inside_joint_mask": int(np.count_nonzero(mask & top)),
                "seed_cells_search_window": int(np.count_nonzero(top)),
                "valid_background_cells_in_crop": int(np.count_nonzero(valid & retained & ~mask)) if crop else None,
                "valid_background_cells_full_frame": int(np.count_nonzero(valid & ~mask)),
                "scale_calibration": stats[name],
            }
            write_json(out/f"{label}_{name}_candidates.geojson", feature_collection(per_track[name], x, y, name))
        sensitivity = {}
        for threshold in config["sensitivity_seed_sigma"]:
            _, _, other, other_mask, _ = detect(bands, distance, config, threshold)
            sensitivity[str(threshold)] = {"footprint_area_km2": np.count_nonzero(other)*step**2,
                                           "jaccard_with_default": overlap(footprint, other),
                                           "crop_bounds_wsen": limits(other_mask, x, y, pad/km_x, pad/km_y)}
        summaries[label] = {"shared_area_km2": np.count_nonzero(shared)*step**2,
                            "unassociated_shared_area_km2": np.count_nonzero(all_shared & ~shared)*step**2,
                            "footprint_area_km2": np.count_nonzero(footprint)*step**2,
                            "mask_area_km2": np.count_nonzero(mask)*step**2,
                            "footprint_bounds_wsen": limits(footprint, x, y),
                            "mask_bounds_wsen": limits(mask, x, y), "crop_bounds_wsen": crop,
                            "footprint_reaches_search_edge": bool(
                                np.any(footprint & (distance >= config["search_radius_km"]-step))),
                            "tracks": track_results, "sensitivity": sensitivity}
        write_json(out/f"{label}_footprint.geojson", feature_collection(footprint, x, y, f"{label} footprint"))
        write_json(out/f"{label}_mask.geojson", feature_collection(mask, x, y, f"{label} mask"))
        np.savez_compressed(out/f"{label}_detection.npz", longitude=x, latitude=y, footprint=footprint,
                            joint_mask=mask, shared_support=shared, all_shared_support=all_shared,
                            **{f"candidate_{k}": v for k,v in per_track.items()})
        print(f"{label}: shared area {summaries[label]['shared_area_km2']:.1f} km²; crop {crop}", flush=True)

    primary = next(iter(datasets))
    detection = datasets[primary]
    crop = detection["crop"]
    write_json(out/"crop_window.geojson", crop_feature(crop))
    crop_records = []
    if crop:
        folder = out/"cropped"
        folder.mkdir()
        for t in config["datasets"][primary]:
            name = t["name"]
            record, xx, yy = export_crop(t["phase"], folder/f"{name}.phs.grd", crop, "radian")
            coherence, cx, cy = export_crop(t["coherence"], folder/f"{name}.cor.grd", crop, "1")
            if not (np.allclose(np.sort(xx), np.sort(cx), atol=1e-8, rtol=0)
                    and np.allclose(np.sort(yy), np.sort(cy), atol=1e-8, rtol=0)):
                raise ValueError(f"{name}: crop phase and coherence coordinates differ")
            write_rsc(folder/f"{name}.phs.rsc", t["header"], xx, yy)
            crop_records.append({"track": name, "phase": record, "coherence": coherence})
    history = config.get("historical_bounds")
    historical = None
    if history and np.any(rectangle_mask(history, x, y)):
        old_region = rectangle_mask(history, x, y)
        historical = {"bounds_wsen": history, "jaccard_footprint": overlap(detection["footprint"], old_region),
                      "jaccard_buffered_mask": overlap(detection["mask"], old_region),
                      "fraction_of_reference_box_in_mask": float(detection["mask"][old_region].mean()),
                      "fraction_of_reference_box_in_crop": float(rectangle_mask(crop, x, y)[old_region].mean()) if crop else None}
    span_km = config["search_radius_km"] + config["crop_padding_km"]
    focus = [lon-span_km/km_x, lat-span_km/km_y, lon+span_km/km_x, lat+span_km/km_y]
    for result in datasets.values():
        if result["crop"]:
            west, south, east, north = result["crop"]
            focus = [min(focus[0], west-1/km_x), min(focus[1], south-1/km_y),
                     max(focus[2], east+1/km_x), max(focus[3], north+1/km_y)]
    plot_result(out/"primary_overlay.png", {primary: detection}, x, y, config, focus)
    plot_result(out/"full_frame_overlay.png", {primary: detection}, x, y, config, None)
    if len(datasets) > 1:
        plot_result(out/"validation_overlay.png", datasets, x, y, config, focus)
    for path, before in inputs.items():
        stat = path.stat()
        if stat.st_mtime_ns != before["mtime_ns"] or stat.st_size != before["size"]:
            raise RuntimeError(f"Source changed during detection: {path}")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "primary": primary, "crop_exported": bool(crop), "sources": list(inputs.values()),
                "detector_sha256": fingerprint(Path(__file__))["sha256"],
                "historical_comparison": historical, "datasets": summaries, "cropped_files": crop_records,
                "comparisons_with_primary": {
                    label: {"footprint_jaccard": overlap(detection["footprint"], result["footprint"]),
                            "mask_jaccard": overlap(detection["mask"], result["mask"])}
                    for label, result in datasets.items() if label != primary}}
    write_json(out/"manifest.json", manifest)
    print(f"Complete: {out/'manifest.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    positive = ("cell_km", "search_radius_km", "association_radius_km", "far_field_start_km", "seed_sigma", "grow_sigma",
                "min_seed_km2", "min_region_km2", "track_tolerance_km", "close_gap_km",
                "flank_distance_km", "mask_buffer_km", "crop_padding_km")
    if any(not np.isfinite(config[k]) or config[k] <= 0 for k in positive):
        parser.error("Detection lengths, areas and thresholds must be positive and finite")
    if not 0 <= config["coherence_min"] <= 1 or not 0 < config["min_valid_fraction"] <= 1:
        parser.error("Coherence threshold and minimum pixel fraction must be within [0, 1]")
    if not config["scales_km"] or min(config["scales_km"]) < config["cell_km"]:
        parser.error("Supply detection scales at least as large as the analysis grid spacing")
    if (config["grow_sigma"] >= min([config["seed_sigma"], *config["sensitivity_seed_sigma"]])
            or not config["association_radius_km"] < config["search_radius_km"] < config["far_field_start_km"]):
        parser.error("Expected growth below seed thresholds and association < search < far-field radii")
    if not config["datasets"] or type(config["required_tracks"]) is not int or config["required_tracks"] < 2:
        parser.error("Supply datasets and require corroboration by at least two tracks")
    if not -180 < config["event_location"][0] < 180 or not -80 <= config["event_location"][1] <= 84:
        parser.error("Expected regional longitude/latitude in degrees")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"config.json", config)
    process(config, out)


if __name__ == "__main__":
    main()
