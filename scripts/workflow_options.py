"""Shared crop and fault-angle options for the case generator and workflow."""
import argparse
import math


def geographic_box(values):
    west, south, east, north = values
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Expected ordered geographic bounds [west, south, east, north]")
    return list(values)


def crop_option(value):
    if value in ("auto", "y"):
        return "auto"
    try:
        west, east, south, north = map(float, value.split(","))
        return geographic_box((west, south, east, north))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use --cut or --cut WEST,EAST,SOUTH,NORTH") from exc


def add_cut_argument(parser):
    parser.add_argument("--cut", nargs="?", const="auto", type=crop_option,
                        help="Set custom WEST,EAST,SOUTH,NORTH bounds in degrees. "
                             "Default: crop to the black box expanded by 8 km per side.")


def apply_crop_option(config, option):
    if option is None:
        if config.get("cut") == "n":
            config.pop("crop_bounds", None)
            config["cut"] = "auto"
        config.setdefault("cut", "auto")
        return
    config.pop("crop_bounds", None)
    if isinstance(option, list):
        config.update(cut="auto", crop_bounds=option)
    else:
        config["cut"] = option


def nodal_plane_option(value):
    label = value.strip().lower()
    if label == "none":
        return label
    if label in ("1", "2", "np1", "np2"):
        return int(label[-1])
    raise argparse.ArgumentTypeError("Enter NP1, NP2 or None")


def add_nodal_plane_argument(parser, *, required=False):
    parser.add_argument("--nodal-plane", type=nodal_plane_option, metavar="{NP1,NP2,None}",
                        required=required, help="Select the GCMT plane or use full strike and rake ranges.")


def strike_settings(center=None):
    if center is None:
        return [180, 0, 360]
    center = center % 360
    lower, upper = center - 60, center + 60
    return [center, lower % 360 if lower < 0 else lower, upper % 360 if upper > 360 else upper]


def strike_intervals(settings):
    _, lower, upper = settings
    return [[0, upper], [lower, 360]] if lower > upper else [[lower, upper]]


def strike_search_bounds(settings):
    """Lift a wrapped arc to one interval for the PSO and Bayesian optimizers."""
    initial, lower, upper = settings
    if lower > upper:
        return initial + (360 if initial < lower else 0), lower, upper + 360
    return initial, lower, upper


def strike_search_angle(angle, lower, upper):
    if upper >= 360 and lower > 0:
        midpoint = (lower + upper) / 2
        return angle + 360 * round((midpoint - angle) / 360)
    return angle


def canonical_rake(angle):
    return angle if -180 <= angle <= 180 else (angle + 180) % 360 - 180


def rake_settings(center=None):
    if center is None:
        return 0.0, [-180.0, 180.0]
    if not math.isfinite(center):
        raise ValueError("Rake must be finite")
    center = round(canonical_rake(center), 3)
    return center, [round(canonical_rake(angle), 3) for angle in (center - 60, center + 60)]


def rake_midpoint(bounds):
    lower, upper = bounds
    return canonical_rake((lower + upper + (360 if lower > upper else 0)) / 2)


def rake_intervals(bounds):
    lower, upper = bounds
    return [[lower, 180], [-180, upper]] if lower > upper else [[lower, upper]]
