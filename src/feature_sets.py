"""The feature sets compared in the experiments.

Features are always selected by name. Derived features are computed here from
the columns of the export and are never written back to the data files.

Usage:
    X = build_features(rows, "all_derived")
"""

import numpy as np
import pandas as pd

from check_dr18_export import BANDS

# Neighbouring bands, blue minus red: a larger colour means a redder object
COLOUR_PAIRS = list(zip(BANDS[:-1], BANDS[1:]))

BASE_GROUPS = {
    "mag": list(BANDS),
    "psf": [f"psfMag_{b}" for b in BANDS],
    "petro_flux": [f"petroFlux_{b}" for b in BANDS],
    "petro_rad": [f"petroRad_{b}" for b in BANDS],
    "petro_r50": [f"petroR50_{b}" for b in BANDS],
    "shape": [f"expAB_{b}" for b in BANDS],
}
ALL = [name for group in BASE_GROUPS.values() for name in group]

# Derived features: name -> (columns it needs, how it is computed)
DERIVED = {}
for a, b in COLOUR_PAIRS:
    # A colour is a flux ratio, so it describes the shape of the spectrum
    # regardless of how bright the object is
    DERIVED[f"{a}-{b}"] = ([a, b], lambda d, a=a, b=b: d[a] - d[b])
    DERIVED[f"psfMag_{a}-psfMag_{b}"] = (
        [f"psfMag_{a}", f"psfMag_{b}"], lambda d, a=a, b=b: d[f"psfMag_{a}"] - d[f"psfMag_{b}"])
    # Dust dims blue light more than red, so removing it makes colours bluer
    DERIVED[f"dered_{a}-{b}"] = (
        [a, b, f"extinction_{a}", f"extinction_{b}"],
        lambda d, a=a, b=b: (d[a] - d[f"extinction_{a}"]) - (d[b] - d[f"extinction_{b}"]))
for b in BANDS:
    # Near 0 for a point source; larger when light falls outside the PSF
    DERIVED[f"concentration_{b}"] = (
        [f"psfMag_{b}", b], lambda d, b=b: d[f"psfMag_{b}"] - d[b])
    # Half the light falls inside petroR50, so the mean surface brightness there
    # is the magnitude plus 2.5 log10 of twice that area
    DERIVED[f"surface_brightness_{b}"] = (
        [b, f"petroR50_{b}"],
        lambda d, b=b: d[b] + 2.5 * np.log10(2 * np.pi * d[f"petroR50_{b}"] ** 2))
    DERIVED[f"size_ratio_{b}"] = (
        [f"petroR50_{b}", f"petroRad_{b}"], lambda d, b=b: d[f"petroR50_{b}"] / d[f"petroRad_{b}"])
    DERIVED[f"petro_conc_{b}"] = (
        [f"petroR90_{b}", f"petroR50_{b}"], lambda d, b=b: d[f"petroR90_{b}"] / d[f"petroR50_{b}"])
    for column in (b, f"psfMag_{b}"):
        DERIVED[f"dered_{column}"] = (
            [column, f"extinction_{b}"], lambda d, c=column, b=b: d[c] - d[f"extinction_{b}"])
    # The same correction for a flux: 1 magnitude is a factor of 10^0.4
    DERIVED[f"dered_petroFlux_{b}"] = (
        [f"petroFlux_{b}", f"extinction_{b}"],
        lambda d, b=b: d[f"petroFlux_{b}"] * 10 ** (0.4 * d[f"extinction_{b}"]))

# Features of each physical type with the band they belong to, used by the
# outlier and scaling steps
MAGNITUDES = {f"{p}{c}{b}": b for b in BANDS for p in ("", "dered_") for c in ("", "psfMag_")}
FLUXES = {f"{p}petroFlux_{b}": b for b in BANDS for p in ("", "dered_")}
RADII = {f"{c}_{b}": b for b in BANDS for c in ("petroRad", "petroR50")}
SURFACE_BRIGHTNESS = {f"surface_brightness_{b}": b for b in BANDS}


def _per_band(name):
    return [f"{name}_{b}" for b in BANDS]


def _without(columns):
    return [name for name in ALL if name not in columns]


def _define_feature_sets():
    colour = [f"{a}-{b}" for a, b in COLOUR_PAIRS]
    concentration = _per_band("concentration")
    in_band = {b: [group[i] for group in BASE_GROUPS.values()] for i, b in enumerate(BANDS)}

    sets = {
        "all": ALL,
        "no_u_size": _without(["petroRad_u", "petroR50_u"]),
        "no_flux": _without(BASE_GROUPS["petro_flux"]),
        **BASE_GROUPS,
        "derived": colour + concentration,
        "all_derived": ALL + colour + concentration,
        "no_brightness": colour + concentration + BASE_GROUPS["shape"],
        **{f"band_{b}": in_band[b] for b in BANDS},
        **{f"drop_band_{b}": _without(in_band[b]) for b in BANDS},
        # `all` without the fluxes is already there as `no_flux`
        **{f"drop_{name}": _without(group) for name, group in BASE_GROUPS.items()
           if name != "petro_flux"},
        "colour": colour,
        "psf_colour": [f"psfMag_{a}-psfMag_{b}" for a, b in COLOUR_PAIRS],
        "concentration": concentration,
        "morphology": (BASE_GROUPS["petro_rad"] + BASE_GROUPS["petro_r50"]
                       + BASE_GROUPS["shape"] + concentration),
        "surface_brightness": _per_band("surface_brightness"),
        "size_ratio": _per_band("size_ratio"),
        # These start from all 30 features; the pipeline keeps the top k of
        # them, ranked on the training data only
        **{f"top_mi_{k}": ALL for k in (5, 10, 15)},
        "all_redshift": ALL + ["redshift"],
        "all_noise": ALL + ["noise"],
        "dered_colour": [f"dered_{a}-{b}" for a, b in COLOUR_PAIRS],
        "all_dered": [f"dered_{name}" if name in MAGNITUDES or name in FLUXES else name
                      for name in ALL],
        "petro_conc": _per_band("petro_conc"),
        "all_petro_conc": ALL + _per_band("petro_conc"),
    }
    return {name: list(columns) for name, columns in sets.items()}


FEATURE_SETS = _define_feature_sets()

# How many features the pipeline keeps in the sets chosen by mutual information
TOP_K = {f"top_mi_{k}": k for k in (5, 10, 15)}


def source_columns(features):
    """Columns of the export that a list of features is computed from."""
    columns = []
    for name in features:
        columns += DERIVED[name][0] if name in DERIVED else [name]
    return list(dict.fromkeys(columns))


def build_features(df, feature_set):
    """Feature table for one feature set, in a fixed column order."""
    return pd.DataFrame(
        {name: DERIVED[name][1](df) if name in DERIVED else df[name]
         for name in FEATURE_SETS[feature_set]},
        index=df.index,
    ).astype("float64")
