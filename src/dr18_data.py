"""Load the rebuilt SDSS DR18 data and split it into training and test sets.

Every model uses this module, so they all see the same objects. It reads the
three CasJobs exports, applies the duplicate rule, sorts the objects into the
training pool and the test sets, and marks the rows with a -9999 placeholder.
Set sizes are arguments, so they can change without touching the rules.

Usage:
    objects = load_objects()
    sets = make_sets(objects, train_size=100_000, same_selection_size=50_000)
    sets.train, sets.tests["faint"]
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

# The export check already defines the Galactic cap split and the u limit,
# so both are imported from there to keep one definition
from check_dr18_export import (
    BANDS, DATA_DIR, PLACEHOLDER, SDSS_I_II, U_LIMIT, find_parts, galactic_cap, sha256_of)
from feature_sets import ALL

RANDOM_STATE = 42

POOL = "training_pool"
SAME_SELECTION = "same_selection"
FAINT = "faint"
DIFFERENT_PROGRAMME = "different_programme"
SKY_REGION = "sky_region"
TEST_SETS = [SAME_SELECTION, FAINT, DIFFERENT_PROGRAMME, SKY_REGION]

# Read from the files but never features, except redshift in its side experiment
INFO_COLUMNS = ["objID", "specObjID", "ra", "dec", "mjd", "survey",
                "clean", "flags", "class", "redshift", "zWarning"]
READ_COLUMNS = (INFO_COLUMNS + ALL
                + [f"petroR90_{b}" for b in BANDS]
                + [f"extinction_{b}" for b in BANDS])


def data_hashes(data_dir=DATA_DIR):
    """SHA-256 of each part file, checked against the manifest from the export check."""
    manifest = json.loads((data_dir / "dr18_spectra_manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for part in manifest["parts"]:
        hashes[part["file"]] = sha256_of(data_dir / part["file"])
        if hashes[part["file"]] != part["sha256"]:
            raise ValueError(f"{part['file']} doesn't match the manifest; run check_dr18_export.py")
    return hashes


def assign_sets(df):
    """Name of the set each object belongs to; each test set differs from the pool in one way."""
    early_survey = df["survey"].isin(SDSS_I_II)
    bright = df["u"] < U_LIMIT
    north = galactic_cap(df["ra"], df["dec"]) == "NGC"
    return np.select(
        [early_survey & bright & north,
         early_survey & ~bright & north,
         ~early_survey & bright & north,
         early_survey & bright & ~north],
        [POOL, FAINT, DIFFERENT_PROGRAMME, SKY_REGION],
        default="none",
    )


def drop_duplicates(df):
    """Keep one spectrum per object, or none if its spectra disagree on the class.

    The training pool copy is kept if there is one, so no test object is seen in
    training. Otherwise the earlier spectrum is kept.
    """
    n_labels = df.groupby("objID")["class"].transform("nunique")
    order = (
        df.assign(is_test=df["set"] != POOL)
        .sort_values(["is_test", "mjd"], kind="stable")
    )
    repeats = order.index[order["objID"].duplicated(keep="first")]
    return df.drop(index=repeats.union(df.index[n_labels > 1]))


def usable(df, columns):
    """True where none of the columns holds the -9999 placeholder."""
    return ~(df[columns] == PLACEHOLDER).any(axis=1)


def load_objects(data_dir=DATA_DIR):
    """Every object once, with its set and whether all 30 features were measured.

    Rows with a placeholder are marked in `complete` rather than dropped,
    because the finalists' second faint score needs some of them.
    """
    parts = find_parts(data_dir)
    if len(parts) != 3:
        raise FileNotFoundError(f"Expected three dr18_spectra_part<N>.csv files in {data_dir}")

    # specObjID stays text: some values are larger than a 64-bit integer can hold
    df = pd.concat(
        [pd.read_csv(path, usecols=READ_COLUMNS, dtype={"specObjID": str})
         for _, path in sorted(parts.items())],
        ignore_index=True,
    )
    df["set"] = assign_sets(df)
    if (df["set"] == "none").any():
        raise ValueError("Some objects belong to no set; run check_dr18_export.py")

    df = drop_duplicates(df).reset_index(drop=True)
    df["complete"] = usable(df, ALL)

    # Control feature for `all_noise`. Drawn here, once per object, so an object
    # keeps the same value whatever the set sizes are
    df["noise"] = np.random.default_rng(RANDOM_STATE).standard_normal(len(df))
    return df


def stratified_sample(df, size, random_state=RANDOM_STATE):
    """Random sample of `size` rows that keeps the class shares.

    Samples are nested: a smaller one is always contained in a larger one, so
    learning curves only add objects. `size=None` keeps every row.
    """
    if size is None or size == len(df):
        return df
    if not 0 < size < len(df):
        raise ValueError(f"Can't draw {size:,} rows from {len(df):,}")
    # Shuffle, then spread each class evenly over 0 to 1. The first `size` rows
    # in that order hold every class in proportion
    shuffled = df["class"].sample(frac=1, random_state=random_state)
    by_class = shuffled.groupby(shuffled)
    position = (by_class.cumcount() + 0.5) / by_class.transform("size")
    chosen = position.sort_values(kind="stable").index[:size]
    return df.loc[chosen.sort_values()]


@dataclass
class Sets:
    train: pd.DataFrame
    tests: dict


def make_sets(objects, train_size, same_selection_size, other_sizes=None):
    """Draw the training data and the four test sets.

    The same-selection test set is held out of the pool first, so changing
    `train_size` never changes it. `other_sizes` maps the other test sets to a
    size; a set that isn't listed keeps every object. Test sets only keep
    objects with zWarning = 0, which removes about 2% of the same-selection
    hold-out after it is drawn.
    """
    other_sizes = other_sizes or {}
    unknown = set(other_sizes) - {FAINT, DIFFERENT_PROGRAMME, SKY_REGION}
    if unknown:
        raise ValueError(f"Unknown test sets: {sorted(unknown)}")

    complete = objects[objects["complete"]]
    pool = complete[complete["set"] == POOL]
    held_out = stratified_sample(pool, same_selection_size)
    train = stratified_sample(pool.drop(index=held_out.index), train_size)

    tests = {SAME_SELECTION: held_out[held_out["zWarning"] == 0]}
    for name in (FAINT, DIFFERENT_PROGRAMME, SKY_REGION):
        rows = complete[(complete["set"] == name) & (complete["zWarning"] == 0)]
        tests[name] = stratified_sample(rows, other_sizes.get(name))

    return Sets(train.reset_index(drop=True),
                {name: rows.reset_index(drop=True) for name, rows in tests.items()})


def full_faint_set(objects, columns):
    """Faint objects for the finalists' second score, and the share of the set they cover.

    Keeps every object with a measurement in the given columns, including the
    ones the main faint set drops because another feature is missing.
    """
    faint = objects[(objects["set"] == FAINT) & (objects["zWarning"] == 0)]
    rows = faint[usable(faint, columns)]
    return rows.reset_index(drop=True), len(rows) / len(faint)
