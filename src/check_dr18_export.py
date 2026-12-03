"""Check the SDSS DR18 CasJobs export before it is used.

Reads the part files exported from sql/dr18_spectra.sql
(data/dr18/dr18_spectra_part1.csv, _part2.csv, _part3.csv), checks their
columns, labels and IDs, makes sure every row sits in the part it was exported
as, and prints object counts grouped the same way as sql/dr18_counts.sql. If
the counts query output is passed with --counts, the two are compared for the
groups covered by the parts that are present.

Parts can be checked as they arrive. Once all three pass, a manifest (each
file's size, SHA-256 hash and row count, the download date and the hash of the
query that produced them) is written next to the data, so the exact files
behind any result can be identified later.

The exported files are never modified; all cleaning happens in the pipeline.

Usage, from the repo root:
    python src/check_dr18_export.py --downloaded 2026-12-03 --counts data/dr18/dr18_counts_omeedl.csv
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "dr18"
QUERY_FILE = REPO_ROOT / "sql" / "dr18_spectra.sql"
PART_PATTERN = re.compile(r"dr18_spectra_part(\d)\.csv$")
ALL_PARTS = {1, 2, 3}

BANDS = ["u", "g", "r", "i", "z"]
CLASSES = ["GALAXY", "QSO", "STAR"]
SDSS_I_II = ["sdss", "segue1"]
BOSS_EBOSS = ["boss", "eboss"]

# The original sample's u-band limit; objects at or beyond it form the faint test set
U_LIMIT = 19.6
PLACEHOLDER = -9999

# J2000 position of the north Galactic pole, used for the NGC/SGC split
NGP_RA_DEG = 192.85948
NGP_DEC_DEG = 27.12825

PHOTOMETRY_COLUMNS = (
    BANDS
    + [f"modelMagErr_{b}" for b in BANDS]
    + [f"psfMag_{b}" for b in BANDS]
    + [f"petroRad_{b}" for b in BANDS]
    + [f"petroFlux_{b}" for b in BANDS]
    + [f"petroR50_{b}" for b in BANDS]
    + [f"petroR90_{b}" for b in BANDS]
    + [f"expAB_{b}" for b in BANDS]
    + [f"extinction_{b}" for b in BANDS]
)

EXPECTED_COLUMNS = (
    ["objID", "specObjID", "ra", "dec", "run", "rerun", "camcol", "field",
     "plate", "mjd", "fiberID", "survey", "programname"]
    + PHOTOMETRY_COLUMNS
    + ["photo_type", "clean", "flags",
       "class", "subClass", "redshift", "zErr", "zWarning", "snMedian"]
)

GROUP_COLUMNS = ["survey", "class", "u_cut", "cap", "zwarning_ok"]


def sha256_of(path, chunk_size=1 << 20):
    """Hash a file in chunks so a large export doesn't need to fit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def galactic_cap(ra_deg, dec_deg):
    """Return 'NGC' or 'SGC' from the sign of the Galactic latitude.

    sin(b) = sin(dec) sin(dec_NGP) + cos(dec) cos(dec_NGP) cos(ra - ra_NGP),
    the same expression used in the SQL files.
    """
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    sin_b = (np.sin(dec) * np.sin(np.radians(NGP_DEC_DEG))
             + np.cos(dec) * np.cos(np.radians(NGP_DEC_DEG))
             * np.cos(ra - np.radians(NGP_RA_DEG)))
    return np.where(sin_b > 0, "NGC", "SGC")


def u_cut(u):
    """Same three groups as the counts query: missing, bright (u < 19.6) or faint."""
    return np.select([u == PLACEHOLDER, u < U_LIMIT], ["missing", "bright"], default="faint")


def part_of(groups):
    """Which extraction part (1, 2 or 3) each group row belongs to; 0 if none.

    Mirrors the WHERE clause of sql/dr18_spectra.sql.
    """
    sdss = groups["survey"].isin(SDSS_I_II)
    boss = groups["survey"].isin(BOSS_EBOSS)
    bright = groups["u_cut"] == "bright"
    faint = groups["u_cut"] == "faint"
    ngc = groups["cap"] == "NGC"
    sgc = groups["cap"] == "SGC"
    return np.select(
        [sdss & bright & ngc, sdss & faint & ngc, bright & ((boss & ngc) | (sdss & sgc))],
        [1, 2, 3],
        default=0,
    )


def group_labels(df):
    return pd.DataFrame({
        "survey": df["survey"].str.strip(),
        "class": df["class"].str.strip(),
        "u_cut": u_cut(df["u"].to_numpy()),
        "cap": galactic_cap(df["ra"].to_numpy(), df["dec"].to_numpy()),
        "zwarning_ok": (df["zWarning"] == 0).astype(int),
    }, index=df.index)


def compare_counts(ours, counts_csv, parts):
    """Compare our grouped counts with sql/dr18_counts.sql for the parts present."""
    theirs = pd.read_csv(counts_csv)
    for col in ("survey", "class", "u_cut", "cap"):
        theirs[col] = theirs[col].astype(str).str.strip()
    theirs = theirs[np.isin(part_of(theirs), list(parts))]
    merged = ours.merge(theirs[GROUP_COLUMNS + ["n"]], on=GROUP_COLUMNS, how="outer",
                        suffixes=("_export", "_query"))
    merged = merged.fillna({"n_export": 0, "n_query": 0})
    return merged[merged["n_export"] != merged["n_query"]]


def find_parts(data_dir):
    parts = {}
    for path in sorted(data_dir.glob("dr18_spectra_part*.csv")):
        match = PART_PATTERN.search(path.name)
        if match and int(match.group(1)) in ALL_PARTS:
            parts[int(match.group(1))] = path
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder holding the part files")
    parser.add_argument("--downloaded", required=True, help="date the export was downloaded, YYYY-MM-DD")
    parser.add_argument("--counts", type=Path, help="CSV output of sql/dr18_counts.sql, to compare against")
    args = parser.parse_args()

    date.fromisoformat(args.downloaded)  # fail early on a badly written date
    errors, warnings = [], []

    parts = find_parts(args.data_dir)
    if not parts:
        print(f"No dr18_spectra_part<N>.csv files found in {args.data_dir}")
        sys.exit(1)

    frames = []
    for number, path in sorted(parts.items()):
        print(f"Reading part {number}: {path.name} ...")
        # specObjID stays text: BOSS/eBOSS values overflow a 64-bit integer
        frame = pd.read_csv(path, dtype={"specObjID": str, "objID": "int64"})
        print(f"  {len(frame):,} rows x {frame.shape[1]} columns")
        if list(frame.columns) != list(EXPECTED_COLUMNS):
            missing = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
            extra = [c for c in frame.columns if c not in EXPECTED_COLUMNS]
            if missing:
                errors.append(f"part {number}: missing columns {missing}")
            if extra:
                warnings.append(f"part {number}: unexpected extra columns {extra}")
            if not missing:
                warnings.append(f"part {number}: columns are in a different order than expected")
        frame["_part"] = number
        frames.append(frame)

    if errors:
        # The remaining checks rely on the expected columns, so stop here
        report(errors, warnings)
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    groups = group_labels(df)

    # CasJobs stores magnitudes as 32-bit floats and writes them with 7 significant
    # digits, so a u just below 19.6 can be written as exactly 19.6. SQL then put
    # the object in a bright part while the file value reads as faint. For the
    # checks, such rows take the side of the part they were exported in; the
    # pipeline goes by the file value (u = 19.6 counts as faint).
    boundary = (df["u"] == U_LIMIT).to_numpy()
    if boundary.any():
        groups.loc[boundary, "u_cut"] = np.where(df.loc[boundary, "_part"] == 2, "faint", "bright")
        on_bright_side = int((df.loc[boundary, "_part"] != 2).sum())
        warnings.append(f"{boundary.sum()} rows have u written as exactly {U_LIMIT} (float32 rounding); "
                        f"{on_bright_side} of them were exported in a bright part but count as faint "
                        "in the pipeline")

    bad_class = sorted(set(groups["class"]) - set(CLASSES))
    bad_survey = sorted(set(groups["survey"]) - set(SDSS_I_II + BOSS_EBOSS))
    if bad_class:
        errors.append(f"unexpected class labels: {bad_class}")
    if bad_survey:
        errors.append(f"unexpected surveys: {bad_survey}")

    # Every row has to belong to the part it was exported as, e.g. @part was set correctly
    expected_part = part_of(groups)
    wrong_part = df["_part"].to_numpy() != expected_part
    if wrong_part.any():
        summary = (pd.DataFrame({"file_part": df["_part"], "row_belongs_to": expected_part})[wrong_part]
                   .value_counts().to_string())
        errors.append(f"{wrong_part.sum():,} rows are in the wrong part file "
                      f"(0 = in no part):\n{summary}")

    if not df["specObjID"].str.fullmatch(r"\d+").all():
        errors.append("some specObjID values are not plain integers (precision lost on export?)")
    n_dup_spec = df["specObjID"].duplicated().sum()
    if n_dup_spec:
        errors.append(f"{n_dup_spec} duplicate specObjID values (the same part saved twice?)")
    # Two primary spectra matched to one photometric object would show up here
    dup = df[df["objID"].duplicated(keep=False)]
    if len(dup):
        per_obj = dup.groupby("objID").agg(n_parts=("_part", "nunique"), n_labels=("class", "nunique"))
        warnings.append(
            f"{len(per_obj)} objects have more than one primary spectrum "
            f"({(per_obj['n_parts'] > 1).sum()} across two parts, "
            f"{(per_obj['n_labels'] > 1).sum()} with conflicting labels); "
            "handled by the duplicate rule in the pipeline")

    numeric_bad = [c for c in PHOTOMETRY_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if numeric_bad:
        errors.append(f"non-numeric photometry columns: {numeric_bad}")
    else:
        n_placeholder = (df[PHOTOMETRY_COLUMNS] == PLACEHOLDER).any(axis=1).sum()
        print(f"\nRows with a -9999 placeholder in any photometry column: {n_placeholder:,} "
              f"({n_placeholder / len(df):.2%}); dropped later in the pipeline (D-10)")

    counts = (groups.value_counts().rename("n").reset_index()
              .sort_values(GROUP_COLUMNS, ignore_index=True))
    print("\nCounts by survey, class, u cut, Galactic cap and zWarning:")
    print(counts.to_string(index=False))

    if args.counts:
        mismatched = compare_counts(counts, args.counts, parts.keys())
        if len(mismatched):
            errors.append("counts differ from the counts query:\n" + mismatched.to_string(index=False))
        else:
            print(f"\nCounts match the counts query exactly for part(s) {sorted(parts)}.")

    report(errors, warnings)
    if errors:
        print("\nManifest not written; fix the errors above first.")
        sys.exit(1)
    missing_parts = sorted(ALL_PARTS - set(parts))
    if missing_parts:
        print(f"\nAll checks passed for the parts present. Part(s) {missing_parts} still to come; "
              "the manifest is written once all three are in.")
        return

    manifest = {
        "parts": [
            {
                "part": number,
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
                "rows": int((df["_part"] == number).sum()),
            }
            for number, path in sorted(parts.items())
        ],
        "rows": len(df),
        "columns": EXPECTED_COLUMNS,
        "downloaded": args.downloaded,
        "checked": date.today().isoformat(),
        "query_file": QUERY_FILE.relative_to(REPO_ROOT).as_posix(),
        "query_sha256": sha256_of(QUERY_FILE) if QUERY_FILE.exists() else None,
        "counts": counts.to_dict(orient="records"),
    }
    manifest_path = args.data_dir / "dr18_spectra_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=int), encoding="utf-8")
    print(f"\nManifest written to {manifest_path}")


def report(errors, warnings):
    for w in warnings:
        print(f"\nWARNING: {w}")
    for e in errors:
        print(f"\nERROR: {e}")


if __name__ == "__main__":
    main()
