-- Extraction for the rebuilt SDSS DR18 dataset, in three parts.
--
-- Pulls sciencePrimary spectra with their photometry for exactly the objects
-- the training set and the four test sets are drawn from. Each test set
-- differs from the training data in one way only:
--
--   part 1  SDSS-I/II (sdss, segue1), u < 19.6, north Galactic cap
--           -> training pool and the same-selection test set
--   part 2  SDSS-I/II, u >= 19.6, north Galactic cap
--           -> faint test set
--   part 3  BOSS/eBOSS (boss, eboss), u < 19.6, north Galactic cap
--           -> different-programme test set
--           plus SDSS-I/II, u < 19.6, south Galactic cap
--           -> sky-region test set
--
-- Objects outside these groups (e.g. faint BOSS objects) would differ from the
-- training data in two ways at once, so they are left out. Objects with the
-- u = -9999 placeholder are left out too; they would be dropped anyway (D-10).
-- No zWarning cut is made: the training data may use flagged labels, and the
-- test sets are cut to zWarning = 0 in code.
--
-- The data is split into parts because MyDB is limited to 500 MB.
--
-- How to run (CasJobs, DR18 context), once per part:
--   1. Set @part below to 1, 2 or 3.
--   2. First time only: column check. Run it in Quick mode with SELECT TOP 10
--      and the INTO line removed. A wrong column name fails here, in seconds.
--   3. Submit. The result goes to the table dr18_spectra in MyDB.
--   4. Export dr18_spectra from MyDB as CSV and save it as
--      data/dr18/dr18_spectra_part<N>.csv.
--   5. Delete the dr18_spectra table in MyDB before running the next part.
--   6. When all three parts are saved, run src/check_dr18_export.py.
--
-- Notes on columns:
--   - specObjID is cast to text. For BOSS/eBOSS plates it can be larger than
--     the biggest 64-bit integer, which is part of how the original file lost
--     its IDs.
--   - u, g, r, i, z are model magnitudes, as in the original sample.
--   - redshift is kept for the labelled side experiment and for analysis only;
--     it is never a feature by default.
--   - photo_type is the imaging pipeline's own star/galaxy call. It is kept
--     for comparison, not as a feature.
--   - -9999 placeholders in other columns are left as they are; cleaning
--     happens in code.
--
-- The Galactic cap comes from the sign of sin(b), using the J2000 position of
-- the north Galactic pole (ra 192.85948, dec 27.12825), the same expression as
-- in sql/dr18_counts.sql.

DECLARE @part int = 1;

SELECT
    -- identifiers
    p.objID,
    CAST(s.specObjID AS varchar(20)) AS specObjID,

    -- position and observation
    p.ra, p.dec,
    p.run, p.rerun, p.camcol, p.field,
    s.plate, s.mjd, s.fiberID,
    s.survey, s.programname,

    -- model magnitudes and their errors
    p.u, p.g, p.r, p.i, p.z,
    p.modelMagErr_u, p.modelMagErr_g, p.modelMagErr_r, p.modelMagErr_i, p.modelMagErr_z,

    -- PSF magnitudes
    p.psfMag_u, p.psfMag_g, p.psfMag_r, p.psfMag_i, p.psfMag_z,

    -- Petrosian quantities
    p.petroRad_u, p.petroRad_g, p.petroRad_r, p.petroRad_i, p.petroRad_z,
    p.petroFlux_u, p.petroFlux_g, p.petroFlux_r, p.petroFlux_i, p.petroFlux_z,
    p.petroR50_u, p.petroR50_g, p.petroR50_r, p.petroR50_i, p.petroR50_z,
    p.petroR90_u, p.petroR90_g, p.petroR90_r, p.petroR90_i, p.petroR90_z,

    -- exponential-fit axis ratio
    p.expAB_u, p.expAB_g, p.expAB_r, p.expAB_i, p.expAB_z,

    -- Galactic dust extinction per band (magnitudes)
    p.extinction_u, p.extinction_g, p.extinction_r, p.extinction_i, p.extinction_z,

    -- photometry quality
    p.type AS photo_type,
    p.clean,
    p.flags,

    -- spectroscopic label and quality
    s.class,
    s.subClass,
    s.z AS redshift,
    s.zErr,
    s.zWarning,
    s.snMedian

INTO mydb.dr18_spectra
FROM SpecObj AS s
JOIN PhotoObj AS p ON p.objID = s.bestObjID
CROSS APPLY (
    SELECT CASE
        WHEN SIN(RADIANS(p.dec)) * SIN(RADIANS(27.12825))
           + COS(RADIANS(p.dec)) * COS(RADIANS(27.12825))
             * COS(RADIANS(p.ra - 192.85948)) > 0
        THEN 'NGC'
        ELSE 'SGC'
    END AS cap
) AS g
WHERE
    (@part = 1
        AND s.survey IN ('sdss', 'segue1')
        AND p.u < 19.6 AND p.u <> -9999
        AND g.cap = 'NGC')
 OR (@part = 2
        AND s.survey IN ('sdss', 'segue1')
        AND p.u >= 19.6
        AND g.cap = 'NGC')
 OR (@part = 3
        AND p.u < 19.6 AND p.u <> -9999
        AND (   (s.survey IN ('boss', 'eboss') AND g.cap = 'NGC')
             OR (s.survey IN ('sdss', 'segue1') AND g.cap = 'SGC')))
