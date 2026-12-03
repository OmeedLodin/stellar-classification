-- Object counts for the rebuilt SDSS DR18 dataset.
--
-- Run this before dr18_spectra.sql, in CasJobs with the DR18 context. It gives
-- the size of the full extraction and how many objects fall in each training
-- and test group, so the set sizes can be chosen before anything is downloaded.
--
-- Groups:
--   survey      sdss + segue1 (SDSS-I/II) for training; boss + eboss for the
--               different-programme test set
--   u_cut       bright (u < 19.6, the original sample's limit), faint, or
--               missing (-9999 placeholder)
--   cap         NGC or SGC, from the sign of the Galactic latitude b. The SGC
--               is held out as the sky-region test set.
--   zwarning_ok 1 when zWarning = 0 (no known problem with the redshift fit)
--
-- sin(b) uses the J2000 position of the north Galactic pole,
-- ra = 192.85948 deg, dec = 27.12825 deg.
--
-- SpecObj only holds sciencePrimary spectra (one best spectrum per object), and
-- PhotoObj only holds primary photometry, so repeat observations are already
-- removed. If Quick mode times out, submit it as a job instead.

SELECT
    survey,
    class,
    u_cut,
    cap,
    zwarning_ok,
    COUNT(*) AS n
FROM (
    SELECT
        s.survey,
        s.class,
        CASE
            WHEN p.u = -9999 THEN 'missing'
            WHEN p.u < 19.6 THEN 'bright'
            ELSE 'faint'
        END AS u_cut,
        CASE
            WHEN SIN(RADIANS(p.dec)) * SIN(RADIANS(27.12825))
               + COS(RADIANS(p.dec)) * COS(RADIANS(27.12825))
                 * COS(RADIANS(p.ra - 192.85948)) > 0
            THEN 'NGC'
            ELSE 'SGC'
        END AS cap,
        CASE WHEN s.zWarning = 0 THEN 1 ELSE 0 END AS zwarning_ok
    FROM SpecObj AS s
    JOIN PhotoObj AS p ON p.objID = s.bestObjID
    WHERE s.survey IN ('sdss', 'segue1', 'boss', 'eboss')
) AS grouped
GROUP BY survey, class, u_cut, cap, zwarning_ok
ORDER BY survey, class, u_cut, cap, zwarning_ok
