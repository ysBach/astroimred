# Changelog

For details, examples and migration notes, see [CHANGELOG_FULL.md](https://github.com/ysBach/astroimred/blob/main/CHANGELOG_FULL.md).

## 0.5.0 - 2026-12-02

### Breaking

- `phot.apphot_annulus`: a `Quantity` error is converted to the image unit. A unit that
  does not convert (for example electrons for an ADU image) raises `UnitConversionError`.
- `phot.polarimetry`: `calc_stokes`, `correct_eff` and `LinPolOE4` take `p_eff` and
  `dp_eff` as fractions, also in percent mode.
- `imutil.bin_ccd` raises `ValueError` for a WCS with SIP or lookup-table distortion.
- Require `reducers>=0.5.0`.

### Changed

- `reduction.crrej` is about 20 times faster with `sepmed=False`. Masks and cleaned
  values do not change.

### Fixed

- `phot.photometer` squares error maps in at least float64. `phot.apphot_annulus` converts
  variance and inverse-variance uncertainties to standard deviations.
- `phot.calc_pol_r`: an array `pol` with a scalar `dpol` no longer raises. `dpolr` uses
  `dthr`. With `dsuntargetpa=0` (the default), results do not change.
- `reduction` calibration steps subtract integer frames without wrap-around. They accept
  array masters and a zero exposure time.
- `imutil.imcombine`: `offsets="wcs"` compares the same pixel in both images. Output
  `CRPIX` and `LTV` follow the trim section and the offsets.
- `imutil.bin_ccd` rebins the WCS, the mask and the uncertainty.

## 0.4.1 - 2026-11-12

Includes every 0.4.0 change and the comet enhancement work. Module names are relative to `astroimred`.

### Breaking

- `phot.apphot`, `phot.radprof`: `apsum_err` and `radcum_profile` weight `error**2` by `w**2`,
  not `w` (`w`: pixel-overlap weight). Before, they overestimated small apertures.
- `phot.apphot`: `srcsum_err` is `sqrt(apsum_err**2 + (apsum_npix * dsky)**2)`. Before, it
  counted sky noise twice and omitted the sky-estimate error.
- `phot`: `sky_fit` and `apphot_annulus` add `dsky`, the standard error of `msky`.
  `radial_profile` adds `dpix`.
- `imutil.imcombine`: zero/scale/weight statistics exclude masked and non-finite pixels.
  Empty sections raise `ValueError`. Callables receive `NaN`.
- `imutil.imcombine`: explicit uncertainty extensions and non-default uncertainty types
  raise `NotImplementedError`. Weighted non-mean modes raise `ValueError`.
- `imutil.imcombine`: a memory budget below the retained outputs raises an error instead
  of underestimating memory needs.
- Require `astro-ndslice>=0.4`, `astroapers>=0.2.0`, `imcombiners>=0.1.2` and `reducers>=0.4.0`.

### Added

- `viz`: `enhance_rho`, `azimuthal_normalize`, `azimuthal_renormalize`, `annular_normalize`,
  `radially_variable_filter` and `larson_sekanina` replace the external CometCIEF programs.
- `viz.enhance`: `enhance_rho(power=...)` accepts any radial power. Statistics can use sigma
  clipping. The normalize functions accept `return_stats=True`.
- `viz.data`: bundled CometCIEF sample with a runnable tutorial.
- `imutil.imcombine`: opt-in rejection flags, FITS flag output and Euclidean growth across
  chunks. Only algorithm rejections grow, not input masks or threshold exclusions.
- `fitsmgmt.table`: `fits_summary(output_format=...)` exports CSV or Parquet.

### Changed

- `imutil.imcombine`: explicit weights apply to mean FITS combinations, including masked,
  rejected, offset and chunked inputs.
- `imutil._util_fits`: metadata reads no longer load pixels. Partial reads support scaled
  and unsigned FITS. Reads treat integer `BLANK` as missing. CCDData shape comes from its data.
- Performance: `phot.apphot` computes the variance once per call. `imutil.imcombine` uses
  fewer temporary arrays.
- Allow photutils 3 (`photutils>=2.0,<4.0`).

### Fixed

- `phot.polarimetry`: fix the Stokes `u` offset in `correct_off` and the error propagation
  in `correct_eff` and `correct_pa`.
- `phot.growth`: in `profile`, the integrated Moffat profile uses `width`.
- `phot.center`: `find_center_2dg` raises `ValueError` when the cutout has no source. With
  `sky_annulus=...`, it no longer fails with astroapers 0.2.0.
- `phot.background`: in `sky_fit`, the mode no longer overflows when mean and median are
  both `8e307`.
- `imutil.imstat`: `errormap` uses `(D*s_F/F**2)**2` for the flat error (`D`: pre-flat
  signal, `F`: flat, `s_F`: flat error). It clips negative signal to zero only in the Poisson term.
- `imutil.imstat`: `give_stats` accepts masked integer data and sections of different sizes.
  It raises `ValueError` when no finite unmasked pixel remains.
- `imutil.imcombine`: full and chunked runs agree, so the memory budget no longer changes
  calibrated results. `full=True` requests diagnostics from imcombiners.
- `_core.numeric`: in `wvg` weighted means (also `cenfunc="wvg"`), scalar uncertainties apply
  to all values, arrays broadcast, and a 1-D uncertainty along `axis` works as in `numpy.average`.

## 0.4.0 - 2026-11-12

Released by mistake before the comet enhancement work was merged. See 0.4.1,
which includes every 0.4.0 change. Sorry for the confusion.

## 0.3.0 - 2026-06-18

- Migrated aperture photometry and image combination to the `astroapers` and `imcombiners` backends; deprecated `combutil`.
- Added linear WCS helper functions (`local_cd_matrix`, `make_linear_wcs`, `make_zoomed_wcs`).
- Performance improvements: cached regex, `fitsio`-preferred I/O, and perf for `bin_ccd` and `sep`-based extraction.
- Unified logging across the package.
- Large-scale internal reorganization and type-hint cleanup.
- [breaking] Removed FWHM-based aperture initialization.

## 0.2.0 - 2026-05-07

- Bumped to v0.2.0.
- Python >=3.11 and Astropy >=7.0. Some type hints and Astropy-affiliated dependency floors were updated accordingly.
- Renamed `make_summary` to `fits_summary` and added `.parq`/`.parquet` summary output.

## 0.1.1 - 2026-05-07

- Bumped to v0.1.1.
- Fixed minor typos in comments and docstrings.
- Replaced diagnostic `print` calls and non-deprecation warnings with package logger calls.
- Added small neutral type hints and formatting/import cleanup.

## 0.1.0 - 2026-05-07

- Initial port of FITS management utilities from `ysfitsutilpy` and lightweight visualization helpers from `ysvisutilpy`.
