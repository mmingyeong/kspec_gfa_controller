# kspec_gfa_controller

![Versions](https://img.shields.io/badge/python-3.9+-blue)
![Ruff](https://github.com/mmingyeong/kspec_gfa_controller/actions/workflows/ruff.yml/badge.svg)
[![Documentation Status](https://readthedocs.org/projects/kspec-gfa/badge/?version=latest)](https://kspec-gfa.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/github/mmingyeong/kspec_gfa_controller/graph/badge.svg?token=DDBX989XZ2)](https://codecov.io/github/mmingyeong/kspec_gfa_controller)
[![tests](https://github.com/mmingyeong/kspec_gfa_controller/actions/workflows/tests.yml/badge.svg)](https://github.com/mmingyeong/kspec_gfa_controller/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25557482.svg)](https://doi.org/10.5281/zenodo.25557482)

# kspec_gfa_controller

KSPEC-GFA control software for **guiding**, **focusing**, and **image acquisition** during KSPEC observations.  
It communicates with **seven Basler ace 2 Pro (a2A5328-4gmPRO)** guide cameras via **pypylon** and provides a unified command-style interface for the K-SPEC ICS.

## Hardware (summary)
- 7 × Basler ace 2 Pro (Sony IMX540 mono CMOS, SDSS r-band)
- Plate cameras: Cam1–Cam6, Finder camera: Cam7
- Typical operation: 4×4 binning during observations

## Core capabilities
- Centralized control of the GFA camera system (single / multi-camera)
- Configurable image acquisition (exposure time, binning, transport settings)
- Astrometry-based offset computation and image-quality estimation (FWHM)
- Monitoring/diagnostics (status, ping, camera parameters)
- Fault detection with safe stop / error reporting to the ICS

## Command-style API (implemented)
- `status` — camera operational status
- `ping` — network connectivity check
- `cam_params` — camera configuration/parameters
- `grab` — capture image(s) from selected camera(s)
- `guiding` — full pipeline: acquisition → astrometry → offset + FWHM
- `shutdown` — close sessions and terminate safely

## Installation
Clone the repository:

```console
git clone https://github.com/mmingyeong/kspec_gfa_controller.git
```

## Notes

This project uses pypylon as the middleware to communicate with Basler cameras and is designed to interface with the K-SPEC ICS through a minimal, unified set of operations.

### Catalog RA units

`catalog_matching.fields.ra_unit` explicitly overrides the catalog RA unit:
use `"deg"` for decimal degrees or `"hour"` for decimal hours (converted by 15).
The shipped configuration sets `"deg"`, matching the Astrometry.net catalogs,
including older `combined_star.fits` files without column units.

If the key is omitted, `null`, or blank, the guider requires the selected RA
column's FITS `TUNIT`: `deg`/`degree`/`degrees` or
`h`/`hr`/`hour`/`hours`/`hourangle` (case insensitive). Missing or unsupported
metadata raises an error; invalid nonblank configuration also raises an error.
RA numeric ranges never determine units. An explicit override can correct bad
metadata; conflicting metadata produces a warning. DEC remains in degrees.
For an external hour catalog, set `"hour"` or remove the default override and
supply hour-angle column metadata.

The acquisition path (`gfa_actions`/`gfa_controller` → `gfa_img`) stores supplied
RA/DEC in raw image headers without conversion. `GFAAstrometry.astrometry_raw`
passes those values to `solve-field`, which writes `.corr` and a solved `.new`
image (renamed `astro_*.fits`). The repository's 18 observation `.corr` files
label `index_ra`, `field_ra`, and their DEC columns as `degrees`; the solved
WCS uses `CUNIT1=CUNIT2='deg'`. Raw-header sexagesimal RA is a separate input
convention: session comparison parses numeric RA as degrees and sexagesimal RA
as hour angle. `gfa_getcrval` also forwards the raw-header coordinates to the
solver and returns solved CRVAL values.

`ensure_astrometry_ready` normally merges this run's `.corr` files, with
existing-file glob/rebuild paths for reuse. `build_combined_star_from_corr`
now carries the original `TUNIT` strings through the table merge and writes
them back to the output HDU (wrapping the data array alone discarded them).
This also preserves nonstandard solver labels such as `degrees` and `pixels`.
It rejects differing column units
before stacking; normalize inconsistent inputs before merging. The guider
loads decimal RA into degrees, uses radians for angular selection, projects
degrees through the solved WCS, and derives offsets in arcseconds. Catalog
`ra_unit` affects only catalog RA, not raw headers, DEC, or solved WCS.

For existing observation configurations with no `ra_unit` and a unitless merged
catalog, explicitly add `"ra_unit": "deg"` under `catalog_matching.fields`, or
rebuild the catalog from the original degree-labelled `.corr` files. Rebuild
explicitly when reusing existing astrometry outputs (`star_catalog_force=True`);
ordinary reuse does not automatically regenerate the catalog.
