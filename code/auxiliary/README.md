# Auxiliary experiment code

This directory contains the source-only drivers for the additional checks reported during development.

- `single_view_validation` contains the earlier 18-scene validation and baseline checks.
- `view_conditioning` contains the view-conditioning and two-view comparisons.
- `lascomp` contains the LaS-Comp adapter, input preparation and result comparison scripts. The upstream project is identified in `UPSTREAM_README.md`.
- `surface_quality` contains surface-quality diagnostics and controlled resampling experiments.
- `chair_offcan` contains the Exe-Chair and Off-Can geometry checks.
- `selection_review` contains the frozen selection and Ogre review scripts.

The auxiliary scripts read experiment inputs and references from paths supplied by the user. They are not required for the main frozen replay.
