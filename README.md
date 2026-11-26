# Post-fire recovery of forests and maquis in eastern Algeria (2001-2025): analysis code

Python scripts for the manuscript by Mohamed Gana. Companion to the manuscript “Rapid spectral recovery with a persistent slow tail after wildfires in forests and maquis of north-eastern Algeria, 2001–2025”.
Derived data tables, patch-level results, figures and supplementary files are archived on Zenodo: https://doi.org/10.5281/zenodo.24569257

## Study in brief
Fire patches 2006-2022 (MODIS MCD64A1) in seven wilayas of north-eastern Algeria (Skikda, Jijel, Annaba, El Tarf, Guelma, Souk Ahras, Bejaia). Recovery is the control-adjusted ratio of annual p90 NDVI / NBR (MYD13Q1) to the pre-fire baseline; recovered = ratio >= 0.90 in two consecutive years. Kaplan-Meier analysis, cluster-robust and bootstrap inference, equivalence tests, separately measured immediate severity (dNBR/RdNBR), climate and land-cover checks, Landsat validation.

## Layout
- Scripts in the repository root: 20-36 (run in numerical order) and Windows launchers `Run_*.bat`.
- `35_Final_checks.py` contains the corrected Kaplan-Meier censoring rule (non-recovered patches censored at last observed year minus 1) used in the manuscript. Scripts 29, 32a and 32b still use the older rule.

## Inputs (not included; public products)
MODIS MCD64A1 and MYD13Q1, CHIRPS, TerraClimate, Hansen Global Forest Change, ESRI 10 m land cover, Dynamic World, ESA WorldCover 2020, Landsat Collection 2. Edit the input paths at the top of each script (e.g. `MODIS_ROOT`).

## Requirements
Python 3 with the packages in `requirements.txt` (the original runs used the ArcGIS Pro Python environment on Windows).

## License
Code: MIT (see `LICENSE`). Data on Zenodo: CC-BY-4.0.


Code repository: https://github.com/ganamohammed-ai/algeria-postfire-spectral-recovery

Please read VERSION_NOTES.md for the distinction between final and earlier diagnostic analyses.

Archive DOI: https://doi.org/10.5281/zenodo.24569257
