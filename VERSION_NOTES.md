# Version notes

This is an archive of the existing analysis outputs and code, not a claim of independent field validation or fully automated end-to-end reproduction. Raw input rasters are obtained separately from their original providers.

- Scripts 29, 32a and 32b contain the earlier Kaplan–Meier censoring rule. Script 35 contains the corrected rule used for the final recovery estimates. Script 36 contains area weighting and historical-cover checks.
- Some robustness outputs retain the earlier severity proxy. These are diagnostic outputs and must not be confused with the immediate dNBR analysis. Consult the individual report headers.
- The code uses WorldCover 2020 with an ESRI 2025 built-up exclusion, vegetation-index years 2003–2025, and controls unburned through the focal fire year plus three. Exact sample definitions are given in the source scripts.
- Spectral recovery is threshold-dependent and is not a measurement of ecosystem composition or structural recovery. The land-cover mask can exclude permanent historical losses.
- Local input/output paths are retained in the archived scripts and must be configured before use. Reproduction requires the underlying rasters and compatible geospatial dependencies; uploading the archive does not re-run or validate every computation.
