# FINPML fixtures

Simulated block-MAR data and outputs generated 2026-11-23 from the
author's FINPML paper probe `mle_growth.R` (external to this repository).
The first data column is fully observed. The indicator applies to the
remaining three columns. Knots use type-7 quantiles of standardized U.
V is standardized on the complete rows, with sample standard deviations.

Compare positive-radius fits at their recorded multipliers. The reference
interpolates its roughness path, so its nominal radii are approximate.
Coefficients are flattened column-major from a K-by-9 array. The last six
columns represent the lower column-major triangle of precision.
Gamma is the centered N-divisor covariance of the casewise influence
in mean-then-lower-column-major covariance order.
