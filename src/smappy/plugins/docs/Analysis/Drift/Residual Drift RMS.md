---
version: "1"
covers: [smappy.plugins.residual_drift.measure, smappy.rcc._solve]
---

## Measurement

Run on the corrected coordinates of a fixed structure. Select one acquisition
and the desired layer, filters and ROI. External corrections are supported even
when their history is unavailable. The plugin reads the selected ungrouped
localizations and returns a measurement in nm.

Report **RCC-estimated residual displacement RMS** together with the window
width in frames, render pixel size and search radius. Each point is an RCC
estimate at the centre of an equal-duration window spanning the selected
frame range. Assuming constant frame time, each window gets equal time weight.
For each axis, subtract the arithmetic mean of these points, then take the
square root of their mean square (population denominator). The XY and XYZ
values are the Euclidean norms of the corresponding axis RMS values.

The estimate includes registration noise and motion of the structure.
Within-window motion is unresolved. Independent fiducials or known ground
truth are needed to validate absolute drift error.

## Quality checks

Each window must contain at least 50 localizations. This is a screening floor.
Every pair must have an interior peak. Outside a three-bin neighbourhood,
the peak height above the median must exceed three background standard
deviations and 1.05 times the strongest competing height. Median pairwise
disagreement with the fitted shifts must be at most two bins per axis.
These checks are heuristics. A repetitive or changing structure can still
give a consistent false shift.

The axial pass uses finite Z coordinates, aligns the lateral tile positions,
and includes zero lag when correlating Z histograms in 200 nm tiles.
An unsupported axial estimate leaves Z and XYZ unavailable. A failed XY
estimate stops the measurement. Inspect the selection and window counts
when reducing the number of windows or adjusting the search radius.

## Parameters

### n_timepoints
Number of equal-duration windows. Fewer windows collect more signal per image.

### pixelsize_nm
XY histogram pixel width in nm.

### max_drift_nm
XY search radius for the displacement between any two windows, in nm.
Choose 4 to 512 render pixels.

### z_pixelsize_nm
Bin width of the axial histograms in nm.

### axial_max_drift_nm
Axial search radius in nm. Choose 4 to 512 axial bins.

### csv_path
Optional CSV filename. Each row gives one window centre, XY count and
centred displacements, with full-precision RMS values and analysis settings.

### png_path
Optional PNG filename for the residual displacement plot at 300 dpi.
