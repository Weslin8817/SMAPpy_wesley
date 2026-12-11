---
version: "2"
covers: [smappy.plugins.sequential_fit.SequentialFit, smappy.plugins.sequential_fit.SequentialModel.intervals, smappy.plugins.sequential_fit.prepare, smappy.plugins.sequential_fit.label_block]
---

## Fitting a sequential movie

Open one completed single-channel Nikon TYX ND2. The two colours occupy different **time intervals** in the same recorded image. Choose the camera and check its offset, photon conversion and EM gain as for [Spline 3D](plugin:Localize/Spline 3D). Use the same optical settings, pixel size, image orientation and binning as the bead scans.

The movie can use a smaller camera window wholly inside each bead image. The fitter calculates each channel's crop offset from the recorded movie and bead sensor windows. For older sequential calibration files it reads the original ND2 paths saved in the spline diagnostics. Cropped fitting requires both window origins.

In **647 channel** and **561 channel**, enter the first frame and the exclusive end frame. For a 30,000-frame movie with the colour switch halfway through, use `[0, 15000)` and `[15000, 30000)`. Frame 14999 then belongs to 647 and frame 15000 to 561. Either channel may come first. The form checks the ranges against the actual frame count. Enable **skip unassigned frames** for a deliberate gap or a partial fit. Overlapping or empty ranges cannot be fitted.

Choose a spline for each channel. For chromatic correction, tick **Apply transformation** and select the **561 to 647 transformation** from the same [Sequential 3D-2C PSF Calibration](plugin:Localize/Sequential 3D-2C PSF Calibration) run as both splines. This option defaults to on so saved configurations with a selected map still apply it. Clearing the checkbox or leaving the file empty fits both channels in their native coordinates. **Preview** shows detection and spline fits on the original camera image for the selected global frame.

Press **Run**. Each interval uses its own single-channel Spline 3D engine. When correction is enabled and a map is supplied, each 561 localization is mapped once before the block is streamed to the display and written. The standard localization HDF5 stores both channels in chronological order. Use `channel` (1 for 647, 2 for 561) or `wavelength_nm` (647 or 561) to filter or render the colours separately.

The `frame` column keeps the original zero-based movie index. When HDF5 metadata records `chromatic_correction_applied=true`, both channels' XYZ coordinates use the 647 reference and the metadata includes the transformation and its axial validation. A value of `false` means each channel's XYZ comes directly from its spline fit. Candidate peaks retain their original camera positions. Photon counts, background and per-fit precision are the native measurements. Registration uncertainty is available from the bead residuals. Both modes record the spline provenances, intervals and per-channel counts.
