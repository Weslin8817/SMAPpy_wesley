---
version: "3"
covers: [smappy.calibrate.sequential_input.pair_files, smappy.calibrate.sequential_input.read_stack, smappy.io.nd2_beads.read_stack, smappy.calibrate.sequential.landmarks, smappy.calibrate.sequential.fit_map, smappy.calibrate.sequential.calibrate_pairs]
---

## Calibrating two sequential acquisitions

In Localize, press **Open** on **Sequential 3D-2C PSF Calibration**. Choose the 647 and 561 single-channel Z stacks together in **paired image stacks**, or choose their directory. A selection can mix Nikon ND2, multipage TIFF, ImageJ TIFF, OME-TIFF, Micro-Manager stacks and NDTiff acquisitions. **Search subdirectories** is on by default. Select an NDTiff folder, its index or a member TIFF. Micro-Manager continuations count as one acquisition. The acquisition or enclosing folder name identifies the channel and field, for example `beads-647-003.nd2` with `beads-561-003.ome.tif`. Each pair must show the same beads through the same camera window. DCIMG and quadrant MAT scans belong to the default [PSF calibration](plugin:Localize/PSF calibration) window's 4Pi mode.

Press **Load stacks**, then open **Acquisitions** to check the field assignments, dimensions, pixel size and objective step. The reader brings descending scans into increasing objective Z. It checks the physical positions, preferring the Nikon event table. If only a relative Z series or the programmed Z loop is available, both colours of that field must share the same physical home. Uneven or nonmonotonic scans require review. Select the other complete pairs to leave such a field out.

Open **microscope** to see the effective sample-plane pixel size of the first 647 stack. Leave the settings on **auto** to use SMAPpy's camera and microscope databases and each acquisition's metadata. Select a microscope preset or unlock the fields to enter the X and Y pixel sizes in **µm**. Entering X alone sets square pixels. These overrides apply to both colours and all fields. **Acquisitions** lists the scale source for each acquisition. Use the same effective X and Y sizes when localizing the movie.

The microscope fields also show conversion (e-/ADU), offset (ADU) and EM gain for the first 647 stack. Acquisitions lists them for each acquisition. These values describe the readout and may be left unknown for bead-average calibration. Manual camera overrides apply to every selected acquisition.

The XY scale determines bead distances and the registration in nm. The spline shape comes from the measured bead images and the Z step comes from the objective scan. This empirical method requires no numerical aperture, refractive index or emission wavelength. Each spline records the resolved microscope and EM readout state when known, so SMAPpy can compare them with the movie during localization.

For a confirmed single Z sweep recorded as ND2 time frames, enable **read ND2 T axis as Z**. Acquisitions reports the direction and Z spacing source for each mapped channel. If the file lacks Z geometry, enter the acquisition **Z step** in nm per plane. Select **descending scan** in advanced settings if those frames run from high to low objective Z.

For TIFFs that lack a physical scale, enter **TIFF pixel size** (nm per square pixel) and the bead **Z step** (nm per plane) as needed. For an ordinary TIFF or OME/ImageJ export with spacing alone, pages are assumed to run from low to high objective Z. Select **descending scan** for the opposite acquisition order. Recorded plane positions determine the order when present. When one file has absolute stage coordinates and its partner only relative spacing, use **shared first plane** only if the first acquired planes were at the same objective height. This establishes the missing relative origin.

Choose the bead box, detection and rejection settings as in the bead-average method of **PSF calibration**. The plugin detects and selects beads independently in each channel, pools its fields, and aligns the bead volumes to build one spline per channel. The calibration reads one full field at a time and retains bead crops for the pooled average. The two channels are processed in turn.

On **Stacks**, browse the two channels side by side. Changing fields or objective Z on either side takes the other side to the same field and its nearest recorded plane. The labels give each actual Z position. Draw include or exclude regions in camera pixels on either image. The region applies to both channels and all fields.

**Detect beads** rings and numbers the candidates. Click a ring to select its row in **Beads**. Click a field, channel, bead ID or coordinate in the table to return to its image. Clear **Use for spline** to exclude that bead from its spline and registration. Clear only **Use for map** to keep it available for the spline. Brightness, region and alignment checks still apply. The status after calibration identifies accepted and rejected beads and the map inliers and outliers.

Choose an output directory and press **Calibrate**. It uses the reviewed detections, or detects automatically on the first run. The filenames can be changed under the advanced settings. Existing files require the **replace existing calibration files** setting. The result shows both PSFs, accepted bead counts and per-axis residuals by field.

**Open calibration…** opens one saved file at a time. A single-channel spline opens in a slice viewer with XY, XZ and YZ views. A native transformation opens with its matrix, metadata and any saved registration diagnostics. Neither operation needs the partner files or the original stacks. After a successful calibration, **Use in Sequential fitter** fills both channel calibration paths and the transformation in the pinned Sequential Spline 3D 2C fitter and enables registration.

Scripts and batch runs can still use the plugin directly with automatic bead selection.

## Coordinates and quality

The map takes fitted **561 XYZ in nm into the 647 reference frame**. XY uses the recorded image's pixel centres. Each spline reports emitter Z increasing opposite the objective scan. The bead alignment shifts and the two spline origins give the predicted fitted positions at a common physical objective plane within each field.

Only pairs with a unique partner in both directions inside the XY pairing radius contribute. The radius must cover the expected unregistered colour displacement. At least three pairs are required. Six or more well-spread pairs can support an XY affine fit. Sparse or nearly collinear positions support a translation. Bead outliers are rejected before the final map.

The measured objective step sets both Z scales. Coverslip beads support testing a constant relative Z offset. With at least three matched fields the plugin checks the offset by leaving out one field at a time, weighting each field equally. If the offset fails to reduce that RMS it saves an identity axial component and reports the candidate offset and both errors. With fewer fields the offset is the median paired difference and has no cross-field check. Residuals describe registration at the measured beads. Motion between calibration exposures and depth-dependent effects can also contribute.

Both spline HDF5 files work individually in [Spline 3D](plugin:Localize/Spline 3D). Their native diagnostics retain bead IDs, selection reasons, shifts, residuals, source paths and Z grids. The transformation file contains a native affine and a `registration` group with field and bead IDs, source and target coordinates, the inlier mask, and per-pair XYZ residuals before and after the map. Use the three files together in [Sequential Spline 3D 2C](plugin:Localize/Sequential Spline 3D 2C).
