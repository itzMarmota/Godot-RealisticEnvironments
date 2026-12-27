# Whitecaps, ship wakes and interactive waves

[简体中文](ocean-foam-roadmap.zh-CN.md) · Engineering proposal based on the working tree including the curling bow sheet and landing feedback. Targets below are provisional.

Calibrate visible foam area first. Then change whitecap formation and wake transport. Evaluate the boat response independently. Keep the spectral ocean, dispersive local waves and 3D hull fluid. They need a common convention for event location and time. Changing foam brightness or lifetime should never change the motion of a boat.

## Implementation status

P0, P1, P2, P3.1 and P3.2 have been implemented. See [replay and validation](foam-replay.md) for the current controls and results. The baseline and original plan below record the pre-change behavior. P2 detects growing compression per band. A combined-displacement reference and full patch tracking remain validation work. P3.1 replaces footprint filling with waterline flux and discrete landings. P3.2 uses two depth classes of submerged air with diffusion, exchange and optical scattering. The rates are visual approximations.

P3.3 and P3.4 now use a wet film with conservative transport, separate velocity and material offset, and tangent projection against the displaced sea. Resolved shear is supplemented by an approximate model of alternating stern vortices. See the replay guide for tests and remaining limitations. P4 remains independent of foam. Full 3D bubble coupling is an optional later experiment.

## Baseline

![Current straight run](images/foam-baseline.png)

| Interaction coverage, view 18 | Height, view 16, red crests and green troughs |
|---|---|
| ![Strip of persistent foam](images/wake-coverage.png) | ![Diverging waves](images/wake-height.png) |

Adjacent frames 598, 599 and 601 from one run in `demo/ship_water_debug.tscn`. Godot 4.8 Forward+, RTX 4070 Ti, fixed 60 fps, 960×540, Rowboat, 8 m/s target, 10 m/s headwind. The boat reached about 7.12 m/s forward at frame 598. The smooth strip exists before lighting. Only locally breaking parts of the wave train should foam.

### Coverage

[`water.gdshaderinc`](../addons/gre_ocean_system/shaders/spatial/water.gdshaderinc) thresholds a weighted mix of fine, medium and wind-aligned detail. Bilinear sampling and mixing concentrate the uniform source texture around its mean. Opacity then depends on coverage again. The distant shader blends toward the input coverage, changing mean opacity with camera distance.

| Input area | Mean revealed at mip 0 | Near mixing weight | Distant mixing weight |
|---:|---:|---:|---:|
| 10% | 0.121% | 0.050% | 4.150% |
| 20% | 2.766% | 1.328% | 9.600% |
| 50% | 50.149% | 33.850% | 33.750% |
| 80% | 94.625% | 82.323% | 69.600% |

CPU reproduction of the shader equations with `foam_detail.png`, NumPy seed 1234, one million uniform positions within ±50 m, +Z wind, 3 m tile, intensity 1. Bilinear repeat at mip 0 versus the limit at detail LOD ≥4. Both include the current opacity function. These values measure mixing weights before lighting.

### Sources and motion

- [Each FFT band](../addons/gre_ocean_system/shaders/compute/fft_unpack.glsl) tests its own horizontal Jacobian J, stores a decaying scalar and shifts history in whole texels. Final shading adds the bands and interaction foam with saturation. Combined crests can be missed and overlaps double counted. Detail stays in rest coordinates.
- At frame 598 the sums of the four active bands' mean normal-map alpha values, interpolated between A and B, were **1.66%, 5.71% and 11.38%** at 5, 10 and 15 m/s. At 5 m/s the largest band contributed only 0.034 percentage points. Inspect short waves first. These are map statistics before overlap, projection, thresholding and lighting.
- [Wake foam](../addons/gre_ocean_system/shaders/compute/interaction_foam.glsl) maintains a speed-dependent minimum over the hull core and shoulders. It drifts with the mean water velocity and decays with an 8 s time constant. [Skimming particles](../addons/gre_ocean_system/shaders/compute/mpm_fluid.glsl) travel for up to 0.95 s without transferring horizontal momentum to persistent foam. At 6, 10, 15, 20, 25 and 30 m behind the boat centre in the 10 m/s run, widths above 0.25 coverage were **2.50, 2.50, 2.75, 2.50, 2.50 and 2.50 m**. Average over 1 m longitudinally on the 0.25 m rest grid. Track lateral second moments too, since decay narrows thresholded widths.

### Feedback

[Buoyancy](../addons/gre_buoyancy_system/buoyant_body.gd) reports immersion from probe heights. The [source pass](../addons/gre_ocean_system/shaders/compute/interaction_source.glsl) adds the difference in displacement profiles. [Propagation](../addons/gre_ocean_system/shaders/compute/interaction_evolve.glsl) follows finite-depth dispersion. Delayed samples that include the hull's own bulge and stern hollow affect both lift and the next source.

Natural waves always act on the boat. Interactive response defaults to zero. When enabled, [queries](../addons/gre_ocean_system/shaders/compute/surface_query.glsl) reconstruct water under the hull from a [rim](../addons/gre_ocean_system/ocean_surface_queries.gd) expanded by 30% or three cells, whichever is larger, and stretched astern. This may smooth passing waves from other boats. Soft limits on displayed height and slope do not bound internal wave energy.

In a 45 s Rowboat run at 480×270, fixed 60 fps, zero wind and zero base displacement, cruise was switched off at 9 s. Peak-to-peak vertical travel of the body origin follows.

| Response | Sheet and deck | 15–20 s | 25–30 s | 40–45 s |
|---|---|---:|---:|---:|
| 0 | Off | <0.01 mm | <0.01 mm | <0.01 mm |
| 0.5 | Off | 24.68 mm | 2.21 mm | 0.77 mm |
| 1 | Off | 48.39 mm | 4.92 mm | 1.56 mm |
| 1 | On | 48.39 mm | 4.93 mm | 1.57 mm |

The response decayed in this straight run. Retain the safeguard until tight turns, other hulls and delayed queries have been tested.

## Implementation and acceptance

### P0 · Repeatable diagnostics

Keep views 11, 16, 17 and 18. Add source isolation, active and residual foam, flow, final coverage and sampled buoyancy height. Lock seeds, time, camera and control inputs. Compare overhead, waterline and pullback videos. Record GPU median and P95 per pass, memory, query latency, water height and vertical velocity. Disable synchronous readbacks during profiling. Reproduce the tables and isolate each contributing source before tuning.

### P1 · Area and sheet contact

Separate area, opacity and lighting. Test per-mip calibrated thresholds on each detail scale followed by blending the revealed areas. Compare with a small distribution lookup for the mixed pattern. Return mean coverage once unresolved. Try `1 − ∏(1 − Cᵢ)` for independent sources and transfer active foam into residue without counting an event twice. Share coordinates and filtering with the [sheet foot](../addons/gre_ocean_system/shaders/spatial/fluid_surface.gdshader). Keep 3D projection off the water.

Hold source amounts fixed. For inputs 0.05–0.95 at LOD 0–5, target absolute mean area error ≤0.02 and exact endpoints. Check pullback brightness, landing seams and unchanged motion with foam off.

### P2 · Breaking and residual whitecaps

Use J to find candidates, then check increasing compression, crest location and wavelength. Limit repeated injection until compression relaxes. Compare against finite differences of combined near-field displacement. Separate the moving white edge from slower patches that perforate and stretch. Apply wind streaks weakly to old foam. Add subtexel drift without moving the slope samples. Test one band before allocating additional channels. Maintain linearly filterable areas and blend across the near-field boundary.

Check calm water, wind turns, spectrum crossfades and pause. After warm-up record 60 s at each baseline wind. Measure active area, residue, connected patch lifetimes and distance to crests. Target ≤10% relative difference in mean coverage at 30/60/120 fps, using absolute error near zero.

### P3 · Wake transport

Remove the continuous core stamp in stages. Source foam from incident flow, hull normals, immersion and stern separation. Include sideslip and turn rate. Use the same approximation for boats without local 3D simulation. Require actual propulsion position and thrust for propeller wash.

Feed weighted momentum and foam from returning water, side flow and deck drainage. Convert world to rest coordinates consistently and apply drift offsets only to the foam grid. Deck and MPM air deposits now use rest space. The approximate hull still uses the interaction wave footprint. Normalize by area and elapsed time, distinguishing impacts from continuous flux.

Keep whole-cell mean drift and transport only residual motion after removing drift and orbital motion already expressed by displacement. Test conservative fluxes with slope limiting and bounded substeps. Stretch detail along shear. Store weighted velocity separately and normalize after filtering. Only add a wider low-resolution history if the existing window clips long wakes.

Test drift, straight runs, S-turns, reverse and coasting on all three hulls. Measure foam amount, lateral variance, core and shoulder coverage and gaps at 1, 3 and 6 hull lengths. Look for lateral spreading and gaps before decay. Target <5% total amount error over 10 s with sources and decay off away from edges. Check continuity when the closest boat changes.

### P4 · Wave generation and response

1. Track hull displacement, deck runoff and particle impacts separately. In a fixed window record zero modes of height and velocity, modal energy, clipping and query age. Check whether local clipping upsets compensated impacts and whether negative deck impulses survive quantization. Balance ripple impulses separately from genuine changes in immersion. Keep dispersion and edge damping.
2. Replay fixed tracks A, B and A+B with a common window and nonlinear feedback disabled. Compare A+B minus A against B alone before soft limiting. At A's probes measure how the rim changes incoming amplitude, velocity and phase. This reference needs only sequential offline runs.
3. If the error warrants it, separate the background height used to generate waves from incident height used for lift. Retain actual pose changes. Calibrate a short-lived, pose-dependent estimate of local self-disturbance against single-hull runs. Correct height, slope and velocity together. Preserve old returning waves and incoming waves. Keep the rim and default response 0 until stability and accuracy tests pass.

At response 1 target ≤2 mm peak-to-peak motion at 40–45 s in the baseline. Run circles, crossing wakes, opposing ships, re-entry, slams, teleports, window moves and 1–4 extra ticks of latency for at least 120 s each. Require finite states, no persistent growth or stern sink, ≤15% relative RMS error on resolved incoming waves above noise, and peak timing within two physics steps after age correction. Keep global damping and response fixed during comparisons.

## Budget and first review

Proposed incremental GPU P95 budget at 1080p on the same GPU with a 512² interaction grid is 1 ms, pending P0. A double-buffered RGBA16F field costs 4 MiB at 512² or 16 MiB at 1024² before mips, feedback and spectrum copies. Reduce transport rate or update active regions first if needed. Test interaction off, all material tiers, night, waterline crossings and resizing. Keep sky and exposure unchanged.

Keep P4 measurements and dynamics separate from the visual changes.

## References

[Dupuy and Bruneton](https://liris.cnrs.fr/Documents/Liris-5812.pdf) inform deformation filtering. [Whitecap decay observations](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2012JC008147) give area-weighted effective times of 1.4–4.8 s across observation periods for natural foam. [Whitecap stages](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/jgrd.50768) motivate separating entrainment, bubble rise and decay.

[Cross-wake measurements](https://journals.ametsoc.org/view/journals/atot/13/2/1520-0426_1996_013_0507_pssama_2_0_co_2.xml) describe lateral flow and edge accumulation in a particular wake. [Crest](https://docs.crest.waveharmonic.com/Manual/Appearance/Foam.html) separates foam simulation and appearance. [Triton](https://sundog-soft.com/2013/07/ship-wakes-in-triton-2-3-kelvin-wakes-bow-wakes-propeller-wash-and-more/) distinguishes bow waves, Kelvin wakes and propeller wash.

[Guided Bubbles and Wet Foam](https://alexey.stomakhin.com/research/siggraph2022_whitewater.pdf) informs flow-driven whitewater. [Wave Particles](https://www.cemyuksel.com/research/waveparticles/) demonstrates an alternative interaction model. Stability in this asynchronous project must be measured separately.
