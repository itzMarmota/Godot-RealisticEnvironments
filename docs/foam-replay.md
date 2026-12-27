# Foam replay and verification

[简体中文](foam-replay.zh-CN.md) · [Roadmap](ocean-foam-roadmap.md)

## Inspecting a run

Run `demo/ship_water_debug.tscn` with **Rowboat**, a 10 m/s wind and 8 m/s cruise. Right-drag to look down over the stern and zoom out with the wheel. **F1** hides the controls, **F2** cycles views and **Space** pauses.

1. Compare **FFT Sources** against **Whitecaps** to isolate generation from accumulated coverage. Input is displayed at 12× per cascade update. Update intervals differ between cascades.
2. **Wake Sources** shows newly entrained air at 12×. **Submerged Air** shows the two submerged populations together. **Active Front**, **Wake History** and **Wake Foam** show the leading white water, exposed residue and total coverage. Toggle **Entry**, **Separation**, **Wake crests** and **Deposits** independently. Disable **Delayed rise** to immediately surface all entrained air. Each change resets wake history on the next physics tick. Resume if paused.
3. Compare **Target Area**, **Filtered Area** and **Foam Weight** to separate the requested coverage, the area after filtering, and its final weight after opacity. **Orbital Flow** shows horizontal FFT velocity excluding drift. **Probes** shows buoyancy probes and sampled water heights.
4. **Wet Flow** (28) encodes residual velocity by direction and brightness. **Wake Curl** (29) separates opposite rotations in orange and blue. Disable **Wet transport** to compare with mean drift alone. Switching resets the wake.

## Fixed-step replay

Run from the project root with Godot 4.8 Forward+ after the first editor import. Example for PowerShell

```powershell
$godot = 'D:\Godot_v4.8-stable\Godot_v4.8-stable_win64_console.exe'
$replay = @('--windowed', '--fixed-fps', '60', '--disable-vsync', '--script', 'res://demo/foam_replay.gd', '--')
foreach ($variant in 'full', 'drift', 'turn', 'stop', 'instant', 'no-contact', 'fallback', 'no-foam') {
    & $godot --resolution 1600x900 @replay stills $variant
}
& $godot --resolution 1600x900 @replay movie full
& $godot --resolution 1600x900 @replay movie turn
& $godot --resolution 960x540 @replay stills reverse caravel
& $godot --resolution 1920x1080 @replay profile full
& $godot --windowed --script res://demo/foam_coverage_test.gd
& $godot --windowed --disable-vsync --script res://demo/whitecap_test.gd
& $godot --windowed --disable-vsync --script res://demo/air_rise_test.gd
& $godot --windowed --disable-vsync --script res://demo/foam_transport_test.gd
```

Output goes to `build/foam/wet/<variant>-<mode>/`. The optional third argument selects `rowboat` (default), `simple` or `caravel`. The latter two append the hull name to the directory. Repeating a combination replaces its files.

- Compare `full` with `drift` to isolate wet transport and stern vortices. Both retain mean drift, air diffusion and delayed rise.
- `turn` varies the target heading sinusoidally from frames 120 to 480. `stop` commands zero speed at frame 240 and lets the boat slow down. Both skip straight-line section measurements.
- `reverse` commands −8 m/s from rest. The camera and measurement sections follow the opposite end of the hull.
- `instant` surfaces air immediately. `no-contact` disables both waterline sources. `fallback` disables local 3D fluid to exercise approximate hulls. `no-foam` sets foam intensity to zero while retaining mist and droplets.

| Mode | Output |
|---|---|
| `stills` | PNGs at frames 248, 346, 435 and 598. The script reads the wake at frame 598 and pauses at the end to save `viewNN.png` for the [ocean diagnostic views](../addons/gre_ocean_system/README.md). |
| `movie` | Every second frame from 180 to 598, yielding 210 JPEGs for 7 seconds at 30 fps. |
| `profile` | After 180 warm-up frames, collect 420 samples for median and P95 main viewport GPU time, GPU timestamp intervals for physics and update, and device memory usage. This run skips screenshots and texture readbacks. Do not sum the intervals. |

The replay fixes the initial sea state, target speed and camera path per scenario. Buoyancy still drives the boat. Compare `track.csv` by frame, position, vertical velocity, pitch, surface height at the body origin estimated from the nearest probe, and age of the latest query. Async queries and parallel particle accumulation can cause small differences between runs. The drift control shares GPU allocations, wave sampling and the output pass with the full run. Its timing difference measures only part of the cost of the new model.

## Interpreting the results

Straight sections average 1 m along the track and extend 8 m to either side. Width counts cells above 0.25 coverage. Thin, spreading foam can drop below that threshold. Use the integral to include thin foam and the square root of the coverage-weighted variance to measure spread. At frame 598, 20 m behind the boat centre, lateral standard deviation increased from 0.87 m (`drift`) to 1.98 m (`full`) while the integral went from 0.700 to 0.753 m. The two runs had identical traces. These numbers describe a single trajectory.

`foam_transport_test.gd` injects a pair of outward jets with shear across the texture seam on a flat 128² grid at 0.25 m spacing. It then runs transport alone for 10 s at 30, 60 and 120 steps/s. Each second it checks finite, nonnegative state and sums unfiltered residue and both air populations separately. The maximum relative error was 0.000216%. Lateral RMS distance increased from about 0.66 to 1.21 m. The test excludes generation, decay, phase exchange and loss at the moving window boundary. The stern model approximates unresolved shedding. Forward, reverse, turning and slowing runs were checked on all three hulls. Caravel leaves a wider and more continuous wake than the small boats. Transitions between nearby hulls sharing the local 3D solver still need a separate check.

`whitecap_test.gd` exercises four 256² FFT bands at 30/60/120 fps. After 6 s of warm-up it combines the final area mips once per second for 60 s. This estimates coverage assuming independent bands. It checks calm water, timestep sensitivity and spectrum reuse after a wind change. `air_rise_test.gd` injects one pulse across the wrap seam, compares the GPU air total with the analytical two-stage decay, checks for zero wave response and exercises camera jumps, drift, turning and source reset.

The separate GPU test exercises the shared sea shader function with the default texture at two wind directions, 21 target areas and 13 LODs, with 65,536 samples per combination. Endpoints must be exact and mean area and mixing weight errors must each stay within 0.02. This measures coverage before lighting. Recheck calibration when changing the pattern or its blend.
