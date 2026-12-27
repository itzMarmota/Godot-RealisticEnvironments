# Foam replay and verification

[简体中文](foam-replay.zh-CN.md) · [Roadmap](ocean-foam-roadmap.md)

## Inspecting a run

Run `demo/ship_water_debug.tscn` with **Rowboat**, a 10 m/s wind and 8 m/s cruise. Right-drag to look down over the stern and zoom out with the wheel. **F1** hides the controls, **F2** cycles views and **Space** pauses.

1. Compare **Whitecaps (1km)** against **Wake Foam**. Natural foam evolves on one shared grid. **Whitecaps** toggles its visibility and preserves both histories.
2. **Wake Sources** displays new wake foam at 12×. **Stage A Front** and **Stage B Residue** show the combined front and exposed residue. Changing **Entry**, **Separation**, **Wake crests** or **Deposits** resets the wake on the next physics tick. Resume if paused.
3. Compare **Target Area**, **Filtered Area** and **Foam Weight** to separate the requested coverage, the area after filtering, and its final weight after opacity. **Orbital Flow** shows horizontal FFT velocity excluding drift. **Probes** shows buoyancy probes and sampled water heights.
4. **Wet Flow** (28) encodes residual velocity by direction and brightness. **Wake Curl** (29) separates opposite rotations in orange and blue. Disable **Wet transport** to compare with mean drift alone. Switching resets the wake.

## Fixed-step replay

Run from the project root with Godot 4.8 Forward+ after the first editor import. Example for PowerShell

```powershell
$godot = 'D:\Godot_v4.8-stable\Godot_v4.8-stable_win64_console.exe'
$replay = @('--windowed', '--fixed-fps', '60', '--disable-vsync', '--script', 'res://demo/foam_replay.gd', '--')
foreach ($variant in 'full', 'drift', 'turn', 'stop', 'wake-only', 'no-contact', 'fallback', 'no-foam') {
    & $godot --resolution 1600x900 @replay stills $variant
}
foreach ($wind in 4, 10, 15, 20) {
    & $godot --resolution 1600x900 @replay compare full rowboat $wind
}
& $godot --resolution 1600x900 @replay movie full
& $godot --resolution 1600x900 @replay movie turn
& $godot --resolution 960x540 @replay stills reverse caravel
& $godot --resolution 1920x1080 @replay profile full
& $godot --windowed --fixed-fps 120 --disable-vsync --script res://demo/ship_camera_test.gd
& $godot --windowed --script res://demo/foam_coverage_test.gd
& $godot --windowed --disable-vsync --script res://demo/whitecap_test.gd
& $godot --windowed --disable-vsync --script res://demo/wake_decay_test.gd
& $godot --windowed --disable-vsync --script res://demo/foam_transport_test.gd
```

The `compare` mode saves each wind speed under `build/foam/calibration/wind-NN/` (04, 10, 15, 20). Use the same frame from each run. The camera follows at a fixed height and angle, wind direction is 0°, and a horizontal tow maintains 8 m/s over ground. Heave, pitch and roll respond freely. Wind drift and orbital motion change the speed through water. The replay checks mean ground speed over frames 1200–1498 within 0.005 m/s and logs per-frame `ground_speed_mps` in `track.csv`.

![Rowboat at 8 m/s in winds of 4, 10, 15 and 20 m/s, in reading order](images/foam-sea-states.jpg)

Frame 1350, 22.5 s into the run. Compare the open water alongside the boat first, then the two arms of the wake. Wind speeds increase from left to right and top to bottom.

Other output goes to `build/foam/shared/<variant>-<mode>/`. The optional third argument selects `rowboat` (default), `simple` or `caravel`. The latter two append the hull name to the directory. Repeating a combination replaces its files.

- Compare `full` with `drift` to isolate wet transport and stern vortices. Both retain mean drift.
- `turn` varies the target heading sinusoidally from frames 120 to 480. `stop` commands zero speed at frame 240 and lets the boat slow down. Both skip straight-line section measurements.
- `reverse` commands −8 m/s from rest. The camera and measurement sections follow the opposite end of the hull.
- `wake-only` hides natural whitecaps. `no-contact` disables both waterline sources. `fallback` disables local 3D fluid to exercise approximate hulls. `no-foam` sets foam intensity to zero while retaining mist and droplets.

| Mode | Output |
|---|---|
| `stills` | PNGs at frames 248, 346, 435 and 598. The script reads the wake at frame 598 and pauses at the end to save `viewNN.png` for the [ocean diagnostic views](../addons/gre_ocean_system/README.md). |
| `movie` | Every second frame from 180 to 598, yielding 210 JPEGs for 7 seconds at 30 fps. |
| `compare` | After 20 s of warm-up, 150 JPEGs at 30 fps and PNGs at frames 1200, 1350 and 1498. Only `full rowboat` is supported. |
| `profile` | After 180 warm-up frames, collect 420 samples for median and P95 main viewport GPU time, GPU timestamp intervals for physics and update, and device memory usage. This run skips screenshots and texture readbacks. Do not sum the intervals. |

The replay fixes the initial sea state, target speed and camera path per scenario. Buoyancy still drives the boat. Compare `track.csv` by frame, position, vertical velocity, pitch, surface height at the body origin estimated from the nearest probe, and age of the latest query. Async queries and parallel particle accumulation can cause small differences between runs. The drift control shares GPU allocations, wave sampling and the output pass with the full run. Its timing difference measures only part of the cost of the new model.

## Interpreting the results

Straight sections average 1 m along the track and extend 8 m to either side. Width counts cells above 0.25 coverage. Thin, spreading foam can drop below that threshold. Use the integral to include thin foam and the square root of the coverage-weighted variance to measure spread. The sections use wake coverage alone. Use the same track and compare several runs because asynchronous queries and parallel fluid deposits can vary slightly.

`ship_camera_test.gd` uses 120 render frames/s and 60 physics ticks/s. It checks that the camera stays horizontally locked between ticks, the ship crosses 600 m without teleporting, and the wake survives two 70 m orbit cuts. Switching to free flight must move the window back to the camera. The window is finite, so flying away can still evict distant wake cells.

`foam_transport_test.gd` injects a pair of outward jets with shear across the texture seam on a flat 128² grid at 0.25 m spacing. It then runs transport alone for 10 s at 30, 60 and 120 steps/s. Each second it checks finite, nonnegative state and sums unfiltered residue and front separately. This isolates the flux step from generation, decay and losses at the edge of the window.

`whitecap_test.gd` advances four FFT bands and both foam grids with no ships at 10 m/s wind. It samples the final natural mip once per second from seconds 7–15. At 30/60/120 Hz the mean coverage and active front must stay within 10% of the 60 Hz reference. It also checks zero wake, history initialization on camera jumps, zero generation and the frozen target area image before and after releasing the wake grid, and a still sea after rebuilding the spectrum. The 60 Hz mean was 0.61% total and 0.10% active over this short interval.

The wind sweep uses a separate 40 s run per wind at 60 Hz, fixed seeds, 80 km fetch and `whitecap_threshold = 0.33`. Mean natural coverage over seconds 21–40 was 0.0012%, 0.018%, 0.332%, 0.771%, 2.057% and 3.737% at 4, 5, 8, 10, 15 and 20 m/s. Both total and active area must increase with wind, and total area must stay within 15% of its reference. These are model regression values for the full grid. Camera pixels, boat wakes and illumination are excluded.

`wake_decay_test.gd` deposits a pulse at the texture seam. It checks the 0.55 s exponential front decay, zero wave response, camera jumps, mean drift, turning, source reset, zero generation and 1 s versus 8 s residue decay.

`foam_coverage_test.gd` first checks independent gains, saturation, combined area and texture flow. It then exercises the shared sea shader function with the default texture at two wind directions, 21 target areas, three active fractions and 13 LODs, with 65,536 samples per combination. Endpoints must be exact and mean area and mixing weight errors must each stay within 0.02. This measures coverage before lighting. Recheck calibration when changing the pattern or its blend.
