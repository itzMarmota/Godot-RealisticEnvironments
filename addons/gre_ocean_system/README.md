# Ocean System

**English** · [简体中文](README.zh-CN.md)

An open ocean for Godot 4.8 Forward+. It has wind-driven FFT waves out to a
curved horizon, physically based water shading, foam and reflections, and the
wakes boats make. Gameplay code can query the water height on the GPU.

Requires `gre_core` and a `RenderingDevice` (Forward+). Without one
(Compatibility renderer, headless) the ocean reports an error and stays off.

## How it works

- **One sea state, several tiles.** A `GREWaveSpectrum` describes the sea: a
  wind-driven JONSWAP spectrum, corrected for water depth (TMA), plus an
  optional independent ocean swell train. The `GREWaveCascade`s are FFT tiles of
  this spectrum at different sizes (default 280, 83, 23 and 7 m). Each tile
  draws only its own band of wavelengths, so together they draw the spectrum
  exactly once, from long swell to short chop.
- **GPU wave synthesis.** Compute shaders advance each cascade's spectrum to
  the current time and run an inverse FFT. The output is a displacement map
  and a normal map (slopes and squared slope) with full mip chains. Small tiles update
  more often than large ones, and frames in between blend two FFT results.
- **Following the wind.** The wind comes from `wind_source_path`, or else from
  the spectrum's own settings. When it changes past a threshold, a new
  spectrum is generated in a spare slot and crossfaded in. The sea never jumps,
  and long swell turns toward a new wind more slowly than chop.
- **Mesh to the horizon.** The mesh is a quadtree of grid patches around the
  camera (CDLOD, drawn as one multimesh), finest near the camera. It bends with
  the earth's curve, so the sea ends at the real horizon. The vertex shader
  displaces it by every cascade. Far waves are filtered through mip levels, not
  faded out.
- **Shading.** Absorption and scattering in the water set its colour. Light
  through thin crests makes them glow, and the shader adds refraction,
  caustics and foam where waves compress. One rough-surface Fresnel weights
  every reflection: the sky with its clouds, stars, planets and atmosphere,
  the sun's highlight, and the scene (screen-space or planar).
- **Water queries.** The ocean registers a `GREWaterSurface` (see `gre_core`). All
  queries in a frame go to the GPU in one dispatch. They sample the same
  surface that is drawn and are read back asynchronously.
- **Interactive waves.** Hulls report themselves to the `GREWaterSurface`
  (`GREBuoyantBody` does), and a local simulation draws the
  waves their motion makes: the Kelvin wake (a V of about 19.5° at any speed),
  the bow wave and the rings of a bobbing hull. A hull makes waves only by
  moving relative to the water, so floating with the swell makes none. Every
  wave travels at its real speed: the simulation moves each Fourier mode
  exactly, by the finite-depth dispersion relation, once per physics tick.
  Water queries leave them out unless their owner opts in
  (`GREWaterSurface.set_query_wave_response()`, `GREBuoyantBody.wave_response`);
  the water inside the owner's own hull then comes from a rim around it, so a
  hull never feels the water it displaces and nothing builds up.
- **Whitecaps.** A world-locked 1024² grid with 1 m cells tracks natural
  breaking independently of ship interactions. The horizontal Jacobian
  comes from the four displaced corners of each cell after summing FFT
  bands. Growing compression near a crest feeds an active front, whose
  decay produces residue. Both follow the current. The outer ring
  blends to an analytical approximation for the horizon.
- **Wake foam.** Waterline inflow, separation, steep wake waves, falling
  sheets and deck runoff entrain air. The nearest ship uses the 3D solver's
  hull and incident water velocities. Other hulls use a moving superellipse.
  The wake grid carries the active front and longer-lived residue separately
  from natural whitecaps. Wake residue decays with an 8 s time constant.
  The foam has no pressure or buoyancy feedback.
- **Wet foam.** Returning sheets, outflow and hull shear carry horizontal
  momentum. A drifting grid transports both wake stages with
  conservative face fluxes. Pressure, cohesion, viscosity and drag shape
  the patches. An approximate alternating circulation at the afterbody
  depends on distance travelled through water, beam and immersion. It
  adds no foam. Local velocities slide on the displaced FFT and wake
  surface. The texture follows the same flow with bounded stretching.
- **Foam coverage.** Independent sources cover the area left open by the
  others. An active roller and its own residue occupy the same patch, so
  only the larger coverage counts. The sea and the foot of the 3D sheet
  share a calibrated three-scale pattern. Its contrast decreases as the
  detail becomes unresolved. Thin-film opacity is applied separately.
  The calibration assumes the supplied `foam_detail.png` with mipmaps.
- **Open hulls, deck green water and local 3D MLS-MPM fluid.** The water skips
  pixels a `GREWaterMask` lid marks in the stencil buffer (see `gre_core`), and
  also masks out open-ocean waves inside the 3D hull cavity of nearby hulls
  reporting a `GREHullTopography` (using its smooth 2D Euclidean SDF mask).
  On hulls with concave decks (up to 4 nearest the camera), a purely visual
  non-inertial ship-space 2.5D shallow-water solver (`deck_water_intensity`,
  `deck_water_lifetime`) simulates wave overtopping, slamming run-up, sloshing
  around deck obstacles (cannons, masts, hatches), wet wood darkening, and timed
  scupper/bilge drainage, rendered with the ocean's refraction, caustics and
  reflections. Around the closest active hull, a world-aligned sliding
  **Narrow-Band GPU MLS-MPM** 3D fluid solver (`spray_sheet_intensity`,
  `104×38×104` grid, 128K recycled particles) couples
  multi-cascade FFT wave heights and orbital velocities to a GPU-baked 3D solid
  hull SDF (`hull_sdf_3d.glsl`), producing physically displaced bow sheets,
  overturning wakes and multi-scale airborne spray droplets rendered via
  anisotropic ellipsoid splatting (Yu & Turk 2013). The renderer separates
  the two nearest sheets along each ray, accumulates thickness and spray
  separately, and fits a plane to nearby samples at similar depth for the
  normal. It composites the rear sheet first. Only dense water writes depth
  so isolated droplets do not cut holes in the mist. Fast, exposed tips shed droplets that
  follow gravity and wind and leave foam on re-entry. Entrained air travels
  with the sheets and the deck flow. Open-ocean particles are not seeded
  above the deck. The deck solver handles pooled water independently.
- **Hull shape and breaking waves.** Once per physics tick the GPU estimates
  the outer hull slope at the incident wave surface from a 5×5 neighborhood
  of hull bottom heights. The local hull velocity (including pitch and roll)
  relative to the water controls the impact. Fine bows split the flow along
  the sides, steep faces drive water up, and flared sides throw it outward
  as the bow plunges. Foam forms along the contact line. Low sheets stay
  together longer than rising tips. This uses the existing hull bake and
  needs no ship presets. If the height map is unavailable, the 3D hull
  distance field supplies a coarser normal.
- **From bow wave to wake.** A rising sheet curls outward as it leaves the
  hull. Its base follows the displaced sea and blends into the wave slopes
  and foam at the same point. A falling lip can throw up a second burst of
  fine spray. With interactive waves enabled, each landing sends a small
  ripple through the wave solver. The same particle then tracks white water
  sliding along the surface for up to 0.95 s, leaving longer-lived foam
  behind. With `interaction_map_size` off, the local sheet still curls
  and breaks but leaves no ripples or foam on the sea.
- **Fine spray.** Breaking tips also emit windborne mist and small droplets.
  A GPU ring holds up to 32,768 tracers. Mist expands and follows the wind
  faster than the heavier droplets. Both are drawn at viewport resolution
  after the water sheets, with depth testing and no depth writes. They do
  not affect buoyancy or add a second foam impulse.

The sea lies at `water_level`. The node's own transform is ignored.

## How to use

1. Enable **Core** and **Ocean System** in **Project Settings > Plugins**, then
   instance `ocean_system.tscn`. Leave the node at the origin, unrotated and
   unscaled, and set the height with `water_level`.
2. Use a `Camera3D` whose `far` reaches past the horizon. From 10 m up the
   horizon is 11 km away, from 100 m up 36 km; the demo uses 60 km.
3. Optional: set `wind_source_path` to a `GREWindSystem` and `sky_source_path` to
   a `GRESkySystem`. Without them, the waves use the spectrum's own wind and the
   water reflects the **Manual Sky** colours.

`gre_ocean_environment` does all of this for you.

### Settings

| Group | Contents |
| --- | --- |
| `water_level` | Height of the still water. |
| Waves | `spectrum`: wind (used without a wind source), `fetch_length` (the sea stops growing once fully developed), `water_depth`, `swell`, `spread`, `detail`, `displacement_scale` (1 = physical height, as the demo uses), `choppiness`, `wave_skewness` (downwind crest pitch), optional secondary swell (`swell_height`, `swell_direction`, `swell_period`, `swell_spread`), and how fast the sea follows changes. Save one as a `.tres` to reuse a sea state. `cascades` (at most 8): `tile_length`, one per band. Use tile lengths that don't divide each other, the largest at least 1.5 times the peak wavelength (the ocean warns otherwise). Retune `whitecap_threshold` after changing `displacement_scale`. |
| Water | `water_absorption`, `water_scattering`, `water_scattering_anisotropy`: the only source of the water's colour. |
| Surface | `clear_roughness`, `short_wave_slope_scale` (wind ripples too small to simulate), `normal_scale` (1 = physical slopes). |
| Foam | `foam_intensity` scales all foam. Zero hides foam while leaving the simulation and fine spray running. `foam_color`, `foam_roughness`, the detail texture and its tile size control appearance. |
| Natural whitecaps | `whitecap_intensity` scales visible coverage before blending with wakes. Breaking starts at `whitecap_threshold` (default 0.33). `whitecap_generation` scales production and `whitecap_lifetime` sets the residue decay time (6 s). |
| Ship wakes | `wake_foam_intensity` scales visible wake coverage. Set `wake_foam_generation` to 0 to stop new deposits while the existing wake moves and decays. `wake_foam_lifetime` is the time for isolated residue to drop to 1/e (8 s). |
| Sheets and decks | `sheet_aeration` and `deck_foam_intensity` scale visible entrained air in the 3D sheets and foam on the deck. Neither changes deposits on re-entry. The base of the sheet still matches the sea surface. |
| Sky | `sky_source_path`, reflection strength and F0, the sun's highlight; **Manual Sky** values for when there is no sky source. |
| Reflections | `reflection_mode`: `SKY_ONLY`, `SCREEN_SPACE` or `PLANAR` (default), plus the planar reflection's resolution and clipping. Render layer 20 (`reflection_water_layer`) is reserved for the water. |
| Interactive Waves | `interaction_map_size` (Off, 256, 512 or 1024 cells) and `interaction_cell_size` (default 0.25 m): together they set the size of the wave and wake window (512 × 0.25 m = 128 m). It fades at the edges. Leave `interaction_focus_path` empty to follow the active camera. For an orbit camera, set it to the tracked hull or camera pivot so the lens can swing around without clearing the wake. `deck_water_intensity` (1 = physical, 0 = off while keeping 3D hull ocean-wave masking) scales purely visual green-water overtopping and deck sloshing on concave ship decks, and `deck_water_lifetime` (default 6 s; 0 = gunwale/scupper outflow only) sets how quickly pooled deck water drains. `spray_sheet_intensity` (1 = physical, 0 = off) scales the local Narrow-Band GPU MLS-MPM 3D fluid simulation around the closest ship. `fine_spray_intensity` (default 1) controls mist and fine droplet opacity independently of foam. Set it to 0 to hide them, or set `spray_sheet_intensity` to 0 to stop the entire 3D simulation. |
| Quality | `shader_quality` (`LOW`, `MEDIUM`, `HIGH`), `simulation_map_size` (128–1024), `max_wave_phase_step`, `fragment_cascade_limit`, `use_bicubic_normals`, `mesh_base_cell_size`. |
| Material | `water_material`: the template the ocean copies. The ocean renders with a private duplicate. |

From code: `get_wind_speed()` and `get_wind_direction_degrees()` give the wind
the waves follow. `get_water_material()` returns the material actually used. To
show single shading terms, set its `water_debug_view` uniform (1–29) at
runtime; 16 and 17 show the interactive waves' height and slopes, 18 their
foam. Call `set_interaction_debug_view(deck_mode, fluid_mode)` to inspect the
underlying deck SWE / hull topography (`deck_mode` 0–3) and 3D MLS-MPM splats,
normals and depth (`fluid_mode` 0–4). Mode 5 isolates the rear sheet. Mode 6
marks a single layer in cyan and overlap in gold. Mode 1 shows fine droplets
in orange and mist in white. Modes 2–6 hide these tracers.

Use `set_foam_debug_sources(whitecaps, entry, separation, crests, deposits, wet_transport)`
to isolate natural whitecaps, incident flow, separation, steep wake crests
and returning liquid. Disable wet transport for mean drift only. All six
default to true. Changing the last five resets wake foam and flow on the
next tick. Hiding whitecaps only affects drawing.

| Water view | Meaning |
| --- | --- |
| 18 | Wake coverage alone |
| 19 | Natural whitecaps before intensity and detail |
| 20 / 21 / 22 | Active front, exposed residue, new wake foam this tick at 12× |
| 23 / 24 / 11 | Target area, filtered area, weight after opacity |
| 25 | Horizontal FFT orbital velocity without drift. Red and green encode X and Z from −2 to +2 m/s, blue reaches full at 2 m/s. |
| 26 | Summed macro-band compression for shading |
| 27 | Resolved active front within the visible foam mask |
| 28 | Pattern velocity from natural and wake flow. Red and green indicate X/Z direction. Brightness scales with speed. |
| 29 | Signed horizontal curl. Orange and blue show opposite rotations. |

### Water queries

Use `GREWaterSurface.find(node)` from `gre_core` (its README has the example), never
`GREOceanSystem`. Results give the height, normal, displacement and velocity of
the drawn surface. `get_surface_drift()` is the drift that moves the foam
downwind, 3 % of the wind speed; `gre_buoyancy_system` carries floating bodies
with it.

### Sky source

`sky_source_path` accepts a `GRESkySystem` or any node with these methods. Only
the first one is required; the ocean falls back to the **Manual Sky** values
for missing ones.

| Method | Gives the water |
| --- | --- |
| `get_sun_direction()` | Direction toward the sun (world space). |
| `get_sun_visibility()` | Share of the sun reaching the sea (0–1). |
| `get_cloud_cubemap()` | Clouds seen from the sea: rgb premultiplied radiance at the cloud, a opacity, full mips; `null` = none. |
| `get_star_cubemap()`, `get_star_basis()`, `get_star_radiance_scale()` | Stars: radiance cubemap, world-to-cubemap rotation, scale to scene radiance. |
| `get_planet_directions()`, `get_planet_irradiance()` | Up to 8 point lights, reflected as glints. |
| `get_atmosphere_sky_volumes()`, `get_atmosphere_light()` | The sky seen from the sea, through the atmosphere. Without them the water reflects a gradient from `manual_sky_top_color` to `manual_sky_horizon_color`. |
| `get_atmosphere_view_volumes()`, `get_atmosphere_view_observer()`, `get_atmosphere_view_max_distance()` | The haze between the camera and the water. |
| `set_camera_underwater(underwater)` | Called when the camera goes under the waves or comes back up, so a sky drawn on screen after the water can leave off. |
| `get_sky_irradiance()` | The sky's irradiance on a level surface (scene units, negative while unknown), read every frame: the ambient light of what the planar reflection shows, which otherwise would reflect black wherever the sun doesn't reach it. Without it, the middle of `manual_sky_top_color` and `manual_sky_horizon_color`. |

If the source has a `lighting_changed` signal, the ocean reads it only when
that signal fires (emit it after every change). Otherwise it reads it every
frame.

## Limits

- Below the water the camera sees through the water (its colour and haze, light
  shafts from the waves) and the surface from under it (Snell's window, total
  internal reflection). The camera counts as underwater by the wave height at its
  position, so a lens half in the water shows one or the other. A rough sea clouds
  that view with bubbles and stirred-up matter, following the wind
  (`underwater_storm_churn`, `underwater_churn_wind`); seen from above the water looks
  the same.
- One ocean per world, with one depth for the whole sea (no shores).
- Hulls make waves only inside the interaction window (about 64 m each
  way by default), at most 16 at once (the nearest). A battleship's long wake
  needs a coarser second window, which is not there yet.
- Only the drawing is curved. Queries and reflections treat the sea as flat.
- Green-water deck overtopping and sloshing are simulated on up to 4 nearby
  ships; the local Narrow-Band GPU MLS-MPM 3D fluid domain tracks the closest
  active ship with a `GREHullTopography`.
- Curl and re-entry are visual approximations. The local fluid uses incident
  waves for launch and the displaced sea for rendering, so the bow wave
  cannot repeatedly launch itself. As with other interactive waves, only
  bodies that opt in can feel the resulting ripples.
- Spray and deck water are visual approximations. Spray refracts nearby
  opaque geometry and blends over the rendered sea. Each sheet uses two
  thirds of the viewport dimensions, capped at 1600 × 900. Samples within
  1.32 simulation cells in depth form one layer. More distant layers beyond
  the first two are omitted. Transmission between sheets uses alpha blending
  without tracing a second refraction ray.
