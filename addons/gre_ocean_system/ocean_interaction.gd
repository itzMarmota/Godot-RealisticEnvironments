class_name GREOceanInteraction extends RefCounted
## GREOceanSystem's interactive waves (internal): the waves hulls make as they move through
## the water (GREWaterSurface.submit_disturbance()), simulated on a window of map_size^2
## cells around the camera. Surface queries leave them out unless their owner opts in
## (GREWaterSurface.set_query_wave_response()); GREOceanSurfaceQueries then reads state_buffer
## (docs/buoyancy-and-interactive-waves-plan.md).
##
## One step per physics tick: the hulls' sources and the damped border
## (interaction_source.glsl), a forward FFT of h + i dh/dt, every mode's exact evolution
## by the finite-depth dispersion relation (interaction_evolve.glsl), the inverse FFT,
## then the maps the water samples, the waves (interaction_output.glsl) and the foam the
## hulls churn up (interaction_foam.glsl), tangential transport
## (foam_transport.glsl) and the mips. Its GPU resources are freed
## with it.
##
## The window is world-locked and centred on the camera: cell c lives in texel
## c mod map_size, so the map repeats (the water samples it with repeat wrapping) and
## moving the window only clears the cells it enters. It does not lead the camera toward
## where it looks: turning the camera would swing it, clearing and fading wakes and foam
## as it went. The FFT's periodic domain is that same wrap; the damped border keeps
## waves from crossing it.

const SHADER_DIR := 'res://addons/gre_ocean_system/shaders/compute/'
## Hulls simulated at once, the nearest to the window's centre (InteractionHull array
## in interaction_common.glslinc).
const MAX_DISTURBANCES := 16
## Floats of one hull record (InteractionHull: five vec4s).
const FLOATS_PER_HULL := 20
## The border band where waves are damped before they reach the window's edge, as a
## share of the window, and its damping (1/s) at the edge.
const BORDER_SHARE := 0.1
const BORDER_DAMPING := 8.0
## Viscosity (m^2/s) damping the shortest waves (each at viscosity k^2), and the
## damping (1/s) of every wave, so the window does not fill up with old ripples.
const VISCOSITY := 0.01
const DAMPING := 0.03
## Drawn heights (m) and slopes approach these smoothly (interaction_output.glsl).
const MAX_HEIGHT := 2.0
const MAX_SLOPE := 0.7
## A hull that moved further than this share of its half length in one step relative
## to the water (a teleport) starts over instead of making a wave of the jump.
const MAX_STEP_SHARE := 0.5
## Surface residue e-folding time in seconds. Only unresolved hulls use the
## superellipse inflow model. The nearest resolved hull reports its waterline once.
const FOAM_LIFETIME := 8.0
const FOAM_REACH := 1.35
const CREST_FOAM_SLOPE := 0.35
const CREST_FOAM_RATE := 1.5
const CREST_FOAM_MAX_COVERAGE := 0.6

## Diagnostic source bits in interaction_foam.glsl: entry, separation, wake crests, deposits, natural whitecaps, wet transport.
const ALL_FOAM_SOURCES := 63
const _SEPARATION := 2
const _TRANSPORT := 32
const _MAX_CASCADES := 8
## The fluid solver sets this for one tick to suppress duplicate hull emission.
var resolved_hull : GREWaterDisturbance
var foam_sources := ALL_FOAM_SOURCES
var _last_foam_sources := ALL_FOAM_SOURCES

## Cells per side of the window (a power of two, 128-1024) and their size (m).
var map_size : int
var cell_size : float
## Check context.failed after init_gpu().
var context : GRERenderingContext
## The maps the water samples (rgba16f, full mips): the waves (height, slope x, slope z,
## squared slope) and the foam (coverage, active, submerged air, source).
var map : GRERenderingContext.Descriptor
var foam_map : GRERenderingContext.Descriptor
## The FFT buffer: an input half, then the output half holding the state after the last
## step, h + i dh/dt per texel (texel c mod map_size holds cell c, as the map).
var state_buffer : GRERenderingContext.Descriptor
## Fixed-point (x1024) per-texel deposits from overboard deck drainage and splash re-entry:
## Air and wave impulse pairs, followed by front density, then interleaved
## X/Z momentum (air times residual m/s, fixed-point x4096).
var feedback_buffer : GRERenderingContext.Descriptor
## World slip xy and rest-space material offsets zw, metres/s and metres.
var flow_map : GRERenderingContext.Descriptor
var _foam_buffer : GRERenderingContext.Descriptor
var _foam_shader := RID()
var _source_set := RID()
var _cascade_buffer : GRERenderingContext.Descriptor
var _wave_sampler := RID()
var _flat_array := RID()
var _wave_set := RID()
var _bound_a := RID()
var _bound_b := RID()
var _pipelines := {}
var _hull_buffer : GRERenderingContext.Descriptor
var _mip_steps : Array[Vector2i] = []
var _mip_sets : Array[RID] = []
## The window's first cell, and whether a step has placed it yet.
var _origin := Vector2i.ZERO
var _has_origin := false
var _window_center := Vector2.ZERO
## Owner id -> previous pose, shape and integrated shedding phase (cycles).
var _previous := {}
var _too_many_reported := false
## The foam's drift (m, within one cell) not yet moved by whole cells: the foam of
## cell c lies at the cell's centre plus this (get_foam_offset()). And the foam buffer
## half holding the last step's foam.
var _foam_drift := Vector2.ZERO
var _foam_read_half := 0


## Creates the GPU resources for a window of size x size cells of cell meters. Check
## context.failed afterwards.
func init_gpu(size : int, cell : float) -> void:
	assert(context == null, "GREOceanInteraction.init_gpu() must only be called once.")
	map_size = size
	cell_size = cell
	context = GRERenderingContext.new(RenderingServer.get_rendering_device())
	var butterfly_shader := context.load_shader(SHADER_DIR + 'fft_butterfly.glsl')
	var fft_shader := context.load_shader(SHADER_DIR + 'fft_compute.glsl', StringName('size_%d' % map_size))
	var transpose_shader := context.load_shader(SHADER_DIR + 'transpose.glsl')
	var source_shader := context.load_shader(SHADER_DIR + 'interaction_source.glsl')
	var evolve_shader := context.load_shader(SHADER_DIR + 'interaction_evolve.glsl')
	var output_shader := context.load_shader(SHADER_DIR + 'interaction_output.glsl')
	_foam_shader = context.load_shader(SHADER_DIR + 'interaction_foam.glsl')
	var transport_shader := context.load_shader(SHADER_DIR + 'foam_transport.glsl')
	var mip_chain_shader := context.load_shader(SHADER_DIR + 'mip_chain.glsl')
	if context.failed:
		return

	var stages := int(log(map_size) / log(2))
	var mip_count := stages + 1
	var source_level := 0
	while source_level < mip_count - 1:
		var levels := mini(GREWaveGenerator.MIP_LEVELS_PER_DISPATCH, mip_count - 1 - source_level)
		_mip_steps.push_back(Vector2i(source_level, levels))
		source_level += levels

	var butterfly_factors := context.create_storage_buffer(stages * map_size * 4 * 4)
	# One complex field: input half, then output half (fft_compute.glsl with one spectrum).
	# Zeroed: the first step reads the output half as the flat starting state.
	var fft_buffer := context.create_storage_buffer(map_size * map_size * 2 * 8)
	state_buffer = fft_buffer
	_hull_buffer = context.create_storage_buffer(MAX_DISTURBANCES * FLOATS_PER_HULL * 4)
	# Two halves of vec4 (surface residue, front, deep air, shallow air).
	_foam_buffer = context.create_storage_buffer(map_size * map_size * 2 * 16)
	var motion := context.create_storage_buffer(map_size * map_size * 2 * 16)
	var surface := context.create_storage_buffer(map_size * map_size * 16)
	var flow := context.create_storage_buffer(map_size * map_size * 16)
	feedback_buffer = context.create_storage_buffer(map_size * map_size * 5 * 4)
	_cascade_buffer = context.create_storage_buffer(_MAX_CASCADES * GREOceanSurfaceQueries.BYTES_PER_CASCADE)
	_wave_sampler = context.create_sampler(GRERenderingContext.linear_sampler_state(RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT))
	_flat_array = context.create_texture_rid(RenderingDevice.TEXTURE_TYPE_2D_ARRAY, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT,
		Vector3i(1, 1, 1), RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT, 1)
	var usage := RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	map = context.create_texture(Vector2i(map_size, map_size), RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage, 0, [], mip_count)
	flow_map = context.create_texture(Vector2i(map_size, map_size), RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage)
	foam_map = context.create_texture(Vector2i(map_size, map_size), RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage, 0, [], mip_count)
	if context.failed:
		return
	context.device.texture_clear(map.rid, Color(0, 0, 0, 0), 0, mip_count, 0, 1)
	context.device.texture_clear(flow_map.rid, Color(0, 0, 0, 0), 0, 1, 0, 1)
	context.device.texture_clear(foam_map.rid, Color(0, 0, 0, 0), 0, mip_count, 0, 1)
	var views : Array[GRERenderingContext.Descriptor] = []
	var foam_views : Array[GRERenderingContext.Descriptor] = []
	for mip in mip_count:
		views.push_back(context.create_texture_slice_view(map, 0, mip))
		foam_views.push_back(context.create_texture_slice_view(foam_map, 0, mip))
	for mip_step in _mip_steps:
		# mip_chain.glsl filters two maps per dispatch: the waves (z = 0) and the foam (z = 1).
		var chain : Array[GRERenderingContext.Descriptor] = []
		for map_views in [views, foam_views]:
			chain.push_back(map_views[mip_step.x])
			for level in GREWaveGenerator.MIP_LEVELS_PER_DISPATCH:
				chain.push_back(map_views[mip_step.x + mini(level + 1, mip_step.y)])
		_mip_sets.push_back(context.create_descriptor_set(chain, mip_chain_shader, 0))

	@warning_ignore("integer_division")
	var groups_16 := map_size / 16
	@warning_ignore("integer_division")
	var groups_32 := map_size / 32
	@warning_ignore("integer_division")
	var butterfly_groups := maxi(1, map_size / 128)
	var fft_set := context.create_descriptor_set([butterfly_factors, fft_buffer], fft_shader, 0)
	_pipelines[&'butterfly'] = context.create_pipeline([butterfly_groups, stages, 1], [context.create_descriptor_set([butterfly_factors], butterfly_shader, 0)], butterfly_shader)
	_pipelines[&'fft'] = context.create_pipeline([1, map_size, 1], [fft_set], fft_shader)
	_pipelines[&'transpose'] = context.create_pipeline([groups_32, groups_32, 1], [context.create_descriptor_set([fft_buffer], transpose_shader, 0)], transpose_shader)
	_pipelines[&'source'] = context.create_pipeline([groups_16, groups_16, 1], [context.create_descriptor_set([fft_buffer, _hull_buffer, feedback_buffer], source_shader, 0)], source_shader)
	_pipelines[&'evolve'] = context.create_pipeline([groups_16, groups_16, 1], [context.create_descriptor_set([fft_buffer], evolve_shader, 0)], evolve_shader)
	_pipelines[&'output'] = context.create_pipeline([groups_16, groups_16, 1], [context.create_descriptor_set([fft_buffer, _hull_buffer, views[0]], output_shader, 0)], output_shader)
	_source_set = context.create_descriptor_set([fft_buffer, _hull_buffer, _foam_buffer, motion, feedback_buffer, surface], _foam_shader, 0)
	_pipelines[&'foam'] = context.create_pipeline([groups_16, groups_16, 1], [], _foam_shader)
	var transport_set := context.create_descriptor_set([_foam_buffer, motion, surface, flow, foam_views[0], flow_map], transport_shader, 0)
	_pipelines[&'transport'] = context.create_pipeline([groups_16, groups_16, 1], [transport_set], transport_shader)
	var mip_pipelines : Array[Callable] = []
	for mip_step in _mip_steps:
		var groups := ceili((map_size >> (mip_step.x + 1)) / 16.0)
		mip_pipelines.push_back(context.create_pipeline([groups, groups, 2], [_mip_sets[0]], mip_chain_shader))
	_pipelines[&'mip_chain'] = mip_pipelines
	if context.failed:
		return

	var compute_list := context.compute_list_begin()
	_pipelines[&'butterfly'].call(context, compute_list)
	context.compute_list_end()


## Moves the window with camera (null keeps it where it is) and simulates delta seconds:
## the waves and foam of the hulls in disturbances (owner instance id -> GREWaterDisturbance),
## on water water_depth meters deep whose surface drifts at drift (m/s, world space).
func step(delta : float, camera : Camera3D, disturbances : Dictionary, water_depth : float, drift : Vector3,
		disp_a := RID(), disp_b := RID(), cascade_data := PackedByteArray(), cascade_count := 0,
		whitecap_threshold := 0.28, whitecap_generation := 6.0, wind_speed := 0.0) -> void:
	assert(context != null and not context.failed, "GREOceanInteraction.step() needs working GPU resources.")
	if delta <= 0.0:
		return
	var wave_count := _bind_surface(disp_a, disp_b, cascade_data, cascade_count)
	if wave_count < 0:
		return
	var window_size := map_size * cell_size
	if camera != null:
		_window_center = Vector2(camera.global_position.x, camera.global_position.z)
	@warning_ignore("integer_division")
	var origin := Vector2i((_window_center / cell_size).floor()) - Vector2i(map_size / 2, map_size / 2)
	var previous_origin := _origin if _has_origin else origin
	_origin = origin
	_has_origin = true
	var hull_count := _write_hulls(delta, disturbances)
	resolved_hull = null
	# The foam's data drifts in whole cells (never resampled, so never blurred); the rest
	# carries over as an offset the foam pass and the water apply, so it moves smoothly.
	_foam_drift += Vector2(drift.x, drift.z) * delta
	var shift := Vector2i((_foam_drift / cell_size).floor())
	_foam_drift -= Vector2(shift) * cell_size

	var push_fft_forward := GRERenderingContext.create_push_constant([0, 1, -1.0])
	var push_fft_inverse := GRERenderingContext.create_push_constant([0, 1, 1.0])
	var push_transpose := GRERenderingContext.create_push_constant([0, 1])
	var compute_list := context.compute_list_begin()
	_pipelines[&'source'].call(context, compute_list, GRERenderingContext.create_push_constant([
		origin.x, origin.y, previous_origin.x, previous_origin.y,
		cell_size, hull_count, BORDER_SHARE * window_size, BORDER_DAMPING, delta]))
	_fft(compute_list, push_fft_forward, push_transpose)
	context.compute_list_add_barrier(compute_list)
	_pipelines[&'evolve'].call(context, compute_list, GRERenderingContext.create_push_constant([cell_size, water_depth, VISCOSITY, DAMPING, delta]))
	_fft(compute_list, push_fft_inverse, push_transpose)
	for pass_index in 2:
		context.compute_list_add_barrier(compute_list)
		_pipelines[&'output'].call(context, compute_list, GRERenderingContext.create_push_constant([pass_index, origin.x, origin.y, cell_size, hull_count, MAX_HEIGHT, MAX_SLOPE]))
	# Deposit exactly once per tick, before any local transport substeps.
	_pipelines[&'foam'].call(context, compute_list, GRERenderingContext.create_push_constant([
		origin.x, origin.y, previous_origin.x, previous_origin.y, shift.x, shift.y, _foam_read_half, hull_count,
		cell_size, delta, exp(-delta / FOAM_LIFETIME), FOAM_REACH, CREST_FOAM_SLOPE, CREST_FOAM_RATE, CREST_FOAM_MAX_COVERAGE,
		_foam_drift.x, _foam_drift.y, foam_sources, int(foam_sources != _last_foam_sources), wave_count, 0.0,
		whitecap_threshold, whitecap_generation, wind_speed]), [_source_set, _wave_set])
	_last_foam_sources = foam_sources
	_foam_read_half = 1 - _foam_read_half
	_transport(compute_list, delta)
	for i in _mip_steps.size():
		context.compute_list_add_barrier(compute_list)
		_pipelines[&'mip_chain'][i].call(context, compute_list, GRERenderingContext.create_push_constant([map_size >> _mip_steps[i].x, _mip_steps[i].y]), [_mip_sets[i]])
	context.compute_list_end()


func _transport(compute_list : int, delta : float) -> void:
	# 3.6 m/s maximum slide. The shader limits speed for pathological
	# frame gaps and tiny cells once the substep budget is exhausted.
	var wet := (foam_sources & _TRANSPORT) != 0
	var steps := clampi(ceili(3.6 * delta / (0.30 * cell_size)), 1, 6) if wet else 1
	for sub in steps:
		var params := GRERenderingContext.create_push_constant([
			_origin.x, _origin.y, cell_size, delta / steps, _foam_read_half, 0, sub == steps - 1, wet])
		for phase in 2:
			context.compute_list_add_barrier(compute_list)
			params.encode_u32(5 * 4, phase)
			_pipelines[&'transport'].call(context, compute_list, params)
		_foam_read_half = 1 - _foam_read_half


# UniformSetCacheRD retires the set with its textures when a spectrum
# rebuild swaps the wave arrays. Standalone interaction has a flat surface.
func _bind_surface(a : RID, b : RID, records : PackedByteArray, layers : int) -> int:
	var stride := GREOceanSurfaceQueries.BYTES_PER_CASCADE
	if layers < 0 or layers > _MAX_CASCADES or (layers > 0 and (not a.is_valid() or not b.is_valid() or records.size() < layers * stride)):
		push_error("GREOceanInteraction: invalid cascade inputs, using flat foam transport.")
		layers = 0
	if layers == 0:
		a = _flat_array
		b = _flat_array
	else:
		context.device.buffer_update(_cascade_buffer.rid, 0, layers * stride, records)
	if a != _bound_a or b != _bound_b or not context.device.uniform_set_is_valid(_wave_set):
		_wave_set = UniformSetCacheRD.get_cache(_foam_shader, 1, [
			GRERenderingContext.buffer_uniform(0, _cascade_buffer.rid),
			GRERenderingContext.sampled_uniform(1, _wave_sampler, a),
			GRERenderingContext.sampled_uniform(2, _wave_sampler, b)])
		if not _wave_set.is_valid():
			if layers > 0:
				push_error("GREOceanInteraction: cannot bind wave maps. Using flat foam transport.")
				return _bind_surface(_flat_array, _flat_array, PackedByteArray(), 0)
			push_error("GREOceanInteraction: cannot bind flat foam surface.")
			return -1
		_bound_a = a
		_bound_b = b
	return layers


## The window the map covers: centre (world x, z), half size (m) and 1 / size (the map's
## uv per meter). Matches interaction_window in water.gdshaderinc.
func get_window() -> Vector4:
	var window_size := map_size * cell_size
	@warning_ignore("integer_division")
	var center := (Vector2(_origin) + Vector2(map_size / 2, map_size / 2)) * cell_size
	return Vector4(center.x, center.y, window_size * 0.5, 1.0 / window_size)


## The window's first cell (x, z): it covers cells origin to origin + map_size - 1.
func get_origin() -> Vector2i:
	return _origin


## Where this tick's external deposits will land after the drift advances.
func deposit_offset(delta : float, drift : Vector2) -> Vector2:
	return (_foam_drift + drift * delta).posmod(cell_size)


## Where the foam lies relative to its cells (m, world x and z): the drift not yet moved
## by whole cells. The water samples the foam map that much upwind
## (interaction_foam_offset in water.gdshaderinc).
func get_foam_offset() -> Vector2:
	return _foam_drift


## Rows, transpose, rows (fft_compute.glsl, transpose.glsl): from the input half into
## the output half, transposed. Each pass reads what the one before wrote.
func _fft(compute_list : int, push_fft : PackedByteArray, push_transpose : PackedByteArray) -> void:
	context.compute_list_add_barrier(compute_list)
	_pipelines[&'fft'].call(context, compute_list, push_fft)
	context.compute_list_add_barrier(compute_list)
	_pipelines[&'transpose'].call(context, compute_list, push_transpose)
	context.compute_list_add_barrier(compute_list)
	_pipelines[&'fft'].call(context, compute_list, push_fft)


## Uploads the hulls nearest the window's centre whose footprint reaches into it, each
## with its pose at the last step moved along with the water since (first seen: its
## pose now, so a hull appearing makes no wave). Returns how many.
func _write_hulls(delta : float, disturbances : Dictionary) -> int:
	var half_size := map_size * cell_size * 0.5
	var candidates : Array[Array] = []
	for owner_id : int in disturbances:
		var disturbance : GREWaterDisturbance = disturbances[owner_id]
		var offset := Vector2(disturbance.position.x, disturbance.position.z) - _window_center
		if maxf(absf(offset.x), absf(offset.y)) > half_size + disturbance.half_extents.length():
			continue
		candidates.push_back([offset.length_squared(), owner_id, disturbance])
	candidates.sort_custom(func(a : Array, b : Array) -> bool: return a[0] < b[0])
	if candidates.size() > MAX_DISTURBANCES:
		if not _too_many_reported:
			push_error("GREOceanSystem: %d hulls are in the interactive wave window; only the %d nearest make waves." % [candidates.size(), MAX_DISTURBANCES])
			_too_many_reported = true
		candidates.resize(MAX_DISTURBANCES)
	var data := PackedFloat32Array()
	data.resize(MAX_DISTURBANCES * FLOATS_PER_HULL)
	var next_previous := {}
	for i in candidates.size():
		var owner_id : int = candidates[i][1]
		var disturbance : GREWaterDisturbance = candidates[i][2]
		var now := _hull_record(disturbance)
		var previous : PackedFloat32Array = now.duplicate()
		if _previous.has(owner_id):
			previous = _previous[owner_id].duplicate()
			previous[0] += disturbance.water_velocity.x * delta
			previous[1] += disturbance.water_velocity.z * delta
			if Vector2(now[0] - previous[0], now[1] - previous[1]).length() > MAX_STEP_SHARE * maxf(now[4], now[5]):
				previous = now.duplicate()
		for j in 8:
			data[i * FLOATS_PER_HULL + j] = now[j]
			data[i * FLOATS_PER_HULL + 8 + j] = previous[j]
		if disturbance != resolved_hull and now[7] > 0.0:
			data[i * FLOATS_PER_HULL + 16] = clampf(disturbance.wave_strength, 0.0, 1.0)
		# Unresolved roll-up of the separated shear layers. Integrate a
		# Strouhal-style cycle by distance through water, not global time.
		# A momentary turn or stop cannot leave a row of stationary vortices.
		var distance := Vector2(now[0] - previous[0], now[1] - previous[1]).dot(Vector2(now[2], now[3]))
		var beam := 2.0 * now[5]
		var phase := previous[8]
		if now[7] > 0.0 and absf(distance) > delta and (foam_sources & _SEPARATION) != 0 and (foam_sources & _TRANSPORT) != 0:
			var advance := absf(distance) * lerpf(0.28, 0.21, smoothstep(1.4, 4.0, now[6])) / beam
			var speed := absf(distance) / delta
			var response := smoothstep(1.0, 4.0, speed) * smoothstep(0.0, now[5] * 0.18, now[7])
			# Relative immersion and yaw modulate each release. Integrating
			# the pulse over this tick avoids frame-rate-dependent shedding.
			var plunge := tanh((now[7] - previous[7]) / delta)
			var yaw := Vector2(previous[2], previous[3]).angle_to(Vector2(now[2], now[3]))
			var turning := clampf(yaw * now[4] / distance, -0.5, 0.5)
			var strength := response * minf(1.6, 0.19 * speed) * clampf(disturbance.wave_strength, 0.0, 1.0)
			for side in 2:
				var t := fposmod(phase + side * 0.5, 1.0)
				var end := t + advance
				var pulse := floorf(end) + smoothstep(0.0, 0.115, fmod(end, 1.0)) - smoothstep(0.0, 0.115, t)
				var bias := 1.0 + 0.36 * plunge + (turning if side == 0 else -turning)
				data[i * FLOATS_PER_HULL + 17 + side] = minf(strength * bias, 2.0) * minf(pulse, 1.0)
			data[i * FLOATS_PER_HULL + 19] = signf(distance)
			phase = fposmod(phase + advance, 1.0)
		now[8] = phase
		next_previous[owner_id] = now
	_previous = next_previous
	var bytes := data.to_byte_array()
	context.device.buffer_update(_hull_buffer.rid, 0, bytes.size(), bytes)
	return candidates.size()


## A pose and shape of InteractionHull (interaction_common.glslinc).
func _hull_record(disturbance : GREWaterDisturbance) -> PackedFloat32Array:
	var forward := Vector2(disturbance.forward.x, disturbance.forward.z)
	forward = forward.normalized() if forward.length_squared() > 1e-8 else Vector2(0.0, -1.0)
	var half_extents := disturbance.half_extents.max(Vector2(cell_size, cell_size))
	return PackedFloat32Array([
		disturbance.position.x, disturbance.position.z, forward.x, forward.y,
		half_extents.x, half_extents.y, clampf(disturbance.shape_exponent, 1.0, 16.0),
		maxf(disturbance.depth, 0.0) * maxf(disturbance.wave_strength, 0.0), 0.0,
	])


func _notification(what : int) -> void:
	if what == NOTIFICATION_PREDELETE and context != null:
		context.free()
