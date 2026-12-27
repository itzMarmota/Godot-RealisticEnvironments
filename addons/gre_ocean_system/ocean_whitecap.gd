class_name GREOceanWhitecap
extends RefCounted
## Shared natural whitecaps at every viewing distance inside a 1 km window.
## History follows the sea even when interactive waves are disabled. Wake
## deposits and their lifetime are owned separately by GREOceanInteraction.

const SHADER_DIR := 'res://addons/gre_ocean_system/shaders/compute/'
const MAP_SIZE := 1024
const CELL_SIZE := 1.0
const _MAX_CASCADES := 8

## Check context.failed after init_gpu().
var context : GRERenderingContext
## The mipmapped natural whitecap texture: (total coverage, active front, flow_vx, flow_vz).
var map : GRERenderingContext.Descriptor

var _state_buffer : GRERenderingContext.Descriptor
var _cascade_buffer : GRERenderingContext.Descriptor
var _wave_sampler := RID()
var _flat_array := RID()
var _step_shader := RID()
var _step_set := RID()
var _wave_set := RID()
var _bound_a := RID()
var _bound_b := RID()
var _pipelines : Dictionary = {}
var _mip_count := 0
var _mip_sets : Array[RID] = []
var _mip_steps : Array[Vector2i] = []

var _window_center := Vector2.ZERO
var _origin := Vector2i.ZERO
var _has_origin := false
var _foam_drift := Vector2.ZERO
var _read_half := 0
var _needs_reset := true
var _binding_error := false


func init_gpu() -> void:
	assert(context == null, "GREOceanWhitecap.init_gpu() must only be called once.")
	context = GRERenderingContext.new(RenderingServer.get_rendering_device())
	_step_shader = context.load_shader(SHADER_DIR + 'whitecap_step.glsl')
	var mip_chain_shader := context.load_shader(SHADER_DIR + 'mip_chain.glsl')
	if context.failed:
		return

	var stages := int(round(log(MAP_SIZE) / log(2.0)))
	_mip_count = stages + 1
	_mip_steps.clear()
	var source_level := 0
	while source_level < _mip_count - 1:
		var levels := mini(GREWaveGenerator.MIP_LEVELS_PER_DISPATCH, _mip_count - 1 - source_level)
		_mip_steps.push_back(Vector2i(source_level, levels))
		source_level += levels

	_state_buffer = context.create_storage_buffer(MAP_SIZE * MAP_SIZE * 2 * 16)
	_cascade_buffer = context.create_storage_buffer(_MAX_CASCADES * GREOceanSurfaceQueries.BYTES_PER_CASCADE)
	_wave_sampler = context.create_sampler(GRERenderingContext.linear_sampler_state(RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT, true))
	_flat_array = context.create_texture_rid(RenderingDevice.TEXTURE_TYPE_2D_ARRAY, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT,
		Vector3i(1, 1, 1), RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT, 1)
	var usage := RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	map = context.create_texture(Vector2i(MAP_SIZE, MAP_SIZE), RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage, 0, [], _mip_count)
	if context.failed:
		return
	context.device.texture_clear(map.rid, Color(0, 0, 0, 0), 0, _mip_count, 0, 1)

	var views : Array[GRERenderingContext.Descriptor] = []
	for mip in _mip_count:
		views.push_back(context.create_texture_slice_view(map, 0, mip))
	for mip_step in _mip_steps:
		var chain : Array[GRERenderingContext.Descriptor] = []
		for _slot in 2:
			chain.push_back(views[mip_step.x])
			for level in GREWaveGenerator.MIP_LEVELS_PER_DISPATCH:
				chain.push_back(views[mip_step.x + mini(level + 1, mip_step.y)])
		_mip_sets.push_back(context.create_descriptor_set(chain, mip_chain_shader, 0))

	@warning_ignore("integer_division")
	var groups_16 := MAP_SIZE / 16
	_step_set = context.create_descriptor_set([_state_buffer, views[0]], _step_shader, 0)
	_pipelines[&'step'] = context.create_pipeline([groups_16, groups_16, 1], [], _step_shader)
	var mip_pipelines : Array[Callable] = []
	for mip_step in _mip_steps:
		var groups := ceili((MAP_SIZE >> (mip_step.x + 1)) / 16.0)
		mip_pipelines.push_back(context.create_pipeline([groups, groups, 1], [_mip_sets[0]], mip_chain_shader))
	_pipelines[&'mip_chain'] = mip_pipelines


func reset() -> void:
	_needs_reset = true


func step(delta : float, camera : Camera3D, drift : Vector3, wind_speed : float, wind_dir : Vector2,
		threshold : float, generation : float, lifetime : float,
		disp_a : RID, disp_b : RID, cascade_data : PackedByteArray, cascade_count : int) -> void:
	assert(context != null and not context.failed, "GREOceanWhitecap.step() needs working GPU resources.")
	if delta <= 0.0:
		return
	var wave_count := _bind_surface(disp_a, disp_b, cascade_data, cascade_count)
	if wave_count < 0:
		_needs_reset = true
		return
	if camera != null:
		_window_center = Vector2(camera.global_position.x, camera.global_position.z)
	@warning_ignore("integer_division")
	var origin := Vector2i((_window_center / CELL_SIZE).floor()) - Vector2i(MAP_SIZE / 2, MAP_SIZE / 2)
	var previous_origin := _origin if _has_origin else origin
	_origin = origin
	_has_origin = true

	_foam_drift += Vector2(drift.x, drift.z) * delta
	var shift := Vector2i((_foam_drift / CELL_SIZE).floor())
	_foam_drift -= Vector2(shift) * CELL_SIZE

	var compute_list := context.compute_list_begin()
	_pipelines[&'step'].call(context, compute_list, GRERenderingContext.create_push_constant([
		origin.x, origin.y, previous_origin.x, previous_origin.y,
		shift.x, shift.y, _read_half, wave_count,
		CELL_SIZE, delta, _foam_drift.x, _foam_drift.y,
		threshold, generation, lifetime, wind_speed,
		wind_dir.x, wind_dir.y, 0.0, int(_needs_reset)
	]), [_step_set, _wave_set])
	_needs_reset = wave_count == 0
	_read_half = 1 - _read_half
	for i in _mip_steps.size():
		context.compute_list_add_barrier(compute_list)
		_pipelines[&'mip_chain'][i].call(context, compute_list,
			GRERenderingContext.create_push_constant([MAP_SIZE >> _mip_steps[i].x, _mip_steps[i].y]), [_mip_sets[i]])
	context.compute_list_end()


func _bind_surface(a : RID, b : RID, records : PackedByteArray, layers : int) -> int:
	var stride := GREOceanSurfaceQueries.BYTES_PER_CASCADE
	if layers < 0 or layers > _MAX_CASCADES or (layers > 0 and (not a.is_valid() or not b.is_valid() or records.size() < layers * stride)):
		push_error("GREOceanWhitecap: invalid wave inputs, aging existing whitecaps only.")
		layers = 0
	if layers == 0:
		a = _flat_array
		b = _flat_array
	else:
		context.device.buffer_update(_cascade_buffer.rid, 0, layers * stride, records)
	if a != _bound_a or b != _bound_b or not context.device.uniform_set_is_valid(_wave_set):
		_wave_set = UniformSetCacheRD.get_cache(_step_shader, 1, [
			GRERenderingContext.buffer_uniform(0, _cascade_buffer.rid),
			GRERenderingContext.sampled_uniform(1, _wave_sampler, a),
			GRERenderingContext.sampled_uniform(2, _wave_sampler, b)])
		if not _wave_set.is_valid():
			if not _binding_error:
				push_error("GREOceanWhitecap: cannot bind wave maps. Clearing whitecaps until bindings recover.")
				context.device.texture_clear(map.rid, Color(0, 0, 0, 0), 0, _mip_count, 0, 1)
				_binding_error = true
			return -1
		_binding_error = false
		_bound_a = a
		_bound_b = b
	return layers


## The window the natural whitecap map covers: centre (world x, z), half size (m) and 1 / size.
func get_window() -> Vector4:
	var window_size := MAP_SIZE * CELL_SIZE
	@warning_ignore("integer_division")
	var center := (Vector2(_origin) + Vector2(MAP_SIZE / 2, MAP_SIZE / 2)) * CELL_SIZE
	return Vector4(center.x, center.y, window_size * 0.5, 1.0 / window_size)


## Subcell drift remainder (m, world x and z).
func get_foam_offset() -> Vector2:
	return _foam_drift


func _notification(what : int) -> void:
	if what == NOTIFICATION_PREDELETE and context != null:
		context.free()
