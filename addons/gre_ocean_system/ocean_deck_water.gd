class_name GREOceanDeckWater extends RefCounted
## Ship-local 2.5D shallow-water green-water solver, 3D hull ocean mask manager and
## displaced deck-water mesh renderer for GREOceanSystem (internal).
##
## Manages up to MAX_SHIPS concurrent hulls near the camera:
## - Uploads each hull's baked GREHullTopography once into a shared 2D texture array so
##   water.gdshaderinc masks out open-ocean ghost waves inside 3D hull cavities.
## - Steps deck_swe.glsl (SUBSTEPS per physics tick) on floodable decks and open bilges,
##   coupling live multi-cascade FFT + interactive ocean waves, slamming run-up, 6-DOF
##   ship accelerations, obstacle diffraction, deck wetting and scupper drainage.
## - Reduces deck water volume and centre of mass via deck_reduce.glsl (async readback,
##   zero GPU stall) so GREBuoyantBody feels the real weight and pitch/roll moment of
##   green water taken over the bow.

const SHADER_DIR := 'res://addons/gre_ocean_system/shaders/compute/'
const DECK_SHADER := preload('res://addons/gre_ocean_system/shaders/spatial/deck_water.gdshader')
const MAX_SHIPS := 4
const MAX_CASCADES := 8
const CASCADE_BUFFER_BYTES := MAX_CASCADES * GREOceanSurfaceQueries.FLOATS_PER_CASCADE * 4
const MAX_WATERFALL_SOURCES := 1024
const INTAKE_BUFFER_BYTES := MAX_SHIPS * GREHullTopography.GRID_WIDTH * GREHullTopography.GRID_HEIGHT * 16
const WATERFALL_BUFFER_BYTES := 16 + MAX_WATERFALL_SOURCES * 32
const GRID_WIDTH := GREHullTopography.GRID_WIDTH
const GRID_HEIGHT := GREHullTopography.GRID_HEIGHT
const SUBSTEPS := 6
## Floats per DeckShip record (two mat4s + seven vec4s = 60 floats).
const FLOATS_PER_SHIP := 60
const MAX_SHIP_DISTANCE := 150.0
const RENDER_PRIORITY := -19

## Check context.failed after init_gpu().
var context : GRERenderingContext
## Texture2DArrayRD wrappers bound to water_material (hull masking) and deck materials.
var topography_texture : Texture2DArrayRD
var state_texture : Texture2DArrayRD
var aux_texture : Texture2DArrayRD

var _swe_shader := RID()
var _swe_pipeline := RID()
var _reduce_shader := RID()
var _reduce_pipeline := RID()

var _ship_buffer : GRERenderingContext.Descriptor
var _load_buffer : GRERenderingContext.Descriptor
var _cascade_buffer : GRERenderingContext.Descriptor
var intake_buffer : GRERenderingContext.Descriptor
var waterfall_buffer : GRERenderingContext.Descriptor
var _dummy_feedback : GRERenderingContext.Descriptor
var _dummy_inter_state : GRERenderingContext.Descriptor
var _dummy_disp_array := RID()
var _displacement_sampler := RID()

var _topo_rid := RID()
var _state_rids : Array[RID] = [RID(), RID()]
var _aux_rids : Array[RID] = [RID(), RID()]
## Read index (0 or 1) holding the latest completed SWE state.
var _read_parity := 0

var _swe_set0_cache := {}
var _ocean_set1_cache := {}
var _reduce_sets : Array[RID] = [RID(), RID()]

## Slot state per layer 0..MAX_SHIPS-1: {owner_id, topography_id, last_frame, has_deck,
## prev_lin_vel, prev_ang_local, has_kinematics}.
var _slots : Array[Dictionary] = []
var _frame_counter := 0

## Active hull mask uniforms pushed to water.gdshaderinc each tick.
var active_mask_count := 0
var active_ship_layers := 0
var active_world_to_local : Array[Transform3D] = []
var active_grid_bounds : Array[Vector4] = []
var active_height_limits : Array[Vector2] = []

## MeshInstance3D pool parented to GREOceanSystem (internal children, never saved).
var _mesh_instances : Array[MeshInstance3D] = []
var _materials : Array[ShaderMaterial] = []
var _grid_mesh : ArrayMesh

## Async readback state for two-way deck-water load feedback.
var _readback_pending := false
var _readback_owners : PackedInt64Array = PackedInt64Array()
var _latest_loads := {} # owner_id -> Vector4(volume_m3, com_x, com_y, com_z)
var _released := false


func init_gpu(parent_node : Node3D, base_water_material : ShaderMaterial) -> void:
	assert(context == null, "GREOceanDeckWater.init_gpu() must only be called once.")
	context = GRERenderingContext.new(RenderingServer.get_rendering_device())
	var rd := context.device

	_swe_shader = context.load_shader(SHADER_DIR + 'deck_swe.glsl')
	_reduce_shader = context.load_shader(SHADER_DIR + 'deck_reduce.glsl')
	if context.failed:
		return
	_swe_pipeline = rd.compute_pipeline_create(_swe_shader)
	_reduce_pipeline = rd.compute_pipeline_create(_reduce_shader)
	if not _swe_pipeline.is_valid() or not _reduce_pipeline.is_valid():
		context.failed = true
		return

	_ship_buffer = context.create_storage_buffer(MAX_SHIPS * FLOATS_PER_SHIP * 4)
	_load_buffer = context.create_storage_buffer(MAX_SHIPS * 16)
	_cascade_buffer = context.create_storage_buffer(CASCADE_BUFFER_BYTES)
	intake_buffer = context.create_storage_buffer(INTAKE_BUFFER_BYTES)
	waterfall_buffer = context.create_storage_buffer(WATERFALL_BUFFER_BYTES)
	_dummy_feedback = context.create_storage_buffer(16)
	_dummy_inter_state = context.create_storage_buffer(16)
	if context.failed:
		return
	rd.buffer_clear(intake_buffer.rid, 0, INTAKE_BUFFER_BYTES)
	rd.buffer_clear(waterfall_buffer.rid, 0, WATERFALL_BUFFER_BYTES)

	var usage := (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	)
	_topo_rid = _create_array_texture(rd, RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT, usage)
	_state_rids[0] = _create_array_texture(rd, RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT, usage)
	_state_rids[1] = _create_array_texture(rd, RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT, usage)
	_aux_rids[0] = _create_array_texture(rd, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage)
	_aux_rids[1] = _create_array_texture(rd, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, usage)

	# 1x1 dummy 2D array texture for flat-ocean fallback when no wave cascades are active.
	var dummy_fmt := RDTextureFormat.new()
	dummy_fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D_ARRAY
	dummy_fmt.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	dummy_fmt.width = 1
	dummy_fmt.height = 1
	dummy_fmt.array_layers = 1
	dummy_fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	_dummy_disp_array = rd.texture_create(dummy_fmt, RDTextureView.new())

	if (
		not _topo_rid.is_valid()
		or not _state_rids[0].is_valid()
		or not _state_rids[1].is_valid()
		or not _aux_rids[0].is_valid()
		or not _aux_rids[1].is_valid()
		or not _dummy_disp_array.is_valid()
	):
		push_error("GREOceanDeckWater: failed to allocate GPU array textures; deck water is disabled.")
		context.failed = true
		return

	rd.texture_clear(_topo_rid, Color(0, 0, 0, 0), 0, 1, 0, MAX_SHIPS)
	for p in 2:
		rd.texture_clear(_state_rids[p], Color(0, 0, 0, 0), 0, 1, 0, MAX_SHIPS)
		rd.texture_clear(_aux_rids[p], Color(0, 0, 0, 0), 0, 1, 0, MAX_SHIPS)
	rd.texture_clear(_dummy_disp_array, Color(0, 0, 0, 0), 0, 1, 0, 1)

	_displacement_sampler = rd.sampler_create(GRERenderingContext.linear_sampler_state(RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT))

	for p in 2:
		var u_ships := RDUniform.new()
		u_ships.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u_ships.binding = 0
		u_ships.add_id(_ship_buffer.rid)
		var u_topo := RDUniform.new()
		u_topo.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
		u_topo.binding = 1
		u_topo.add_id(_topo_rid)
		var u_state := RDUniform.new()
		u_state.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
		u_state.binding = 2
		u_state.add_id(_state_rids[p])
		var u_loads := RDUniform.new()
		u_loads.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u_loads.binding = 3
		u_loads.add_id(_load_buffer.rid)
		_reduce_sets[p] = rd.uniform_set_create([u_ships, u_topo, u_state, u_loads], _reduce_shader, 0)

	topography_texture = Texture2DArrayRD.new()
	topography_texture.texture_rd_rid = _topo_rid
	state_texture = Texture2DArrayRD.new()
	state_texture.texture_rd_rid = _state_rids[0]
	aux_texture = Texture2DArrayRD.new()
	aux_texture.texture_rd_rid = _aux_rids[0]

	for i in MAX_SHIPS:
		_slots.push_back({
			&'owner_id': 0,
			&'topography_id': 0,
			&'last_frame': -1,
			&'has_deck': false,
			&'prev_lin_vel': Vector3.ZERO,
			&'prev_ang_local': Vector3.ZERO,
			&'has_kinematics': false,
			&'bounds_min': Vector2.ZERO,
			&'bounds_size': Vector2.ONE,
			&'cell_size': Vector2(0.05, 0.05),
			&'hull_top_max': 2.0,
			&'body_transform': Transform3D.IDENTITY,
		})

	_grid_mesh = _build_subdivided_grid_mesh(GRID_WIDTH, GRID_HEIGHT)
	for i in MAX_SHIPS:
		var mat := ShaderMaterial.new()
		mat.shader = DECK_SHADER
		mat.render_priority = RENDER_PRIORITY
		mat.set_shader_parameter(&'ship_layer', float(i))
		mat.set_shader_parameter(&'hull_topography', topography_texture)
		mat.set_shader_parameter(&'deck_state', state_texture)
		mat.set_shader_parameter(&'deck_aux', aux_texture)
		_copy_shared_parameters_from_water(mat, base_water_material)
		_materials.push_back(mat)

		var mi := MeshInstance3D.new()
		mi.name = "OceanDeckWater_%d" % i
		mi.mesh = _grid_mesh
		mi.material_override = mat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.extra_cull_margin = 64.0
		mi.top_level = true
		mi.visible = false
		parent_node.add_child(mi, false, Node.INTERNAL_MODE_BACK)
		_mesh_instances.push_back(mi)


## Deterministically frees all GPU resources and internal child meshes owned by this
## solver before RenderingDevice shutdown (do not rely on GC when an async readback
## callback is still queued).
func release() -> void:
	if _released:
		return
	_released = true
	if topography_texture != null:
		topography_texture.texture_rd_rid = RID()
	if state_texture != null:
		state_texture.texture_rd_rid = RID()
	if aux_texture != null:
		aux_texture.texture_rd_rid = RID()
	for mi in _mesh_instances:
		if is_instance_valid(mi):
			mi.material_override = null
			if mi.get_parent() != null:
				mi.get_parent().remove_child(mi)
			mi.free()
	_mesh_instances.clear()
	_materials.clear()
	if context != null:
		var rd := context.device
		if rd != null:
			for set_rid : RID in _swe_set0_cache.values():
				if set_rid.is_valid() and rd.uniform_set_is_valid(set_rid):
					rd.free_rid(set_rid)
			for set_rid : RID in _ocean_set1_cache.values():
				if set_rid.is_valid() and rd.uniform_set_is_valid(set_rid):
					rd.free_rid(set_rid)
			for set_rid in _reduce_sets:
				if set_rid.is_valid() and rd.uniform_set_is_valid(set_rid):
					rd.free_rid(set_rid)
			if _displacement_sampler.is_valid():
				rd.free_rid(_displacement_sampler)
			if _dummy_disp_array.is_valid():
				rd.free_rid(_dummy_disp_array)
			if _topo_rid.is_valid():
				rd.free_rid(_topo_rid)
			for p in 2:
				if _state_rids[p].is_valid():
					rd.free_rid(_state_rids[p])
				if _aux_rids[p].is_valid():
					rd.free_rid(_aux_rids[p])
		context.free()
		context = null
	_swe_set0_cache.clear()
	_ocean_set1_cache.clear()


func _notification(what : int) -> void:
	if what == NOTIFICATION_PREDELETE and context != null:
		context.free()
		context = null


## Exposes shared GPU ship buffer and topography array RIDs for GREOceanFluid3D coupling.
func get_ship_buffer_rid() -> RID:
	return _ship_buffer.rid if _ship_buffer != null else RID()


func get_topography_rid() -> RID:
	return _topo_rid


## Clears cached wave displacement uniform sets when GREWaveGenerator rebuilds its maps.
func clear_wave_uniform_set_cache() -> void:
	_ocean_set1_cache.clear()


## Clears cached interaction uniform sets when GREOceanInteraction rebuilds its buffers.
func clear_interaction_uniform_set_cache() -> void:
	_swe_set0_cache.clear()


## Assigns render layers to deck water meshes (matches the ocean's water layer so planar
## reflections do not render deck water from below).
func set_render_layers(layer_mask : int) -> void:
	for mi in _mesh_instances:
		if is_instance_valid(mi):
			mi.layers = layer_mask


## Enables or disables screen-space reflections on flooded decks and wet wood.
func set_screen_space_reflections(enabled : bool) -> void:
	for mat in _materials:
		mat.set_shader_parameter(&'screen_space_reflections_enabled', enabled)


## Forwards a shared optical or sky shader parameter from GREOceanSystem to every deck
## water material that declares it.
func set_shader_parameter(param : StringName, value : Variant) -> void:
	if param == &'hull_topography' or param == &'screen_space_reflections_enabled':
		return
	for mat in _materials:
		mat.set_shader_parameter(param, value)


## Updates per-frame visual uniforms (deck_time and interpolated ship transforms).
func update_visuals(time_sec : float, disturbances : Dictionary) -> void:
	for i in MAX_SHIPS:
		var mat := _materials[i]
		var mi := _mesh_instances[i]
		var owner_id : int = _slots[i][&'owner_id']
		if owner_id == 0 or not _slots[i][&'has_deck']:
			mi.visible = false
			continue
		var d : GREWaterDisturbance = disturbances.get(owner_id)
		if d == null or d.deck_water_strength <= 0.0:
			mi.visible = false
			continue
		mi.global_transform = d.body_transform
		mi.visible = true
		mat.set_shader_parameter(&'deck_time', time_sec)


## Steps the SWE simulation for this physics tick, updates 3D hull mask arrays for
## water.gdshaderinc, and kicks off async deck-load readback for GREBuoyantBody.
func step(
	delta : float,
	camera : Camera3D,
	disturbances : Dictionary,
	disp_a_rid : RID,
	disp_b_rid : RID,
	cascade_data : PackedByteArray,
	cascade_count : int,
	water_level : float,
	drift : Vector3,
	interaction : GREOceanInteraction,
	intensity_scale : float
) -> Dictionary:
	assert(context != null and not context.failed, "GREOceanDeckWater.step() requires initialized GPU resources.")
	_frame_counter += 1
	var rd := context.device
	var cam_pos := camera.global_position if camera != null else Vector3.ZERO
	var gravity_vec : Vector3 = (
		ProjectSettings.get_setting("physics/3d/default_gravity_vector", Vector3.DOWN)
		* float(ProjectSettings.get_setting("physics/3d/default_gravity", 9.8))
	)

	# 1. Select up to MAX_SHIPS nearest hulls with baked topography.
	var candidates : Array = []
	for owner_id : int in disturbances:
		var d : GREWaterDisturbance = disturbances[owner_id]
		if d == null or d.topography == null:
			continue
		var dist_sq := d.body_transform.origin.distance_squared_to(cam_pos)
		if camera != null and dist_sq > MAX_SHIP_DISTANCE * MAX_SHIP_DISTANCE:
			continue
		candidates.push_back([dist_sq, owner_id, d])
	candidates.sort_custom(func(a : Array, b : Array) -> bool: return float(a[0]) < float(b[0]))
	if candidates.size() > MAX_SHIPS:
		candidates.resize(MAX_SHIPS)

	# 2. Match candidates to persistent layer slots so SWE state & topography stay in place.
	var assigned_slot_for_candidate := PackedInt32Array()
	assigned_slot_for_candidate.resize(candidates.size())
	assigned_slot_for_candidate.fill(-1)
	var slot_used := PackedByteArray()
	slot_used.resize(MAX_SHIPS)
	slot_used.fill(0)

	for ci in candidates.size():
		var owner_id : int = candidates[ci][1]
		for si in MAX_SHIPS:
			if _slots[si][&'owner_id'] == owner_id:
				assigned_slot_for_candidate[ci] = si
				slot_used[si] = 1
				break

	for ci in candidates.size():
		if assigned_slot_for_candidate[ci] >= 0:
			continue
		var best_slot := -1
		var oldest_frame := _frame_counter + 1
		for si in MAX_SHIPS:
			if slot_used[si] != 0:
				continue
			var lf : int = _slots[si][&'last_frame']
			if lf < oldest_frame:
				oldest_frame = lf
				best_slot = si
		if best_slot >= 0:
			assigned_slot_for_candidate[ci] = best_slot
			slot_used[best_slot] = 1

	# Clear unused slots.
	for si in MAX_SHIPS:
		if slot_used[si] == 0:
			_slots[si][&'owner_id'] = 0
			_slots[si][&'has_deck'] = false
			_slots[si][&'has_kinematics'] = false
			_mesh_instances[si].visible = false

	# 3. Upload any changed topographies and pack DeckShipBuffer + water.gdshaderinc masks.
	var ship_floats := PackedFloat32Array()
	ship_floats.resize(MAX_SHIPS * FLOATS_PER_SHIP)
	ship_floats.fill(0.0)

	active_mask_count = 0
	active_world_to_local.clear()
	active_grid_bounds.clear()
	active_height_limits.clear()

	var max_active_layer := -1
	var any_floodable_deck := false
	var safe_dt := maxf(delta, 1e-4)

	for ci in candidates.size():
		var si := assigned_slot_for_candidate[ci]
		if si < 0:
			continue
		var owner_id : int = candidates[ci][1]
		var d : GREWaterDisturbance = candidates[ci][2]
		var topo := d.topography
		var slot := _slots[si]

		var newly_assigned := (int(slot[&'owner_id']) != owner_id) or (int(slot[&'topography_id']) != topo.topography_id)
		if int(slot[&'topography_id']) != topo.topography_id:
			rd.texture_update(_topo_rid, si, topo.texels.to_byte_array())
			slot[&'topography_id'] = topo.topography_id

		slot[&'owner_id'] = owner_id
		slot[&'last_frame'] = _frame_counter
		slot[&'has_deck'] = topo.has_deck and d.deck_water_strength > 0.0 and intensity_scale > 0.0
		slot[&'bounds_min'] = topo.bounds_min
		slot[&'bounds_size'] = topo.bounds_size
		slot[&'cell_size'] = topo.cell_size
		slot[&'hull_top_max'] = topo.hull_top_max
		slot[&'body_transform'] = d.body_transform

		var mat := _materials[si]
		mat.set_shader_parameter(&'ship_grid_bounds', Vector4(topo.bounds_min.x, topo.bounds_min.y, topo.bounds_size.x, topo.bounds_size.y))
		mat.set_shader_parameter(&'ship_cell_size', topo.cell_size)

		var l2w := d.body_transform
		var w2l := l2w.affine_inverse()
		var inv_basis := l2w.basis.inverse()
		var ang_local := inv_basis * d.angular_velocity

		var lin_accel_world := Vector3.ZERO
		var ang_accel_local := Vector3.ZERO
		if not newly_assigned and bool(slot[&'has_kinematics']):
			var prev_lin : Vector3 = slot[&'prev_lin_vel']
			var prev_ang : Vector3 = slot[&'prev_ang_local']
			lin_accel_world = ((d.linear_velocity - prev_lin) / safe_dt).limit_length(25.0)
			ang_accel_local = ((ang_local - prev_ang) / safe_dt).limit_length(15.0)
		slot[&'prev_lin_vel'] = d.linear_velocity
		slot[&'prev_ang_local'] = ang_local
		slot[&'has_kinematics'] = true

		var g_minus_a_local := inv_basis * (gravity_vec - lin_accel_world)
		var eff_strength := (d.deck_water_strength * intensity_scale) if topo.has_deck else 0.0
		if eff_strength > 0.0:
			any_floodable_deck = true
		max_active_layer = maxi(max_active_layer, si)

		var base := si * FLOATS_PER_SHIP
		_write_mat4(ship_floats, base, l2w)
		_write_mat4(ship_floats, base + 16, w2l)
		_write_vec4(ship_floats, base + 32, Vector4(topo.bounds_min.x, topo.bounds_min.y, topo.cell_size.x, topo.cell_size.y))
		_write_vec4(ship_floats, base + 36, Vector4(d.draft, topo.hull_bottom_min, 1.0 if topo.self_bailing else 0.0, eff_strength))
		_write_vec4(ship_floats, base + 40, Vector4(d.linear_velocity.x, d.linear_velocity.y, d.linear_velocity.z, d.center_of_mass_local.y))
		_write_vec4(ship_floats, base + 44, Vector4(ang_local.x, ang_local.y, ang_local.z, d.center_of_mass_local.x))
		_write_vec4(ship_floats, base + 48, Vector4(g_minus_a_local.x, g_minus_a_local.y, g_minus_a_local.z, d.center_of_mass_local.z))
		_write_vec4(ship_floats, base + 52, Vector4(ang_accel_local.x, ang_accel_local.y, ang_accel_local.z, 1.0 if newly_assigned else 0.0))
		_write_vec4(ship_floats, base + 56, Vector4(d.water_velocity.x, 0.0, d.water_velocity.z, 0.0))

	# Pack contiguous hull-mask arrays indexed by layer 0..max_active_layer so layer index == k.
	active_ship_layers = max_active_layer + 1 if max_active_layer >= 0 else 0
	if max_active_layer >= 0:
		var ship_bytes := ship_floats.to_byte_array()
		rd.buffer_update(_ship_buffer.rid, 0, ship_bytes.size(), ship_bytes)
		active_mask_count = max_active_layer + 1
		for si in active_mask_count:
			var slot := _slots[si]
			if int(slot[&'owner_id']) != 0:
				var l2w : Transform3D = slot[&'body_transform']
				var bmin : Vector2 = slot[&'bounds_min']
				var bsize : Vector2 = slot[&'bounds_size']
				active_world_to_local.push_back(l2w.affine_inverse())
				active_grid_bounds.push_back(Vector4(bmin.x, bmin.y, 1.0 / maxf(bsize.x, 1e-4), 1.0 / maxf(bsize.y, 1e-4)))
				active_height_limits.push_back(Vector2(float(slot[&'hull_top_max']) + 4.0, 0.0))
			else:
				active_world_to_local.push_back(Transform3D.IDENTITY)
				active_grid_bounds.push_back(Vector4(1e6, 1e6, 0.0, 0.0))
				active_height_limits.push_back(Vector2(-1e6, 0.0))

	if max_active_layer < 0 or not any_floodable_deck:
		return _latest_loads

	var dispatch_layers := max_active_layer + 1

	if cascade_count > 0 and not cascade_data.is_empty():
		rd.buffer_update(_cascade_buffer.rid, 0, mini(cascade_data.size(), CASCADE_BUFFER_BYTES), cascade_data)

	var set1 := _get_ocean_set1(disp_a_rid, disp_b_rid)
	var feedback_rid := interaction.feedback_buffer.rid if interaction != null and interaction.feedback_buffer != null else _dummy_feedback.rid
	var inter_state_rid := interaction.state_buffer.rid if interaction != null and interaction.state_buffer != null else _dummy_inter_state.rid
	var inter_origin := interaction._origin if interaction != null and interaction._has_origin else Vector2i.ZERO
	var inter_size := interaction.map_size if interaction != null and interaction._has_origin else 0
	var inter_cell := interaction.cell_size if interaction != null else 0.0

	var dt_sub := safe_dt / float(SUBSTEPS)
	@warning_ignore("integer_division")
	var groups_x := GRID_WIDTH / 8
	@warning_ignore("integer_division")
	var groups_y := GRID_HEIGHT / 8

	var cl := rd.compute_list_begin()
	for sub in SUBSTEPS:
		var write_parity := 1 - _read_parity
		var set0 := _get_swe_set0(_read_parity, write_parity, feedback_rid, inter_state_rid)
		var pc := GRERenderingContext.create_push_constant([
			dt_sub,
			sub,
			SUBSTEPS,
			maxi(cascade_count, 0),
			water_level,
			drift.x,
			drift.z,
			inter_origin.x,
			inter_origin.y,
			inter_size,
			inter_cell,
			dispatch_layers,
		])
		rd.compute_list_bind_compute_pipeline(cl, _swe_pipeline)
		rd.compute_list_bind_uniform_set(cl, set0, 0)
		rd.compute_list_bind_uniform_set(cl, set1, 1)
		rd.compute_list_set_push_constant(cl, pc, pc.size())
		rd.compute_list_dispatch(cl, groups_x, groups_y, dispatch_layers)
		rd.compute_list_add_barrier(cl)
		_read_parity = write_parity

	# Reduce volume and centre of mass per ship layer for two-way buoyancy feedback.
	rd.compute_list_bind_compute_pipeline(cl, _reduce_pipeline)
	rd.compute_list_bind_uniform_set(cl, _reduce_sets[_read_parity], 0)
	rd.compute_list_dispatch(cl, 1, 1, dispatch_layers)
	rd.compute_list_end()

	# Swap Texture2DArrayRD wrappers directly to the newest parity (never clear to RID() first).
	state_texture.texture_rd_rid = _state_rids[_read_parity]
	aux_texture.texture_rd_rid = _aux_rids[_read_parity]

	# Kick off non-blocking async readback of the 64-byte load buffer when idle.
	if not _readback_pending:
		_readback_pending = true
		_readback_owners.resize(dispatch_layers)
		for si in dispatch_layers:
			_readback_owners[si] = int(_slots[si][&'owner_id']) if bool(_slots[si][&'has_deck']) else 0
		var owners_snapshot := _readback_owners.duplicate()
		var weak_self : WeakRef = weakref(self)
		rd.buffer_get_data_async(_load_buffer.rid, func(bytes : PackedByteArray) -> void:
			var target : GREOceanDeckWater = weak_self.get_ref()
			if target != null and not target._released:
				target._on_load_readback(bytes, owners_snapshot)
		)

	return _latest_loads


func _on_load_readback(bytes : PackedByteArray, owners_snapshot : PackedInt64Array) -> void:
	_readback_pending = false
	if bytes.size() < owners_snapshot.size() * 16:
		return
	var floats := bytes.to_float32_array()
	var updated := {}
	for si in owners_snapshot.size():
		var oid := owners_snapshot[si]
		if oid == 0:
			continue
		var b := si * 4
		var vol := floats[b]
		if vol > 1e-3:
			updated[oid] = Vector4(vol, floats[b + 1], floats[b + 2], floats[b + 3])
	_latest_loads = updated


func _get_swe_set0(read_p : int, write_p : int, feedback_rid : RID, inter_state_rid : RID) -> RID:
	var key := Vector4i(read_p, write_p, int(feedback_rid.get_id() & 0x7fffffff), int(inter_state_rid.get_id() & 0x7fffffff))
	var existing : RID = _swe_set0_cache.get(key, RID())
	if existing.is_valid() and context.device.uniform_set_is_valid(existing):
		return existing
	var u0 := RDUniform.new()
	u0.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u0.binding = 0
	u0.add_id(_ship_buffer.rid)
	var u1 := RDUniform.new()
	u1.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u1.binding = 1
	u1.add_id(_topo_rid)
	var u2 := RDUniform.new()
	u2.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u2.binding = 2
	u2.add_id(_state_rids[read_p])
	var u3 := RDUniform.new()
	u3.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u3.binding = 3
	u3.add_id(_state_rids[write_p])
	var u4 := RDUniform.new()
	u4.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u4.binding = 4
	u4.add_id(_aux_rids[read_p])
	var u5 := RDUniform.new()
	u5.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u5.binding = 5
	u5.add_id(_aux_rids[write_p])
	var u6 := RDUniform.new()
	u6.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u6.binding = 6
	u6.add_id(feedback_rid)
	var u7 := RDUniform.new()
	u7.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u7.binding = 7
	u7.add_id(inter_state_rid)
	var u8 := RDUniform.new()
	u8.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u8.binding = 8
	u8.add_id(intake_buffer.rid)
	var u9 := RDUniform.new()
	u9.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u9.binding = 9
	u9.add_id(waterfall_buffer.rid)
	var created := context.device.uniform_set_create([u0, u1, u2, u3, u4, u5, u6, u7, u8, u9], _swe_shader, 0)
	_swe_set0_cache[key] = created
	return created


func _get_ocean_set1(disp_a_rid : RID, disp_b_rid : RID) -> RID:
	var a := disp_a_rid if disp_a_rid.is_valid() else _dummy_disp_array
	var b := disp_b_rid if disp_b_rid.is_valid() else _dummy_disp_array
	var key := Vector2i(int(a.get_id() & 0x7fffffff), int(b.get_id() & 0x7fffffff))
	var existing : RID = _ocean_set1_cache.get(key, RID())
	if existing.is_valid() and context.device.uniform_set_is_valid(existing):
		return existing
	var u0 := RDUniform.new()
	u0.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u0.binding = 0
	u0.add_id(_cascade_buffer.rid)
	var u1 := RDUniform.new()
	u1.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
	u1.binding = 1
	u1.add_id(_displacement_sampler)
	u1.add_id(a)
	var u2 := RDUniform.new()
	u2.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
	u2.binding = 2
	u2.add_id(_displacement_sampler)
	u2.add_id(b)
	var created := context.device.uniform_set_create([u0, u1, u2], _swe_shader, 1)
	_ocean_set1_cache[key] = created
	return created


static func _create_array_texture(rd : RenderingDevice, fmt_type : RenderingDevice.DataFormat, usage : int) -> RID:
	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D_ARRAY
	fmt.format = fmt_type
	fmt.width = GRID_WIDTH
	fmt.height = GRID_HEIGHT
	fmt.array_layers = MAX_SHIPS
	fmt.mipmaps = 1
	fmt.usage_bits = usage
	return rd.texture_create(fmt, RDTextureView.new())


static func _build_subdivided_grid_mesh(nx : int, nz : int) -> ArrayMesh:
	var vert_count := nx * nz
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	verts.resize(vert_count)
	uvs.resize(vert_count)
	for iz in nz:
		var v := (float(iz) + 0.5) / float(nz)
		var row := iz * nx
		for ix in nx:
			var u := (float(ix) + 0.5) / float(nx)
			verts[row + ix] = Vector3(u, 0.0, v)
			uvs[row + ix] = Vector2(u, v)

	var quad_count := (nx - 1) * (nz - 1)
	var indices := PackedInt32Array()
	indices.resize(quad_count * 6)
	var ptr := 0
	for iz in range(nz - 1):
		var r0 := iz * nx
		var r1 := (iz + 1) * nx
		for ix in range(nx - 1):
			var i00 := r0 + ix
			var i10 := i00 + 1
			var i01 := r1 + ix
			var i11 := i01 + 1
			indices[ptr] = i00
			indices[ptr + 1] = i10
			indices[ptr + 2] = i01
			indices[ptr + 3] = i10
			indices[ptr + 4] = i11
			indices[ptr + 5] = i01
			ptr += 6

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.custom_aabb = AABB(Vector3(-64.0, -32.0, -64.0), Vector3(128.0, 64.0, 128.0))
	return mesh


static func _copy_shared_parameters_from_water(dst : ShaderMaterial, src : ShaderMaterial) -> void:
	if src == null:
		return
	for prop : StringName in [
		&'foam_color',
		&'water_absorption',
		&'water_scattering',
		&'water_scattering_anisotropy',
		&'clear_roughness',
		&'foam_roughness',
		&'normal_scale',
		&'foam_intensity',
		&'foam_detail',
		&'foam_detail_tile_size',
		&'sky_reflection_strength',
		&'sky_reflection_f0',
		&'sun_specular_strength',
	]:
		var val : Variant = src.get_shader_parameter(prop)
		if val != null:
			dst.set_shader_parameter(prop, val)


static func _write_mat4(buf : PackedFloat32Array, o : int, xf : Transform3D) -> void:
	# Column-major GLSL mat4.
	var bx := xf.basis.x
	var by := xf.basis.y
	var bz := xf.basis.z
	var p := xf.origin
	buf[o] = bx.x; buf[o + 1] = bx.y; buf[o + 2] = bx.z; buf[o + 3] = 0.0
	buf[o + 4] = by.x; buf[o + 5] = by.y; buf[o + 6] = by.z; buf[o + 7] = 0.0
	buf[o + 8] = bz.x; buf[o + 9] = bz.y; buf[o + 10] = bz.z; buf[o + 11] = 0.0
	buf[o + 12] = p.x; buf[o + 13] = p.y; buf[o + 14] = p.z; buf[o + 15] = 1.0


static func _write_vec4(buf : PackedFloat32Array, o : int, v : Vector4) -> void:
	buf[o] = v.x
	buf[o + 1] = v.y
	buf[o + 2] = v.z
	buf[o + 3] = v.w
