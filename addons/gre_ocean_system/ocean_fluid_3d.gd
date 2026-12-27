class_name GREOceanFluid3D extends RefCounted
## Local Narrow-Band GPU MLS-MPM (Hu et al. SIGGRAPH 2018) 3D liquid solver coupled to
## the multi-cascade FFT ocean surface (Chentanez & Muller 2015; Ferstl et al. 2016) and
## a GPU-baked 3D solid hull Signed Distance Field. A filtered waterline section
## sets the run-up and spreading of breaking sheets, rendered via Screen-Space Fluid
## Rendering with two depth peels, anisotropic ellipsoid splats and local plane
## fits for smooth normals. Smaller airborne tracers use instanced
## full-resolution quads so filtering cannot merge them into sheets (internal).

const SHADER_DIR := 'res://addons/gre_ocean_system/shaders/compute/'
const SURFACE_SHADER := preload('res://addons/gre_ocean_system/shaders/spatial/fluid_surface.gdshader')
const DEPTH_SHADER := preload('res://addons/gre_ocean_system/shaders/spatial/fluid_depth.gdshader')
const SPRAY_SHADER := preload('res://addons/gre_ocean_system/shaders/spatial/fine_spray.gdshader')
const SPRAY_MAP_SIZE := 256
@warning_ignore("integer_division")
const SPRAY_CAPACITY := SPRAY_MAP_SIZE * SPRAY_MAP_SIZE / 2 # two RGBA texels per tracer

const NX := 104
const NY := 38
const NZ := 104
const GRID_CELLS := NX * NY * NZ # 411,008 (exact multiple of 64)
const MAX_PARTICLES := 131072    # 128K narrow-band + splash particles
const PARTICLE_BYTES := 80       # 5 vec4s
const RENDER_ELEM_BYTES := 48    # 3 vec4s
const SHIP_BUFFER_BYTES := 240   # 2 mat4s (128) + 7 vec4s (112)
const CAMERA_BUFFER_BYTES := 144 # 2 mat4s (128) + 1 vec4 (16)
const MAX_CASCADES := 8
const CASCADE_BUFFER_BYTES := MAX_CASCADES * GREOceanSurfaceQueries.FLOATS_PER_CASCADE * 4
const SUBSTEPS := 3
const _FIRST_PASSES := [0, 7, 1, 2, 3, 4]
const _REPEAT_PASSES := [0, 1, 2, 3, 4]
const RENDER_PRIORITY := -18
const MIN_SURFACE_SIZE := Vector2i(64, 64)
const MAX_SURFACE_SIZE := Vector2i(1600, 900)

## Check context.failed after init_gpu().
var context : GRERenderingContext
var _surface_texture : Texture2DRD
var _contact_texture : Texture2DRD
var _contact_grid := Vector3.ZERO
var _sheet_gap := 0.0
var _sheet_materials : Array[ShaderMaterial] = []
var _depth_material : ShaderMaterial

var _sdf_shader := RID()
var _sdf_pipeline := RID()
var _mpm_shader := RID()
var _mpm_pipeline := RID()
var _splat_shader := RID()
var _splat_pipeline := RID()
var _smooth_shader := RID()
var _smooth_pipeline := RID()

var _ship_buffer : GRERenderingContext.Descriptor
var _particle_buffer : GRERenderingContext.Descriptor
var _freelist_buffer : GRERenderingContext.Descriptor
var _grid_atomic_buffer : GRERenderingContext.Descriptor
var _grid_vel_buffer : GRERenderingContext.Descriptor
var _ocean_col_buffer : GRERenderingContext.Descriptor
var _render_elem_buffer : GRERenderingContext.Descriptor
var _camera_buffer : GRERenderingContext.Descriptor
var _cascade_buffer : GRERenderingContext.Descriptor

var _dummy_feedback : GRERenderingContext.Descriptor
var _dummy_disp_array := RID()
var _dummy_src_img := RID()
var _displacement_sampler := RID()
var _sdf_sampler := RID()

var _sdf_occ_rid := RID()
var _sdf_ping_rid := RID()
var _sdf_pong_rid := RID()
var _sdf_3d_rid := RID()
var _sdf_set0 := RID()
var _sdf_set1 := RID()
var _sdf_set2 := RID()
var _cached_sdf_topo_id := -1
var _last_ship_pos := Vector3.ZERO
var _deck_water : GREOceanDeckWater
var _warmup_frames := 0
var _frame_index := 0

var _mpm_set0 := RID()
var _mpm_set1_cache := {}
var _surf_size := Vector2i.ZERO
var _depth_atomic_rid := RID()
var _accum_atomic_rid := RID()
var _surf_img_rid := RID()
var _splat_set := RID()
var _smooth_set := RID()

var _spray_buffer : GRERenderingContext.Descriptor
var _spray_texture : Texture2DRD
var _spray_instance : MultiMeshInstance3D
var _spray_material : ShaderMaterial
var _fluid_debug_mode := 0
var _quad_instance : MeshInstance3D
var _has_simulated := false
var _released := false


func init_gpu(parent_node : Node3D, base_water_material : ShaderMaterial, deck_water : GREOceanDeckWater) -> void:
	assert(context == null, "GREOceanFluid3D.init_gpu() must only be called once.")
	context = GRERenderingContext.new(RenderingServer.get_rendering_device())

	_sdf_shader = context.load_shader(SHADER_DIR + 'hull_sdf_3d.glsl')
	_mpm_shader = context.load_shader(SHADER_DIR + 'mpm_fluid.glsl')
	_splat_shader = context.load_shader(SHADER_DIR + 'fluid_splat.glsl')
	_smooth_shader = context.load_shader(SHADER_DIR + 'fluid_smooth.glsl')
	if context.failed:
		return
	_sdf_pipeline = context.create_compute_pipeline(_sdf_shader)
	_mpm_pipeline = context.create_compute_pipeline(_mpm_shader)
	_splat_pipeline = context.create_compute_pipeline(_splat_shader)
	_smooth_pipeline = context.create_compute_pipeline(_smooth_shader)

	_dummy_feedback = context.create_storage_buffer(8)
	_ship_buffer = context.create_storage_buffer(SHIP_BUFFER_BYTES)
	_spray_buffer = context.create_storage_buffer(SPRAY_CAPACITY * 32)
	_particle_buffer = context.create_storage_buffer(MAX_PARTICLES * PARTICLE_BYTES)
	_freelist_buffer = context.create_storage_buffer(16 + MAX_PARTICLES * 4)
	_grid_atomic_buffer = context.create_storage_buffer(GRID_CELLS * 16)
	_grid_vel_buffer = context.create_storage_buffer(GRID_CELLS * 16)
	# Two vec4s of FFT/interaction data plus one vec4 of waterline response per column.
	_ocean_col_buffer = context.create_storage_buffer(NX * NZ * 48)
	_render_elem_buffer = context.create_storage_buffer(MAX_PARTICLES * RENDER_ELEM_BYTES)
	_camera_buffer = context.create_storage_buffer(CAMERA_BUFFER_BYTES)
	_cascade_buffer = context.create_storage_buffer(CASCADE_BUFFER_BYTES)
	if context.failed:
		return

	# Allocate 3D hull SDF baking & sampling volumes (40x28x80), owned by context.
	var sdf_sz := GREHullTopography.SDF3D_SIZE
	_sdf_occ_rid = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_3D, RenderingDevice.DATA_FORMAT_R8_UNORM, sdf_sz,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT)
	_sdf_ping_rid = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_3D, RenderingDevice.DATA_FORMAT_R32G32_SFLOAT, sdf_sz,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT)
	_sdf_pong_rid = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_3D, RenderingDevice.DATA_FORMAT_R32G32_SFLOAT, sdf_sz,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT)
	_sdf_3d_rid = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_3D, RenderingDevice.DATA_FORMAT_R16_SFLOAT, sdf_sz,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT)

	# Share the solver's inverse-displacement lookup with both water sheets.
	var contact_map := context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_2D, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT,
		Vector3i(NX, NZ, 1),
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT)
	var spray_map := context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_2D, RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT,
		Vector3i(SPRAY_MAP_SIZE, SPRAY_MAP_SIZE, 1),
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT)
	_dummy_disp_array = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_2D_ARRAY, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, Vector3i(1, 1, 1),
		RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT, 1)
	_dummy_src_img = context.create_texture_rid(
		RenderingDevice.TEXTURE_TYPE_2D, RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT, Vector3i(2, 2, 1),
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT)
	_displacement_sampler = context.create_sampler(
		GRERenderingContext.linear_sampler_state(RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT))
	_sdf_sampler = context.create_sampler(
		GRERenderingContext.linear_sampler_state(RenderingDevice.SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE))
	if context.failed:
		return

	# Build fixed uniform sets owned by context for 3D SDF EDT and MPM solver (set 0).
	_sdf_set0 = context.create_uniform_set([
		GRERenderingContext.image_uniform(0, _sdf_pong_rid),
		GRERenderingContext.image_uniform(1, _sdf_ping_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)
	_sdf_set1 = context.create_uniform_set([
		GRERenderingContext.image_uniform(0, _sdf_ping_rid),
		GRERenderingContext.image_uniform(1, _sdf_pong_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)
	_sdf_set2 = context.create_uniform_set([
		GRERenderingContext.image_uniform(0, _sdf_pong_rid),
		GRERenderingContext.image_uniform(1, _sdf_ping_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)

	_deck_water = deck_water
	var topo_array := deck_water.topography_texture.texture_rd_rid if deck_water != null else _dummy_disp_array
	_mpm_set0 = context.create_uniform_set([
		GRERenderingContext.buffer_uniform(0, _ship_buffer.rid),
		GRERenderingContext.buffer_uniform(1, _particle_buffer.rid),
		GRERenderingContext.buffer_uniform(2, _freelist_buffer.rid),
		GRERenderingContext.buffer_uniform(3, _grid_atomic_buffer.rid),
		GRERenderingContext.buffer_uniform(4, _grid_vel_buffer.rid),
		GRERenderingContext.buffer_uniform(5, _ocean_col_buffer.rid),
		GRERenderingContext.buffer_uniform(6, _render_elem_buffer.rid),
		GRERenderingContext.sampled_uniform(7, _sdf_sampler, _sdf_3d_rid),
		GRERenderingContext.sampled_uniform(8, _sdf_sampler, topo_array),
		GRERenderingContext.buffer_uniform(9, _spray_buffer.rid),
		GRERenderingContext.image_uniform(10, spray_map),
		GRERenderingContext.image_uniform(11, contact_map),
	], _mpm_shader, 0)
	if context.failed:
		return

	_contact_texture = Texture2DRD.new()
	_contact_texture.texture_rd_rid = contact_map
	_surface_texture = Texture2DRD.new()
	_ensure_surface_buffers(Vector2i(640, 360))
	if context.failed:
		return

	# The far sheet blends over deck and sea before the near sheet. Each
	# pass tests its own depth. Only dense water occludes subsequent spray.
	for layer_index in 2:
		var mat := ShaderMaterial.new()
		mat.shader = SURFACE_SHADER
		mat.render_priority = RENDER_PRIORITY + 1 - layer_index
		mat.set_shader_parameter(&'fluid_surface_map', _surface_texture)
		mat.set_shader_parameter(&'rear_sheet', layer_index == 1)
		mat.set_shader_parameter(&'contact_map', _contact_texture)
		GREOceanSystem.copy_shared_water_parameters(mat, base_water_material)
		_sheet_materials.append(mat)
	_sheet_materials[1].next_pass = _sheet_materials[0]
	_depth_material = ShaderMaterial.new()
	_depth_material.shader = DEPTH_SHADER
	_depth_material.render_priority = RENDER_PRIORITY + 2
	_depth_material.set_shader_parameter(&'fluid_surface_map', _surface_texture)
	_sheet_materials[0].next_pass = _depth_material

	var quad := QuadMesh.new()
	quad.size = Vector2(2.0, 2.0)
	quad.flip_faces = true
	_quad_instance = MeshInstance3D.new()
	_quad_instance.name = &'_OceanFluid3DSurface'
	_quad_instance.mesh = quad
	_quad_instance.material_override = _sheet_materials[1]
	_quad_instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_quad_instance.extra_cull_margin = 16384.0
	_quad_instance.ignore_occlusion_culling = true
	_quad_instance.visible = false
	parent_node.add_child(_quad_instance, false, Node.INTERNAL_MODE_FRONT)

	_spray_texture = Texture2DRD.new()
	_spray_texture.texture_rd_rid = spray_map
	_spray_material = ShaderMaterial.new()
	_spray_material.shader = SPRAY_SHADER
	_spray_material.render_priority = RENDER_PRIORITY + 3
	_spray_material.set_shader_parameter(&'spray_map', _spray_texture)
	GREOceanSystem.copy_shared_water_parameters(_spray_material, base_water_material)

	# INSTANCE_ID selects the GPU tracer. Absolute positions come from the
	# vertex shader, so no transforms need uploading as the hull moves.
	var instances := MultiMesh.new()
	instances.transform_format = MultiMesh.TRANSFORM_3D
	instances.mesh = QuadMesh.new()
	instances.instance_count = SPRAY_CAPACITY
	_spray_instance = MultiMeshInstance3D.new()
	_spray_instance.name = &'_OceanFineSpray'
	_spray_instance.multimesh = instances
	_spray_instance.material_override = _spray_material
	_spray_instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_spray_instance.ignore_occlusion_culling = true
	_spray_instance.top_level = true
	_spray_instance.custom_aabb = AABB(-Vector3.ONE * 32.0, Vector3.ONE * 64.0)
	_spray_instance.visible = false
	parent_node.add_child(_spray_instance, false, Node.INTERNAL_MODE_FRONT)


func release() -> void:
	if _released:
		return
	_released = true
	if is_instance_valid(_spray_instance):
		_spray_instance.material_override = null
		_spray_instance.free()
	_spray_instance = null
	_spray_material = null
	if _spray_texture != null:
		_spray_texture.texture_rd_rid = RID()
	if _contact_texture != null:
		_contact_texture.texture_rd_rid = RID()
	if _surface_texture != null:
		_surface_texture.texture_rd_rid = RID()
	if is_instance_valid(_quad_instance):
		_quad_instance.material_override = null
		if _quad_instance.get_parent() != null:
			_quad_instance.get_parent().remove_child(_quad_instance)
		_quad_instance.free()
	_quad_instance = null
	_sheet_materials.clear()
	_depth_material = null
	if context == null:
		return
	if context.device != null:
		_free_surface_buffers(context.device)
	context.free_uniform_set_cache(_mpm_set1_cache)
	context.free()
	context = null


func _notification(what : int) -> void:
	if what == NOTIFICATION_PREDELETE and not _released:
		_released = true
		if context != null:
			if context.device != null:
				_free_surface_buffers(context.device)
			context.free_uniform_set_cache(_mpm_set1_cache)
			context.free()
			context = null


func set_shader_parameter(parameter : StringName, value : Variant) -> void:
	for mat in _sheet_materials:
		mat.set_shader_parameter(parameter, value)
	if _spray_material != null:
		_spray_material.set_shader_parameter(parameter, value)
	if parameter == &'fluid_debug_mode':
		_fluid_debug_mode = int(value)
		if _depth_material != null:
			_depth_material.set_shader_parameter(parameter, value)


func set_render_layers(mask : int) -> void:
	if _quad_instance != null:
		_quad_instance.layers = mask
		_spray_instance.layers = mask


func set_screen_space_reflections(enabled : bool) -> void:
	for mat in _sheet_materials:
		mat.set_shader_parameter(&'screen_space_reflections_enabled', enabled)


func clear_wave_uniform_set_cache() -> void:
	_clear_mpm_set1_cache()


func clear_interaction_uniform_set_cache() -> void:
	_clear_mpm_set1_cache()


func _clear_mpm_set1_cache() -> void:
	if context != null:
		context.free_uniform_set_cache(_mpm_set1_cache)
	else:
		_mpm_set1_cache.clear()


## Steps the local Narrow-Band GPU MLS-MPM 3D fluid solver around the closest active ship.
func step_physics(
	dt : float,
	drift : Vector2,
	camera : Camera3D,
	disturbances : Dictionary,
	disp_a_rid : RID,
	disp_b_rid : RID,
	cascade_data : PackedByteArray,
	cascade_count : int,
	water_level : float,
	wind_vel_xz : Vector2,
	interaction : GREOceanInteraction,
	intensity_scale : float
) -> void:
	if context == null or context.failed or not _mpm_pipeline.is_valid():
		return
	if intensity_scale <= 0.0 or camera == null:
		_has_simulated = false
		return

	var primary : GREWaterDisturbance = _select_primary_ship(camera, disturbances)
	if primary == null or primary.topography == null or primary.topography.sdf3d_occupancy.is_empty():
		_has_simulated = false
		return

	var topo : GREHullTopography = primary.topography
	var ship_xf : Transform3D = primary.body_transform
	var ship_pos : Vector3 = ship_xf.origin
	var com_world : Vector3 = ship_xf * primary.center_of_mass_local

	# Re-entering the domain after a gap must not resurrect suspended particles.
	var changed := topo.topography_id != _cached_sdf_topo_id
	var reset := changed or not _has_simulated or ship_pos.distance_squared_to(_last_ship_pos) > 400.0
	if changed:
		if not _bake_gpu_sdf_3d(topo):
			push_error("GREOceanFluid3D: cannot upload the hull occupancy volume. Disabling 3D fluid.")
			context.failed = true
			_has_simulated = false
			return
		_cached_sdf_topo_id = topo.topography_id
	if reset:
		_warmup_frames = 0
	_last_ship_pos = ship_pos

	var rd := context.device

	# Upload active cascade data for exact FFT wave elevation & orbital velocity coupling.
	if cascade_count > 0 and not cascade_data.is_empty():
		rd.buffer_update(_cascade_buffer.rid, 0, mini(cascade_data.size(), CASCADE_BUFFER_BYTES), cascade_data)

	# Upload coupled ship rigid-body transform, 3D SDF bounds, 6-DOF velocities & interaction window.
	var inter_win := interaction.get_window() if interaction != null else Vector4(0.0, 0.0, 1.0, 0.0)
	var inter_map_rid := interaction.map.rid if (interaction != null and interaction.map != null) else RID()
	var ship_floats := PackedFloat32Array()
	ship_floats.resize(SHIP_BUFFER_BYTES >> 2)
	GRERenderingContext.write_transform_mat4(ship_floats, 0, ship_xf.affine_inverse())
	GRERenderingContext.write_transform_mat4(ship_floats, 16, ship_xf)
	var hull_len := maxf(topo.sdf3d_span.x, topo.sdf3d_span.z)
	ship_floats[32] = topo.sdf3d_min.x
	ship_floats[33] = topo.sdf3d_min.y
	ship_floats[34] = topo.sdf3d_min.z
	ship_floats[35] = 1.0
	ship_floats[36] = topo.sdf3d_span.x
	ship_floats[37] = topo.sdf3d_span.y
	ship_floats[38] = topo.sdf3d_span.z
	ship_floats[39] = hull_len
	ship_floats[40] = primary.linear_velocity.x
	ship_floats[41] = primary.linear_velocity.y
	ship_floats[42] = primary.linear_velocity.z
	ship_floats[43] = _deck_water.get_hull_layer(topo.topography_id) if _deck_water != null else -1
	ship_floats[44] = primary.angular_velocity.x
	ship_floats[45] = primary.angular_velocity.y
	ship_floats[46] = primary.angular_velocity.z
	ship_floats[47] = 0.0
	ship_floats[48] = com_world.x
	ship_floats[49] = com_world.y
	ship_floats[50] = com_world.z
	ship_floats[51] = intensity_scale
	ship_floats[52] = inter_win.x
	ship_floats[53] = inter_win.y
	ship_floats[54] = inter_win.z
	ship_floats[55] = inter_win.w if inter_map_rid.is_valid() else 0.0
	ship_floats[56] = topo.bounds_min.x
	ship_floats[57] = topo.bounds_min.y
	ship_floats[58] = 1.0 / maxf(topo.bounds_size.x, 1e-4)
	ship_floats[59] = 1.0 / maxf(topo.bounds_size.y, 1e-4)
	var sbytes := ship_floats.to_byte_array()
	rd.buffer_update(_ship_buffer.rid, 0, sbytes.size(), sbytes)

	# World-aligned square sliding grid centered horizontally on the ship (360-degree heading
	# clearance with zero resampling dissipation).
	var dx := clampf(hull_len / 64.0, 0.14, 0.30)
	# Treat samples within one kernel diameter as a single water sheet.
	_sheet_gap = 1.32 * dx
	var inv_dx := 1.0 / dx
	var origin_x := floorf((ship_pos.x - 0.5 * float(NX) * dx) * inv_dx) * dx
	# Follow swell vertically on whole grid cells. A small hull in rough
	# water can move farther than the entire submerged part of the grid.
	var hull_waterline := ship_xf * Vector3(0.0, topo.hull_bottom_min + primary.draft, 0.0)
	var origin_y := floorf((hull_waterline.y - 0.42 * float(NY) * dx) * inv_dx) * dx
	var origin_z := floorf((ship_pos.z - 0.5 * float(NZ) * dx) * inv_dx) * dx

	_contact_grid = Vector3(origin_x, origin_z, dx)
	var safe_dt := clampf(dt, 1e-5, 1.0 / 30.0)
	var sub_dt := safe_dt / float(SUBSTEPS)
	var gravity_mag := float(ProjectSettings.get_setting('physics/3d/default_gravity', 9.8))
	var is_warmup := _warmup_frames < 14
	var seed_budget := 20480 if is_warmup else 4096
	_warmup_frames += 1
	_frame_index += 1

	var feedback := interaction.feedback_buffer.rid if interaction != null else _dummy_feedback.rid
	var set1 := _get_mpm_set1(disp_a_rid, disp_b_rid, inter_map_rid, feedback)
	if not set1.is_valid():
		push_error("GREOceanFluid3D: wave uniform set creation failed. Disabling 3D fluid.")
		context.failed = true
		_has_simulated = false
		return
	@warning_ignore("integer_division")
	var grid_groups := GRID_CELLS / 64
	@warning_ignore("integer_division")
	var particle_groups := MAX_PARTICLES / 64

	var cl := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(cl, _mpm_pipeline)
	rd.compute_list_bind_uniform_set(cl, _mpm_set0, 0)
	rd.compute_list_bind_uniform_set(cl, set1, 1)

	# Feedback is consumed after the interaction window advances its foam.
	var foam_offset := Vector2.ZERO
	if interaction != null:
		foam_offset = interaction.deposit_offset(dt, drift)
	# One packed block per tick. Only the pass and substep flags vary.
	var pc := GRERenderingContext.create_push_constant([
		5, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level,
		wind_vel_xz.x, wind_vel_xz.y, 0, drift.x, drift.y, gravity_mag, seed_budget, _frame_index, safe_dt, SPRAY_CAPACITY,
		foam_offset.x, foam_offset.y, interaction.foam_sources if interaction != null else 0,
		maxf(primary.wave_strength, 0.0),
	])
	if reset:
		# Initialize the free stack in parallel, avoiding a 10 MiB CPU upload on ship changes.
		rd.compute_list_set_push_constant(cl, pc, pc.size())
		rd.compute_list_dispatch(cl, particle_groups, 1, 1)
		rd.compute_list_add_barrier(cl)
	for step_i in SUBSTEPS:
		var flags := (1 if step_i == SUBSTEPS - 1 else 0) | (2 if is_warmup else 0) | (4 if step_i == 0 else 0)
		pc.encode_u32(11 * 4, flags)
		# Cache the waterline response once after the first FFT column update.
		# The three substeps see the same incident wave and hull pose.
		for pass_index in (_FIRST_PASSES if step_i == 0 else _REPEAT_PASSES):
			pc.encode_u32(0, pass_index)
			rd.compute_list_set_push_constant(cl, pc, pc.size())
			var groups := particle_groups
			if pass_index == 0 or pass_index == 3:
				groups = grid_groups
			elif pass_index == 7:
				@warning_ignore("integer_division")
				groups = (NX * NZ + 63) / 64
			rd.compute_list_dispatch(cl, groups, 1, 1)
			rd.compute_list_add_barrier(cl)

	# Integrate secondary spray once, after all final G2P writes are visible.
	pc.encode_u32(0, 6)
	rd.compute_list_set_push_constant(cl, pc, pc.size())
	@warning_ignore("integer_division")
	rd.compute_list_dispatch(cl, SPRAY_CAPACITY / 64, 1, 1)
	rd.compute_list_end()
	if interaction != null:
		interaction.resolved_hull = primary
	_has_simulated = true


## Reprojects the current 3D fluid field into a two-layer surface atlas for camera.
func render_surface(
	camera : Camera3D,
	viewport_size : Vector2i,
	time_sec : float,
	intensity_scale : float,
	fine_spray_intensity : float,
	camera_underwater : bool
) -> void:
	if _quad_instance == null:
		return
	if context.failed or camera == null or camera_underwater or not _has_simulated or intensity_scale <= 0.0 or viewport_size.x < 8 or viewport_size.y < 8:
		_quad_instance.visible = false
		_spray_instance.visible = false
		return

	# Keep the camera aspect ratio when bounding atlas memory at high resolutions.
	var ratio := minf(2.0 / 3.0, minf(float(MAX_SURFACE_SIZE.x) / viewport_size.x, float(MAX_SURFACE_SIZE.y) / viewport_size.y))
	var target_size := Vector2i((Vector2(viewport_size) * ratio).ceil()).max(MIN_SURFACE_SIZE)
	_ensure_surface_buffers(target_size)
	if context.failed or not _surf_img_rid.is_valid():
		_quad_instance.visible = false
		_spray_instance.visible = false
		return

	var rd := context.device
	var w2v := camera.get_camera_transform().affine_inverse()
	var proj := camera.get_camera_projection()
	var focal_px_y := 0.5 * float(_surf_size.y) * absf(proj.y.y)

	var cam_floats := PackedFloat32Array()
	cam_floats.resize(36)
	GRERenderingContext.write_transform_mat4(cam_floats, 0, w2v)
	GRERenderingContext.write_projection_mat4(cam_floats, 16, proj)
	cam_floats[32] = float(_surf_size.x)
	cam_floats[33] = float(_surf_size.y)
	cam_floats[34] = camera.near
	cam_floats[35] = focal_px_y
	var cam_bytes := cam_floats.to_byte_array()
	rd.buffer_update(_camera_buffer.rid, 0, cam_bytes.size(), cam_bytes)

	var gx := ceili(float(_surf_size.x) / 8.0)
	var gy := ceili(float(_surf_size.y) / 8.0)

	var cl := rd.compute_list_begin()

	var resolve := GRERenderingContext.create_push_constant([0, _surf_size.x, _surf_size.y, _sheet_gap])
	rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
	rd.compute_list_bind_uniform_set(cl, _smooth_set, 0)
	rd.compute_list_set_push_constant(cl, resolve, resolve.size())
	rd.compute_list_dispatch(cl, gx, gy, 2)
	rd.compute_list_add_barrier(cl)

	# Front depth, front optics + rear depth, then rear optics.
	rd.compute_list_bind_compute_pipeline(cl, _splat_pipeline)
	rd.compute_list_bind_uniform_set(cl, _splat_set, 0)
	var peel := GRERenderingContext.create_push_constant([0, _sheet_gap])
	for pass_index in 3:
		peel.encode_u32(0, pass_index)
		rd.compute_list_set_push_constant(cl, peel, peel.size())
		@warning_ignore("integer_division")
		rd.compute_list_dispatch(cl, MAX_PARTICLES / 64, 1, 1)
		rd.compute_list_add_barrier(cl)

	resolve.encode_u32(0, 2 if _fluid_debug_mode == 4 else 1)
	rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
	rd.compute_list_bind_uniform_set(cl, _smooth_set, 0)
	rd.compute_list_set_push_constant(cl, resolve, resolve.size())
	rd.compute_list_dispatch(cl, gx, gy, 2)
	rd.compute_list_end()

	for mat in _sheet_materials:
		mat.set_shader_parameter(&'fluid_time', time_sec)
		mat.set_shader_parameter(&'sheet_gap', _sheet_gap)
		mat.set_shader_parameter(&'contact_grid', _contact_grid)
	_quad_instance.visible = true
	_spray_instance.visible = fine_spray_intensity > 0.0 and _fluid_debug_mode <= 1
	if _spray_instance.visible:
		_spray_material.set_shader_parameter(&'spray_density', fine_spray_intensity * minf(intensity_scale, 1.0))
		# The sliding grid is at most 31.2 m across. Keep the culling box
		# centred on the simulated hull even in a transformed ocean scene.
		_spray_instance.global_position = _last_ship_pos


func _select_primary_ship(camera : Camera3D, disturbances : Dictionary) -> GREWaterDisturbance:
	var best : GREWaterDisturbance = null
	var best_d2 := 150.0 * 150.0
	var cam_pos := camera.global_position if camera != null else Vector3.ZERO
	for item in disturbances.values():
		var d : GREWaterDisturbance = item
		if d == null or d.topography == null or d.topography.sdf3d_occupancy.is_empty():
			continue
		var d2 : float = d.body_transform.origin.distance_squared_to(cam_pos)
		if d2 < best_d2:
			best_d2 = d2
			best = d
	return best


func _bake_gpu_sdf_3d(topo : GREHullTopography) -> bool:
	var rd := context.device
	var sz := GREHullTopography.SDF3D_SIZE
	if topo.sdf3d_occupancy.size() != sz.x * sz.y * sz.z or rd.texture_update(_sdf_occ_rid, 0, topo.sdf3d_occupancy) != OK:
		return false

	var cx := topo.sdf3d_span.x / float(sz.x)
	var cy := topo.sdf3d_span.y / float(sz.y)
	var cz := topo.sdf3d_span.z / float(sz.z)
	var gx := ceili(float(sz.x) / 4.0)
	var gy := ceili(float(sz.y) / 4.0)
	var gz := ceili(float(sz.z) / 4.0)

	var cl := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(cl, _sdf_pipeline)

	var pc0 := GRERenderingContext.create_push_constant([0, sz.x, sz.y, sz.z, cx, cy, cz, 0.0])
	rd.compute_list_bind_uniform_set(cl, _sdf_set0, 0)
	rd.compute_list_set_push_constant(cl, pc0, pc0.size())
	rd.compute_list_dispatch(cl, gx, gy, gz)
	rd.compute_list_add_barrier(cl)

	var pc1 := GRERenderingContext.create_push_constant([1, sz.x, sz.y, sz.z, cx, cy, cz, 0.0])
	rd.compute_list_bind_uniform_set(cl, _sdf_set1, 0)
	rd.compute_list_set_push_constant(cl, pc1, pc1.size())
	rd.compute_list_dispatch(cl, gx, gy, gz)
	rd.compute_list_add_barrier(cl)

	var pc2 := GRERenderingContext.create_push_constant([2, sz.x, sz.y, sz.z, cx, cy, cz, 0.0])
	rd.compute_list_bind_uniform_set(cl, _sdf_set2, 0)
	rd.compute_list_set_push_constant(cl, pc2, pc2.size())
	rd.compute_list_dispatch(cl, gx, gy, gz)

	rd.compute_list_end()
	return true


func _ensure_surface_buffers(size : Vector2i) -> void:
	if size == _surf_size and _surf_img_rid.is_valid():
		return
	var rd := context.device
	var count := size.x * size.y * 2
	var new_depth := rd.storage_buffer_create(count * 4)
	var new_accum := rd.storage_buffer_create(count * 8)

	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	fmt.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	fmt.width = size.x * 2
	fmt.height = size.y * 2
	fmt.mipmaps = 1
	fmt.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	)
	var new_surf := rd.texture_create(fmt, RDTextureView.new())

	if not new_depth.is_valid() or not new_accum.is_valid() or not new_surf.is_valid():
		push_error("GREOceanFluid3D: failed to resize %s SSFR buffers; keeping previous state." % size)
		for r in [new_depth, new_accum, new_surf]:
			if r.is_valid():
				rd.free_rid(r)
		if not _surf_img_rid.is_valid():
			context.failed = true
		return

	# Swap Texture2DRD directly to the new image before freeing the old one.
	_surface_texture.texture_rd_rid = new_surf
	_free_surface_buffers(rd)

	_surf_size = size
	_depth_atomic_rid = new_depth
	_accum_atomic_rid = new_accum
	_surf_img_rid = new_surf

	_splat_set = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _render_elem_buffer.rid),
		GRERenderingContext.buffer_uniform(1, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(2, _accum_atomic_rid),
		GRERenderingContext.buffer_uniform(3, _camera_buffer.rid),
	], _splat_shader, 0)

	_smooth_set = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(1, _accum_atomic_rid),
		GRERenderingContext.image_uniform(2, _surf_img_rid),
	], _smooth_shader, 0)

	if not _splat_set.is_valid() or not _smooth_set.is_valid():
		push_error("GREOceanFluid3D: surface uniform set creation failed. Disabling 3D fluid.")
		context.failed = true


func _free_surface_buffers(rd : RenderingDevice) -> void:
	for s in [_splat_set, _smooth_set]:
		if s.is_valid() and rd.uniform_set_is_valid(s):
			rd.free_rid(s)
	_splat_set = RID()
	_smooth_set = RID()
	for r in [_depth_atomic_rid, _accum_atomic_rid, _surf_img_rid]:
		if r.is_valid():
			rd.free_rid(r)
	_depth_atomic_rid = RID()
	_accum_atomic_rid = RID()
	_surf_img_rid = RID()


func _get_mpm_set1(disp_a_rid : RID, disp_b_rid : RID, inter_map_rid : RID, feedback : RID) -> RID:
	var a := disp_a_rid if disp_a_rid.is_valid() else _dummy_disp_array
	var b := disp_b_rid if disp_b_rid.is_valid() else _dummy_disp_array
	var im := inter_map_rid if inter_map_rid.is_valid() else _dummy_src_img
	var key := Vector4i(int(a.get_id() & 0x7fffffff), int(b.get_id() & 0x7fffffff),
		int(im.get_id() & 0x7fffffff), int(feedback.get_id() & 0x7fffffff))
	var existing : RID = _mpm_set1_cache.get(key, RID())
	if existing.is_valid() and context.device.uniform_set_is_valid(existing):
		return existing
	var created := context.device.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _cascade_buffer.rid),
		GRERenderingContext.sampled_uniform(1, _displacement_sampler, a),
		GRERenderingContext.sampled_uniform(2, _displacement_sampler, b),
		GRERenderingContext.sampled_uniform(3, _displacement_sampler, im),
		GRERenderingContext.buffer_uniform(4, feedback),
	], _mpm_shader, 1)
	_mpm_set1_cache[key] = created
	return created
