class_name GREOceanFluid3D extends RefCounted
## Local Narrow-Band GPU MLS-MPM (Hu et al. SIGGRAPH 2018) 3D liquid solver coupled to
## the multi-cascade FFT ocean surface (Chentanez & Muller 2015; Ferstl et al. 2016) and
## a GPU-baked 3D solid hull Signed Distance Field, rendered via Screen-Space Fluid
## Rendering with Yu & Turk (2013) 3D anisotropic ellipsoid splatting and Truong & Yuksel
## (2018) Narrow-Range depth filtering (internal).

const SHADER_DIR := 'res://addons/gre_ocean_system/shaders/compute/'
const SURFACE_SHADER := preload('res://addons/gre_ocean_system/shaders/spatial/fluid_surface.gdshader')

const NX := 80
const NY := 40
const NZ := 128
const GRID_CELLS := NX * NY * NZ # 409,600
const MAX_PARTICLES := 131072    # 128K narrow-band + splash particles
const PARTICLE_BYTES := 80       # 5 vec4s
const RENDER_ELEM_BYTES := 48    # 3 vec4s
const SHIP_BUFFER_BYTES := 208   # 2 mat4s (128) + 5 vec4s (80)
const CAMERA_BUFFER_BYTES := 144 # 2 mat4s (128) + 1 vec4 (16)
const MAX_CASCADES := 8
const CASCADE_BUFFER_BYTES := MAX_CASCADES * GREOceanSurfaceQueries.FLOATS_PER_CASCADE * 4
const SUBSTEPS := 3
const RENDER_PRIORITY := -18
const MIN_SURFACE_SIZE := Vector2i(64, 64)
const MAX_SURFACE_SIZE := Vector2i(1920, 1080)

## Check context.failed after init_gpu().
var context : GRERenderingContext
var surface_texture : Texture2DRD
## When true, skips Narrow-Range smoothing and outputs raw anisotropic splats for debug view.
var bypass_smoothing := false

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
var _has_ship_pos := false
var _warmup_frames := 0
var _frame_index := 0

var _mpm_set0 := RID()
var _mpm_set1_cache := {}
var _surf_size := Vector2i.ZERO
var _depth_atomic_rid := RID()
var _accum_atomic_rid := RID()
var _temp_img_rid := RID()
var _surf_img_rid := RID()
var _splat_set := RID()
var _smooth_set_clear := RID()
var _smooth_set_h := RID()
var _smooth_set_v := RID()

var _quad_instance : MeshInstance3D
var _material : ShaderMaterial
var _has_simulated := false
var _released := false


func init_gpu(parent_node : Node3D, base_water_material : ShaderMaterial) -> void:
	assert(context == null, "GREOceanFluid3D.init_gpu() must only be called once.")
	context = GRERenderingContext.new(RenderingServer.get_rendering_device())
	var rd := context.device

	_sdf_shader = context.load_shader(SHADER_DIR + 'hull_sdf_3d.glsl')
	_mpm_shader = context.load_shader(SHADER_DIR + 'mpm_fluid.glsl')
	_splat_shader = context.load_shader(SHADER_DIR + 'fluid_splat.glsl')
	_smooth_shader = context.load_shader(SHADER_DIR + 'fluid_smooth.glsl')
	if context.failed:
		return
	_sdf_pipeline = rd.compute_pipeline_create(_sdf_shader)
	_mpm_pipeline = rd.compute_pipeline_create(_mpm_shader)
	_splat_pipeline = rd.compute_pipeline_create(_splat_shader)
	_smooth_pipeline = rd.compute_pipeline_create(_smooth_shader)
	if not _sdf_pipeline.is_valid() or not _mpm_pipeline.is_valid() or not _splat_pipeline.is_valid() or not _smooth_pipeline.is_valid():
		context.failed = true
		return

	_ship_buffer = context.create_storage_buffer(SHIP_BUFFER_BYTES)
	_particle_buffer = context.create_storage_buffer(MAX_PARTICLES * PARTICLE_BYTES)
	_freelist_buffer = context.create_storage_buffer(16 + MAX_PARTICLES * 4)
	_grid_atomic_buffer = context.create_storage_buffer(GRID_CELLS * 16)
	_grid_vel_buffer = context.create_storage_buffer(GRID_CELLS * 16)
	_ocean_col_buffer = context.create_storage_buffer(NX * NZ * 16)
	_render_elem_buffer = context.create_storage_buffer(MAX_PARTICLES * RENDER_ELEM_BYTES)
	_camera_buffer = context.create_storage_buffer(CAMERA_BUFFER_BYTES)
	_cascade_buffer = context.create_storage_buffer(CASCADE_BUFFER_BYTES)
	if context.failed:
		return

	# Allocate 3D hull SDF baking & sampling volumes (40x28x80).
	var sdf_sz := GREHullTopography.SDF3D_SIZE
	_sdf_occ_rid = _create_3d_texture(rd, sdf_sz, RenderingDevice.DATA_FORMAT_R8_UNORM,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT)
	_sdf_ping_rid = _create_3d_texture(rd, sdf_sz, RenderingDevice.DATA_FORMAT_R32G32_SFLOAT,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT)
	_sdf_pong_rid = _create_3d_texture(rd, sdf_sz, RenderingDevice.DATA_FORMAT_R32G32_SFLOAT,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT)
	_sdf_3d_rid = _create_3d_texture(rd, sdf_sz, RenderingDevice.DATA_FORMAT_R16_SFLOAT,
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT)

	var dummy_arr_fmt := RDTextureFormat.new()
	dummy_arr_fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D_ARRAY
	dummy_arr_fmt.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	dummy_arr_fmt.width = 1
	dummy_arr_fmt.height = 1
	dummy_arr_fmt.array_layers = 1
	dummy_arr_fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	_dummy_disp_array = rd.texture_create(dummy_arr_fmt, RDTextureView.new())

	var dummy_2d_fmt := RDTextureFormat.new()
	dummy_2d_fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	dummy_2d_fmt.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	dummy_2d_fmt.width = 2
	dummy_2d_fmt.height = 2
	dummy_2d_fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	_dummy_src_img = rd.texture_create(dummy_2d_fmt, RDTextureView.new())

	if (
		not _sdf_occ_rid.is_valid() or not _sdf_ping_rid.is_valid()
		or not _sdf_pong_rid.is_valid() or not _sdf_3d_rid.is_valid()
		or not _dummy_disp_array.is_valid() or not _dummy_src_img.is_valid()
	):
		push_error("GREOceanFluid3D: failed to allocate 3D SDF or fallback GPU textures; 3D fluid is disabled.")
		context.failed = true
		return

	var disp_sampler_state := RDSamplerState.new()
	disp_sampler_state.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	disp_sampler_state.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	disp_sampler_state.repeat_u = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
	disp_sampler_state.repeat_v = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
	_displacement_sampler = rd.sampler_create(disp_sampler_state)

	var sdf_sampler_state := RDSamplerState.new()
	sdf_sampler_state.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	sdf_sampler_state.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	sdf_sampler_state.repeat_u = RenderingDevice.SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE
	sdf_sampler_state.repeat_v = RenderingDevice.SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE
	sdf_sampler_state.repeat_w = RenderingDevice.SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE
	_sdf_sampler = rd.sampler_create(sdf_sampler_state)

	# Build fixed uniform sets for 3D SDF EDT and MPM solver (set 0).
	_sdf_set0 = rd.uniform_set_create([
		GRERenderingContext.image_uniform(0, _sdf_pong_rid),
		GRERenderingContext.image_uniform(1, _sdf_ping_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)
	_sdf_set1 = rd.uniform_set_create([
		GRERenderingContext.image_uniform(0, _sdf_ping_rid),
		GRERenderingContext.image_uniform(1, _sdf_pong_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)
	_sdf_set2 = rd.uniform_set_create([
		GRERenderingContext.image_uniform(0, _sdf_pong_rid),
		GRERenderingContext.image_uniform(1, _sdf_ping_rid),
		GRERenderingContext.image_uniform(2, _sdf_occ_rid),
		GRERenderingContext.image_uniform(3, _sdf_3d_rid),
	], _sdf_shader, 0)

	_mpm_set0 = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _ship_buffer.rid),
		GRERenderingContext.buffer_uniform(1, _particle_buffer.rid),
		GRERenderingContext.buffer_uniform(2, _freelist_buffer.rid),
		GRERenderingContext.buffer_uniform(3, _grid_atomic_buffer.rid),
		GRERenderingContext.buffer_uniform(4, _grid_vel_buffer.rid),
		GRERenderingContext.buffer_uniform(5, _ocean_col_buffer.rid),
		GRERenderingContext.buffer_uniform(6, _render_elem_buffer.rid),
		GRERenderingContext.sampled_uniform(7, _sdf_sampler, _sdf_3d_rid),
	], _mpm_shader, 0)

	_reset_particle_pool()

	surface_texture = Texture2DRD.new()
	_ensure_surface_buffers(Vector2i(640, 360))
	if context.failed:
		return

	_material = ShaderMaterial.new()
	_material.shader = SURFACE_SHADER
	_material.render_priority = RENDER_PRIORITY
	_material.set_shader_parameter(&'fluid_surface_map', surface_texture)
	_copy_shared_parameters_from_water(_material, base_water_material)

	var quad := QuadMesh.new()
	quad.size = Vector2(2.0, 2.0)
	quad.flip_faces = true
	_quad_instance = MeshInstance3D.new()
	_quad_instance.name = &'_OceanFluid3DSurface'
	_quad_instance.mesh = quad
	_quad_instance.material_override = _material
	_quad_instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_quad_instance.extra_cull_margin = 16384.0
	_quad_instance.ignore_occlusion_culling = true
	_quad_instance.visible = false
	parent_node.add_child(_quad_instance, false, Node.INTERNAL_MODE_FRONT)


func release() -> void:
	if _released:
		return
	_released = true
	if is_instance_valid(_quad_instance):
		_quad_instance.queue_free()
	_quad_instance = null
	_material = null
	if surface_texture != null:
		surface_texture.texture_rd_rid = RID()
	if context == null or context.device == null:
		return
	var rd := context.device
	_free_surface_buffers(rd)
	for s in [_sdf_set0, _sdf_set1, _sdf_set2, _mpm_set0]:
		if s.is_valid() and rd.uniform_set_is_valid(s):
			rd.free_rid(s)
	for s_val in _mpm_set1_cache.values():
		var s_rid : RID = s_val
		if s_rid.is_valid() and rd.uniform_set_is_valid(s_rid):
			rd.free_rid(s_rid)
	_mpm_set1_cache.clear()
	for r in [
		_sdf_pipeline, _mpm_pipeline, _splat_pipeline, _smooth_pipeline,
		_sdf_occ_rid, _sdf_ping_rid, _sdf_pong_rid, _sdf_3d_rid,
		_dummy_disp_array, _dummy_src_img, _displacement_sampler, _sdf_sampler,
	]:
		if r.is_valid():
			rd.free_rid(r)
	_sdf_pipeline = RID()
	_mpm_pipeline = RID()
	_splat_pipeline = RID()
	_smooth_pipeline = RID()
	_sdf_occ_rid = RID()
	_sdf_ping_rid = RID()
	_sdf_pong_rid = RID()
	_sdf_3d_rid = RID()
	_dummy_disp_array = RID()
	_dummy_src_img = RID()
	_displacement_sampler = RID()
	_sdf_sampler = RID()
	context.free()
	context = null


func _notification(what : int) -> void:
	if what == NOTIFICATION_PREDELETE and not _released:
		_released = true
		if context != null:
			context.free()
			context = null


func set_shader_parameter(parameter : StringName, value : Variant) -> void:
	if _material != null:
		_material.set_shader_parameter(parameter, value)


func set_render_layers(mask : int) -> void:
	if _quad_instance != null:
		_quad_instance.layers = mask


func set_screen_space_reflections(enabled : bool) -> void:
	if _material != null:
		_material.set_shader_parameter(&'screen_space_reflections_enabled', enabled)


## Steps the local Narrow-Band GPU MLS-MPM 3D fluid solver around the closest active ship.
func step_physics(
	dt : float,
	time_sec : float,
	camera : Camera3D,
	disturbances : Dictionary,
	disp_a_rid : RID,
	disp_b_rid : RID,
	cascade_data : PackedByteArray,
	cascade_count : int,
	water_level : float,
	wind_vel_xz : Vector2,
	intensity_scale : float
) -> void:
	if context == null or context.failed or not _mpm_pipeline.is_valid():
		return
	if intensity_scale <= 0.0:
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

	# Rebake GPU 3D Hull SDF once per hull asset and reset particles on ship switch or teleport.
	if topo.topography_id != _cached_sdf_topo_id:
		_bake_gpu_sdf_3d(topo)
		_cached_sdf_topo_id = topo.topography_id
		_reset_particle_pool()
		_last_ship_pos = ship_pos
		_has_ship_pos = true
	elif _has_ship_pos and ship_pos.distance_squared_to(_last_ship_pos) > 400.0:
		_reset_particle_pool()
		_last_ship_pos = ship_pos
	else:
		_last_ship_pos = ship_pos
		_has_ship_pos = true

	var rd := context.device

	# Upload active cascade data for exact FFT wave elevation & orbital velocity coupling.
	if cascade_count > 0 and not cascade_data.is_empty():
		rd.buffer_update(_cascade_buffer.rid, 0, mini(cascade_data.size(), CASCADE_BUFFER_BYTES), cascade_data)

	# Upload coupled ship rigid-body transform, 3D SDF bounds and 6-DOF velocities.
	var ship_floats := PackedFloat32Array()
	ship_floats.resize(52) # 2*16 + 5*4 = 52 floats = 208 bytes
	_write_transform_mat4(ship_floats, 0, ship_xf.affine_inverse())
	_write_transform_mat4(ship_floats, 16, ship_xf)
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
	ship_floats[43] = 0.0
	ship_floats[44] = primary.angular_velocity.x
	ship_floats[45] = primary.angular_velocity.y
	ship_floats[46] = primary.angular_velocity.z
	ship_floats[47] = 0.0
	ship_floats[48] = com_world.x
	ship_floats[49] = com_world.y
	ship_floats[50] = com_world.z
	ship_floats[51] = intensity_scale
	var sbytes := ship_floats.to_byte_array()
	rd.buffer_update(_ship_buffer.rid, 0, sbytes.size(), sbytes)

	# Clear per-tick seeded_count counter (offset 4 bytes in FreeListBuffer).
	rd.buffer_clear(_freelist_buffer.rid, 4, 4)

	# World-aligned sliding grid centered horizontally on the ship (zero resampling dissipation).
	var dx := clampf(hull_len / 72.0, 0.14, 0.28)
	var inv_dx := 1.0 / dx
	var origin_x := floorf((ship_pos.x - 0.5 * float(NX) * dx) * inv_dx) * dx
	var origin_y := floorf((water_level - 0.42 * float(NY) * dx) * inv_dx) * dx
	var origin_z := floorf((ship_pos.z - 0.5 * float(NZ) * dx) * inv_dx) * dx

	var safe_dt := clampf(dt, 1.0 / 240.0, 1.0 / 30.0)
	var sub_dt := safe_dt / float(SUBSTEPS)
	var gravity_mag := float(ProjectSettings.get_setting('physics/3d/default_gravity', 9.8))
	var seed_budget := 20480 if _warmup_frames < 14 else 4096
	_warmup_frames += 1
	_frame_index += 1

	var set1 := _get_mpm_set1(disp_a_rid, disp_b_rid)
	@warning_ignore("integer_division")
	var grid_groups := GRID_CELLS / 64
	@warning_ignore("integer_division")
	var particle_groups := MAX_PARTICLES / 64

	var cl := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(cl, _mpm_pipeline)
	rd.compute_list_bind_uniform_set(cl, _mpm_set0, 0)
	rd.compute_list_bind_uniform_set(cl, set1, 1)

	for step_i in SUBSTEPS:
		var is_last := 1 if step_i == SUBSTEPS - 1 else 0

		# Pass 0: Clear grid + cache ocean column heights/velocities.
		var pc0 := _pack_mpm_push_constant(0, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level, wind_vel_xz, is_last, time_sec, gravity_mag, seed_budget, _frame_index)
		rd.compute_list_set_push_constant(cl, pc0, pc0.size())
		rd.compute_list_dispatch(cl, grid_groups, 1, 1)
		rd.compute_list_add_barrier(cl)

		# Pass 1: P2G Mass.
		var pc1 := _pack_mpm_push_constant(1, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level, wind_vel_xz, is_last, time_sec, gravity_mag, seed_budget, _frame_index)
		rd.compute_list_set_push_constant(cl, pc1, pc1.size())
		rd.compute_list_dispatch(cl, particle_groups, 1, 1)
		rd.compute_list_add_barrier(cl)

		# Pass 2: P2G Momentum + Tait Liquid Pressure.
		var pc2 := _pack_mpm_push_constant(2, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level, wind_vel_xz, is_last, time_sec, gravity_mag, seed_budget, _frame_index)
		rd.compute_list_set_push_constant(cl, pc2, pc2.size())
		rd.compute_list_dispatch(cl, particle_groups, 1, 1)
		rd.compute_list_add_barrier(cl)

		# Pass 3: Grid Update + Ocean Boundary + 3D Hull SDF Coupling + Narrow-Band Seeding.
		var pc3 := _pack_mpm_push_constant(3, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level, wind_vel_xz, is_last, time_sec, gravity_mag, seed_budget, _frame_index)
		rd.compute_list_set_push_constant(cl, pc3, pc3.size())
		rd.compute_list_dispatch(cl, grid_groups, 1, 1)
		rd.compute_list_add_barrier(cl)

		# Pass 4: G2P + Advect + Hull Anti-Penetration + Anisotropic Render Output.
		var pc4 := _pack_mpm_push_constant(4, sub_dt, dx, inv_dx, origin_x, origin_y, origin_z, cascade_count, water_level, wind_vel_xz, is_last, time_sec, gravity_mag, seed_budget, _frame_index)
		rd.compute_list_set_push_constant(cl, pc4, pc4.size())
		rd.compute_list_dispatch(cl, particle_groups, 1, 1)
		if step_i < SUBSTEPS - 1:
			rd.compute_list_add_barrier(cl)

	rd.compute_list_end()
	_has_simulated = true


## Renders the current 3D fluid field into the half-resolution SSFR surface texture for camera.
func render_surface(camera : Camera3D, viewport_size : Vector2i, time_sec : float, intensity_scale : float, camera_underwater : bool) -> void:
	if _quad_instance == null or _material == null:
		return
	if camera == null or camera_underwater or not _has_simulated or intensity_scale <= 0.0 or viewport_size.x < 8 or viewport_size.y < 8:
		_quad_instance.visible = false
		return

	@warning_ignore("integer_division")
	var target_size := Vector2i(viewport_size.x / 2, viewport_size.y / 2).clamp(MIN_SURFACE_SIZE, MAX_SURFACE_SIZE)
	_ensure_surface_buffers(target_size)
	if context.failed or not _surf_img_rid.is_valid():
		_quad_instance.visible = false
		return

	var rd := context.device
	var w2v := camera.global_transform.affine_inverse()
	var proj := camera.get_camera_projection()
	var focal_px_y := 0.5 * float(_surf_size.y) * absf(proj.y.y)

	var cam_floats := PackedFloat32Array()
	cam_floats.resize(36)
	_write_transform_mat4(cam_floats, 0, w2v)
	_write_projection_mat4(cam_floats, 16, proj)
	cam_floats[32] = float(_surf_size.x)
	cam_floats[33] = float(_surf_size.y)
	cam_floats[34] = camera.near
	cam_floats[35] = focal_px_y
	var cam_bytes := cam_floats.to_byte_array()
	rd.buffer_update(_camera_buffer.rid, 0, cam_bytes.size(), cam_bytes)

	var gx := ceili(float(_surf_size.x) / 8.0)
	var gy := ceili(float(_surf_size.y) / 8.0)

	var cl := rd.compute_list_begin()

	# 1. Clear atomic depth & thickness/spray accumulators.
	var pc_clear := GRERenderingContext.create_push_constant([0, _surf_size.x, _surf_size.y, focal_px_y])
	rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
	rd.compute_list_bind_uniform_set(cl, _smooth_set_clear, 0)
	rd.compute_list_set_push_constant(cl, pc_clear, pc_clear.size())
	rd.compute_list_dispatch(cl, gx, gy, 1)
	rd.compute_list_add_barrier(cl)

	# 2. Splat true 3D anisotropic ellipsoids (Yu & Turk 2013).
	rd.compute_list_bind_compute_pipeline(cl, _splat_pipeline)
	rd.compute_list_bind_uniform_set(cl, _splat_set, 0)
	@warning_ignore("integer_division")
	rd.compute_list_dispatch(cl, MAX_PARTICLES / 64, 1, 1)
	rd.compute_list_add_barrier(cl)

	if bypass_smoothing:
		var pc_raw := GRERenderingContext.create_push_constant([3, _surf_size.x, _surf_size.y, focal_px_y])
		rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
		rd.compute_list_bind_uniform_set(cl, _smooth_set_v, 0)
		rd.compute_list_set_push_constant(cl, pc_raw, pc_raw.size())
		rd.compute_list_dispatch(cl, gx, gy, 1)
	else:
		# 3. Horizontal Narrow-Range Filter (Truong & Yuksel 2018).
		var pc_h := GRERenderingContext.create_push_constant([1, _surf_size.x, _surf_size.y, focal_px_y])
		rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
		rd.compute_list_bind_uniform_set(cl, _smooth_set_h, 0)
		rd.compute_list_set_push_constant(cl, pc_h, pc_h.size())
		rd.compute_list_dispatch(cl, gx, gy, 1)
		rd.compute_list_add_barrier(cl)

		# 4. Vertical Narrow-Range Filter -> _surf_img_rid.
		var pc_v := GRERenderingContext.create_push_constant([2, _surf_size.x, _surf_size.y, focal_px_y])
		rd.compute_list_bind_compute_pipeline(cl, _smooth_pipeline)
		rd.compute_list_bind_uniform_set(cl, _smooth_set_v, 0)
		rd.compute_list_set_push_constant(cl, pc_v, pc_v.size())
		rd.compute_list_dispatch(cl, gx, gy, 1)

	rd.compute_list_end()

	_material.set_shader_parameter(&'fluid_time', time_sec)
	_quad_instance.visible = true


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


func _bake_gpu_sdf_3d(topo : GREHullTopography) -> void:
	var rd := context.device
	var sz := GREHullTopography.SDF3D_SIZE
	rd.texture_update(_sdf_occ_rid, 0, topo.sdf3d_occupancy)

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


func _reset_particle_pool() -> void:
	var rd := context.device
	var init_p := PackedFloat32Array()
	init_p.resize(MAX_PARTICLES * 20)
	init_p.fill(0.0)
	for i in MAX_PARTICLES:
		init_p[i * 20 + 3] = -1.0
	var pbytes := init_p.to_byte_array()
	rd.buffer_update(_particle_buffer.rid, 0, pbytes.size(), pbytes)

	var fl := PackedInt32Array()
	fl.resize(4 + MAX_PARTICLES)
	fl[0] = MAX_PARTICLES
	fl[1] = 0
	fl[2] = 0
	fl[3] = 0
	for i in MAX_PARTICLES:
		fl[4 + i] = i
	var flbytes := fl.to_byte_array()
	rd.buffer_update(_freelist_buffer.rid, 0, flbytes.size(), flbytes)

	rd.buffer_clear(_render_elem_buffer.rid, 0, MAX_PARTICLES * RENDER_ELEM_BYTES)
	_warmup_frames = 0


func _ensure_surface_buffers(size : Vector2i) -> void:
	if size == _surf_size and _surf_img_rid.is_valid():
		return
	var rd := context.device
	var count := size.x * size.y
	var new_depth := rd.storage_buffer_create(count * 4)
	var new_accum := rd.storage_buffer_create(count * 8)

	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	fmt.format = RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	fmt.width = size.x
	fmt.height = size.y
	fmt.mipmaps = 1
	fmt.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT
	)
	var new_temp := rd.texture_create(fmt, RDTextureView.new())
	var new_surf := rd.texture_create(fmt, RDTextureView.new())

	if not new_depth.is_valid() or not new_accum.is_valid() or not new_temp.is_valid() or not new_surf.is_valid():
		push_error("GREOceanFluid3D: failed to resize %s SSFR buffers; keeping previous state." % size)
		for r in [new_depth, new_accum, new_temp, new_surf]:
			if r.is_valid():
				rd.free_rid(r)
		if not _surf_img_rid.is_valid():
			context.failed = true
		return

	# Swap Texture2DRD directly to the new image before freeing the old one.
	surface_texture.texture_rd_rid = new_surf
	_free_surface_buffers(rd)

	_surf_size = size
	_depth_atomic_rid = new_depth
	_accum_atomic_rid = new_accum
	_temp_img_rid = new_temp
	_surf_img_rid = new_surf

	_splat_set = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _render_elem_buffer.rid),
		GRERenderingContext.buffer_uniform(1, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(2, _accum_atomic_rid),
		GRERenderingContext.buffer_uniform(3, _camera_buffer.rid),
	], _splat_shader, 0)

	_smooth_set_clear = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(1, _accum_atomic_rid),
		GRERenderingContext.image_uniform(2, _dummy_src_img),
		GRERenderingContext.image_uniform(3, _surf_img_rid),
	], _smooth_shader, 0)

	_smooth_set_h = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(1, _accum_atomic_rid),
		GRERenderingContext.image_uniform(2, _dummy_src_img),
		GRERenderingContext.image_uniform(3, _temp_img_rid),
	], _smooth_shader, 0)

	_smooth_set_v = rd.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _depth_atomic_rid),
		GRERenderingContext.buffer_uniform(1, _accum_atomic_rid),
		GRERenderingContext.image_uniform(2, _temp_img_rid),
		GRERenderingContext.image_uniform(3, _surf_img_rid),
	], _smooth_shader, 0)


func _free_surface_buffers(rd : RenderingDevice) -> void:
	for s in [_splat_set, _smooth_set_clear, _smooth_set_h, _smooth_set_v]:
		if s.is_valid() and rd.uniform_set_is_valid(s):
			rd.free_rid(s)
	_splat_set = RID()
	_smooth_set_clear = RID()
	_smooth_set_h = RID()
	_smooth_set_v = RID()
	for r in [_depth_atomic_rid, _accum_atomic_rid, _temp_img_rid, _surf_img_rid]:
		if r.is_valid():
			rd.free_rid(r)
	_depth_atomic_rid = RID()
	_accum_atomic_rid = RID()
	_temp_img_rid = RID()
	_surf_img_rid = RID()


func _get_mpm_set1(disp_a_rid : RID, disp_b_rid : RID) -> RID:
	var a := disp_a_rid if disp_a_rid.is_valid() else _dummy_disp_array
	var b := disp_b_rid if disp_b_rid.is_valid() else _dummy_disp_array
	var key := Vector2i(int(a.get_id() & 0x7fffffff), int(b.get_id() & 0x7fffffff))
	var existing : RID = _mpm_set1_cache.get(key, RID())
	if existing.is_valid() and context.device.uniform_set_is_valid(existing):
		return existing
	var created := context.device.uniform_set_create([
		GRERenderingContext.buffer_uniform(0, _cascade_buffer.rid),
		GRERenderingContext.sampled_uniform(1, _displacement_sampler, a),
		GRERenderingContext.sampled_uniform(2, _displacement_sampler, b),
	], _mpm_shader, 1)
	_mpm_set1_cache[key] = created
	return created


static func _create_3d_texture(rd : RenderingDevice, sz : Vector3i, fmt_enum : RenderingDevice.DataFormat, usage : int) -> RID:
	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_3D
	fmt.format = fmt_enum
	fmt.width = sz.x
	fmt.height = sz.y
	fmt.depth = sz.z
	fmt.mipmaps = 1
	fmt.usage_bits = usage
	return rd.texture_create(fmt, RDTextureView.new())


static func _pack_mpm_push_constant(
	pass_mode : int,
	dt : float,
	dx : float,
	inv_dx : float,
	origin_x : float,
	origin_y : float,
	origin_z : float,
	cascade_count : int,
	water_level : float,
	wind_xz : Vector2,
	is_last_substep : int,
	sim_time : float,
	gravity_y : float,
	seed_budget : int,
	frame_index : int
) -> PackedByteArray:
	return GRERenderingContext.create_push_constant([
		pass_mode,
		dt,
		dx,
		inv_dx,
		origin_x,
		origin_y,
		origin_z,
		maxi(cascade_count, 0),
		water_level,
		wind_xz.x,
		wind_xz.y,
		is_last_substep,
		sim_time,
		gravity_y,
		seed_budget,
		frame_index,
	])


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


static func _write_transform_mat4(buf : PackedFloat32Array, o : int, xf : Transform3D) -> void:
	var bx := xf.basis.x
	var by := xf.basis.y
	var bz := xf.basis.z
	var p := xf.origin
	buf[o] = bx.x; buf[o + 1] = bx.y; buf[o + 2] = bx.z; buf[o + 3] = 0.0
	buf[o + 4] = by.x; buf[o + 5] = by.y; buf[o + 6] = by.z; buf[o + 7] = 0.0
	buf[o + 8] = bz.x; buf[o + 9] = bz.y; buf[o + 10] = bz.z; buf[o + 11] = 0.0
	buf[o + 12] = p.x; buf[o + 13] = p.y; buf[o + 14] = p.z; buf[o + 15] = 1.0


static func _write_projection_mat4(buf : PackedFloat32Array, o : int, proj : Projection) -> void:
	buf[o] = proj.x.x; buf[o + 1] = proj.x.y; buf[o + 2] = proj.x.z; buf[o + 3] = proj.x.w
	buf[o + 4] = proj.y.x; buf[o + 5] = proj.y.y; buf[o + 6] = proj.y.z; buf[o + 7] = proj.y.w
	buf[o + 8] = proj.z.x; buf[o + 9] = proj.z.y; buf[o + 10] = proj.z.z; buf[o + 11] = proj.z.w
	buf[o + 12] = proj.w.x; buf[o + 13] = proj.w.y; buf[o + 14] = proj.w.z; buf[o + 15] = proj.w.w
