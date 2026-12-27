extends SceneTree
## Exercise the real FFT, whitecap and wake passes together without a ship.
## Frame scheduling and seeds are controlled independently of GPU readbacks.
const _OCEAN := preload("res://addons/gre_ocean_system/ocean_system.tscn")
const _SECONDS := 15
const _WARMUP := 6
# Fractional area in the shared mip, 40 s replay, default 80 km fetch.
# Regression references for this spectrum and seed, not measured ocean data.
const _REFERENCE := {4: 0.0000121, 5: 0.000178, 8: 0.003319, 10: 0.007707, 15: 0.020570, 20: 0.037370}


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		push_error("Whitecap test needs Forward+.")
		quit(1)
		return
	var camera := Camera3D.new()
	camera.far = 60000.0
	camera.position.y = 180.0
	camera.rotation.x = -PI / 2.0
	root.add_child(camera)
	var passed := true
	var baseline := Vector2.ZERO
	for hz : int in [60, 30, 120]:
		var ocean := _make_ocean(10, true)
		if ocean._whitecap == null or ocean._interaction == null or ocean._wave_generator == null:
			push_error("Whitecap test requires all three GPU simulations.")
			quit(1)
			return
		var dt := 1.0 / hz
		var total := Vector2.ZERO
		for frame in _SECONDS * hz + 1:
			ocean._time += dt
			ocean._update_waves(dt)
			ocean._update_cascade_uniforms()
			ocean._physics_process(dt)
			if frame % 8 == 0:
				await process_frame
			if frame == 0:
				passed = passed and _area(rd, ocean._whitecap.map.rid) == Vector2.ZERO
			if frame > _WARMUP * hz and frame % hz == 0:
				var sample := _area(rd, ocean._whitecap.map.rid)
				passed = passed and sample.is_finite() and sample.x <= 1.0 and sample.x >= sample.y and sample.y > 0.0
				total += sample
		var mean := total / (_SECONDS - _WARMUP)
		passed = passed and _area(rd, ocean._interaction.foam_map.rid) == Vector2.ZERO
		if hz == 60:
			baseline = mean
			var handoff := await _compare_windows(ocean, camera)
			passed = passed and handoff
		print("Hz=", hz, " mean total/front=", mean)
		for i in 2:
			passed = passed and absf(mean[i] - baseline[i]) <= 0.10 * baseline[i]
		# New cells need a previous compression sample before they can break.
		camera.position.x += 2048.0
		ocean._physics_process(dt)
		passed = passed and _area(rd, ocean._whitecap.map.rid) == Vector2.ZERO
		ocean.whitecap_generation = 0.0
		for frame in 10:
			ocean._time += dt
			ocean._update_waves(dt)
			ocean._update_cascade_uniforms()
			ocean._physics_process(dt)
		passed = passed and _area(rd, ocean._whitecap.map.rid) == Vector2.ZERO
		if hz == 60:
			# Rebuild FFT resources without a wake grid. No old compression
			# may survive the switch to still water.
			ocean.spectrum.wind_speed = 0.0
			ocean.spectrum.swell_height = 0.0
			ocean.whitecap_generation = 6.0
			ocean.simulation_map_size = 256
			for frame in 60:
				ocean._time += dt
				ocean._update_waves(dt)
				ocean._update_cascade_uniforms()
				ocean._physics_process(dt)
				if frame % 8 == 0:
					await process_frame
			passed = passed and _area(rd, ocean._whitecap.map.rid) == Vector2.ZERO
		camera.position.x = 0.0
		ocean.queue_free()
		await process_frame
	var sweep_ok := await _check_wind_response(rd)
	if not passed or not sweep_ok:
		push_error("Wind response, whitecap timestep, wake isolation, camera jump or generation check failed.")
	quit(0 if passed and sweep_ok else 1)


func _make_ocean(wind : int, with_wake : bool) -> GREOceanSystem:
	var ocean : GREOceanSystem = _OCEAN.instantiate()
	ocean.spectrum = ocean.spectrum.duplicate()
	ocean.spectrum.wind_speed = wind
	ocean.spectrum.wind_direction = 0.0
	ocean.spray_sheet_intensity = 0.0
	if not with_wake:
		ocean.interaction_map_size = 0
	for i in ocean.cascades.size():
		ocean._cascade_states[i] = GREWaveCascadeState.new(Vector2i(1287, 995 + i), 120.0 + PI * i)
	root.add_child(ocean)
	ocean.set_process(false)
	ocean.set_physics_process(false)
	return ocean


func _check_wind_response(rd : RenderingDevice) -> bool:
	var previous := Vector2.ZERO
	var passed := true
	for wind : int in _REFERENCE:
		var ocean := _make_ocean(wind, false)
		if ocean._whitecap == null or ocean._wave_generator == null:
			ocean.queue_free()
			return false
		var mean := Vector2.ZERO
		for frame in 2401:
			ocean._time += 1.0 / 60.0
			ocean._update_waves(1.0 / 60.0)
			ocean._update_cascade_uniforms()
			ocean._physics_process(1.0 / 60.0)
			if frame % 12 == 0:
				await process_frame
			if frame > 1200 and frame % 60 == 0:
				var sample := _area(rd, ocean._whitecap.map.rid)
				if not sample.is_finite() or sample.y < 0.0 or sample.x < sample.y or sample.x > 1.0:
					passed = false
				mean += sample / 20.0
		var reference : float = _REFERENCE[wind]
		print("Wind=%d m/s, total=%.5f%% front=%.5f%%" % [wind, mean.x * 100.0, mean.y * 100.0])
		if absf(mean.x - reference) > 0.15 * reference or mean.x <= previous.x or mean.y <= previous.y:
			push_error("Natural coverage outside calibration at %d m/s." % wind)
			passed = false
		previous = mean
		ocean.queue_free()
		await process_frame
	return passed


func _area(rd : RenderingDevice, rid : RID) -> Vector2:
	var data := rd.texture_get_data(rid, 0)
	if data.size() < 8:
		push_error("Cannot read foam mips.")
		return -Vector2.ONE
	return Vector2(data.decode_half(data.size() - 8), data.decode_half(data.size() - 6))


# Freeze time, release the entire interaction grid, and compare the target
# area across the former near/far seam. Allow for a small dithering error.
func _compare_windows(ocean : GREOceanSystem, camera : Camera3D) -> bool:
	ocean._lod_grid.update(camera, ocean.global_position, ocean.water_level, ocean.mesh_base_cell_size, ocean.get_path())
	ocean._update_micro_roughness()
	var mat := ocean.get_water_material()
	mat.set_shader_parameter(&"water_debug_view", 23)
	var images : Array[Image] = []
	for enabled in [true, false]:
		if not enabled:
			ocean.interaction_map_size = 0
			if ocean._interaction != null:
				return false
		for frame in 3:
			await RenderingServer.frame_post_draw
		var img := root.get_texture().get_image()
		if img == null or img.is_empty():
			push_error("Cannot read the whitecap comparison viewport.")
			return false
		images.append(img)
	var signal_sum := 0.0
	var error := 0.0
	for y in range(0, images[0].get_height(), 2):
		for x in range(0, images[0].get_width(), 2):
			var value := images[0].get_pixel(x, y).r
			signal_sum += value
			error += absf(value - images[1].get_pixel(x, y).r)
	print("Relative image error (interaction on/off)=", error / maxf(signal_sum, 1e-6))
	return signal_sum > 0.0 and error <= 0.02 * signal_sum
