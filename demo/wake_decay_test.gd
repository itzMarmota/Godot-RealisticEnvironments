extends SceneTree
## Deposit one pulse with zero wave impulse. Validate front decay, residue and clearing on the GPU.

const _SIZE := 128


func _initialize() -> void:
	_run.call_deferred()


func _sum_map(rd : RenderingDevice, rid : RID) -> Vector4:
	var bytes := rd.texture_get_data(rid, 0)
	if bytes.size() < _SIZE * _SIZE * 8:
		push_error("Missing foam texture data.")
		return Vector4(-1, -1, -1, -1)
	var totals := Vector4.ZERO
	for i in range(0, _SIZE * _SIZE * 8, 8):
		var sample := Vector4(bytes.decode_half(i), bytes.decode_half(i + 2), bytes.decode_half(i + 4), bytes.decode_half(i + 6))
		if not sample.is_finite() or sample[sample.min_axis_index()] < 0.0 or sample[sample.max_axis_index()] > 1.0:
			push_error("Foam channel out of range.")
			return Vector4(-1, -1, -1, -1)
		totals += sample
	return totals


func _run() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		push_error("Wake test needs Forward+.")
		quit(1)
		return
	var sim := GREOceanInteraction.new()
	sim.init_gpu(_SIZE, 0.25)
	if sim.context.failed:
		quit(1)
		return
	var camera := Camera3D.new()
	root.add_child(camera)
	var passed := true
	for fps : int in [30, 60, 120]:
		var dt := 1.0 / fps
		var drift := Vector3(-0.28, 0.0, 0.23)
		# Place the pulse at the repeat seam. It should travel across it.
		sim.foam_sources = 0
		sim.step(dt, camera, {}, 100.0, drift)
		sim.foam_sources = GREOceanInteraction.ALL_FOAM_SOURCES
		var pulse := PackedInt32Array([1024, 0]).to_byte_array()
		rd.buffer_update(sim.feedback_buffer.rid, 0, pulse.size(), pulse)
		sim.step(dt, camera, {}, 100.0, drift)
		var start := _sum_map(rd, sim.foam_map.rid)
		passed = passed and start.z == 0.0 and start.w > 0.6 and start.y > 0.5
		for second in 4:
			for f in fps:
				sim.step(dt, camera, {}, 100.0, drift)
				if f % 16 == 0:
					await process_frame
			var values := _sum_map(rd, sim.foam_map.rid)
			var elapsed := float(second + 1)
			var expected := start.y * exp(-elapsed / 0.55)
			print("fps=%d t=%ds area=%.5f front=%.5f expected=%.5f" % [fps, second + 1, values.x, values.y, expected])
			passed = passed and absf(values.y - expected) < 0.001 and values.w == 0.0 and values.x > 0.3
		var waves := rd.texture_get_data(sim.map.rid, 0)
		passed = passed and not waves.is_empty() and waves.count(0) == waves.size()
		camera.position.x += _SIZE * sim.cell_size * 2.0
		sim.step(dt, camera, {}, 100.0, drift)
		passed = passed and _sum_map(rd, sim.foam_map.rid) == Vector4.ZERO
		camera.position.x = 0.0
	# Stop production while a pulse is present. At equal ages the shorter
	# lifetime must leave less residue, with identical front decay.
	var pulse_data := PackedInt32Array([1024, 0]).to_byte_array()
	var short_area := 0.0
	for lifetime : float in [1.0, 8.0]:
		sim.foam_sources = 0
		sim.step(1.0 / 60.0, camera, {}, 100.0, Vector3.ZERO)
		sim.foam_sources = GREOceanInteraction.ALL_FOAM_SOURCES
		rd.buffer_update(sim.feedback_buffer.rid, 0, pulse_data.size(), pulse_data)
		sim.step(1.0 / 60.0, camera, {}, 100.0, Vector3.ZERO, RID(), RID(), PackedByteArray(), 0, 0.0, lifetime)
		passed = passed and _sum_map(rd, sim.foam_map.rid) == Vector4.ZERO
		rd.buffer_update(sim.feedback_buffer.rid, 0, pulse_data.size(), pulse_data)
		sim.step(1.0 / 60.0, camera, {}, 100.0, Vector3.ZERO)
		for tick in 120:
			sim.step(1.0 / 60.0, camera, {}, 100.0, Vector3.ZERO, RID(), RID(), PackedByteArray(), 0, 0.0, lifetime)
			if tick % 16 == 0:
				await process_frame
		var remaining := _sum_map(rd, sim.foam_map.rid)
		passed = passed and absf(remaining.y - 0.02278) < 0.001
		if lifetime == 1.0:
			short_area = remaining.x
		else:
			passed = passed and short_area > 0.0 and remaining.x > 2.0 * short_area
	sim.foam_sources = 0
	sim.step(1.0 / 60.0, camera, {}, 100.0, Vector3.ZERO)
	sim.foam_sources = GREOceanInteraction.ALL_FOAM_SOURCES
	# A drifting hull has zero incident flow, and a jump must not inject
	# along the skipped segment. Turning should entrain air on both ends.
	var hull := GREWaterDisturbance.new()
	hull.depth = 0.4
	hull.half_extents = Vector2(3.0, 1.0)
	hull.water_velocity = Vector3(0.6, 0.0, 0.0)
	var dt_hull := 1.0 / 60.0
	for i in 24:
		hull.position += hull.water_velocity * dt_hull
		if i == 12:
			hull.position.x += 4.0
		sim.step(dt_hull, camera, {1: hull}, 100.0, hull.water_velocity)
	passed = passed and _sum_map(rd, sim.foam_map.rid) == Vector4.ZERO
	hull.forward = hull.forward.rotated(Vector3.UP, 0.04)
	sim.step(dt_hull, camera, {1: hull}, 100.0, hull.water_velocity)
	passed = passed and _sum_map(rd, sim.foam_map.rid).w > 0.0
	sim.foam_sources = 0
	sim.step(dt_hull, camera, {1: hull}, 100.0, hull.water_velocity)
	passed = passed and _sum_map(rd, sim.foam_map.rid) == Vector4.ZERO
	if not passed:
		push_error("Front decay, wave isolation or window reset failed.")
	quit(0 if passed else 1)
