extends SceneTree
## Fixed-step foam study. Launch with --fixed-fps 60 --script res://demo/foam_replay.gd
## and append -- stills, -- movie or -- profile. See docs/foam-replay.md.

const _SCENE := preload("res://demo/ship_water_debug.tscn")
const _STILLS := [248, 346, 435, 598]
var _samples := {}
var _rd : RenderingDevice

func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	_rd = RenderingServer.get_rendering_device()
	var args := OS.get_cmdline_user_args()
	var mode := args[0] if not args.is_empty() else "stills"
	var variant := args[1] if args.size() > 1 else "full"
	var hull := args[2] if args.size() > 2 else "rowboat"
	var hull_index := ["caravel", "rowboat", "simple"].find(hull)
	if hull_index < 0:
		push_error("Expected caravel, rowboat or simple.")
		quit(1)
		return
	if variant not in ["full", "instant", "no-contact", "fallback", "no-foam", "drift", "turn", "stop", "reverse"]:
		push_error("Expected full, instant, no-contact, fallback, no-foam, drift, turn, stop or reverse.")
		quit(1)
		return
	if _rd == null or mode not in ["movie", "profile", "stills"]:
		push_error("Foam replay requires Forward+ and a replay mode (movie, profile or stills).")
		quit(1)
		return
	var folder := "res://build/foam/wet/" + variant + "-" + mode
	if hull != "rowboat":
		folder += "-" + hull
	if DirAccess.make_dir_recursive_absolute(folder) != OK:
		push_error("Cannot create " + folder)
		quit(1)
		return
	var scene := _SCENE.instantiate()
	scene.initial_cruise_speed = 8.0
	scene.initial_wind_speed = 10.0
	scene.initial_wind_direction = 0.0
	scene.get_node("WindSystem").wind_speed = scene.initial_wind_speed
	scene.get_node("WindSystem").wind_direction = 0.0
	root.add_child(scene)
	if hull_index != 0:
		scene._spawn_ship(hull_index)
	var travel := -1.0 if variant == "reverse" else 1.0
	scene._target_speed = travel * scene.initial_cruise_speed
	scene._ui_layer.hide()
	# The interactive camera uses wall time. Advance its orbit ourselves so
	# readbacks and file compression cannot change the next frame's framing.
	scene.set_process(false)
	scene.set_process_unhandled_input(false)
	var water : GREOceanSystem = scene.water
	var surface := GREWaterSurface.find(water)
	var body : GREBuoyantBody = scene._buoyant
	var ship : RigidBody3D = scene._ship
	if surface == null or water._interaction == null or body == null or ship == null:
		push_error("Foam replay requires water queries and the interaction solver.")
		quit(1)
		return
	if variant == "fallback":
		water.spray_sheet_intensity = 0.0
	water.set_foam_debug_sources(true, variant != "no-contact", variant != "no-contact", true, true, variant != "instant", variant != "drift")
	if variant == "no-foam":
		water.foam_intensity = 0.0
	var vp := root.get_viewport_rid()
	var draw_stamp := _rd.capture_timestamp.bind("draw")
	if mode == "profile":
		RenderingServer.viewport_set_measure_render_time(vp, true)
		physics_frame.connect(_rd.capture_timestamp.bind("tick"))
		process_frame.connect(_rd.capture_timestamp.bind("update"))
		RenderingServer.frame_pre_draw.connect(draw_stamp)
	var trace := FileAccess.open(folder + "/track.csv", FileAccess.WRITE)
	if trace == null:
		push_error("Cannot write the replay trace in " + folder)
		quit(1)
		return
	trace.store_line("frame,x,y,z,vy,pitch_deg,probe_y,query_age_s")
	for f in 600:
		if variant == "turn":
			scene._heading_target = sin(clampf((f - 120.0) / 360.0, 0.0, 1.0) * TAU)
		elif variant == "stop" and f == 240:
			scene._target_speed = 0.0
		var t := smoothstep(252.0, 530.0, float(f))
		scene._orbit_pitch = lerpf(-0.185, -0.89, t)
		scene._orbit_distance = lerpf(17.0, 42.0, t) if hull_index == 0 else lerpf(5.7, 26.0, t)
		scene._orbit_focus_z_bias = travel * lerpf(-0.9, 8.0, t)
		scene._orbit_yaw = lerpf(1.06, PI - 0.23, smoothstep(186.0, 495.0, float(f)))
		if travel < 0.0:
			scene._orbit_yaw += PI
		scene._smoothed_focus = scene._compute_target_focus()
		scene._update_orbit_camera(0.0)
		await RenderingServer.frame_post_draw
		var result := surface.get_query_result(body)
		var p := ship.global_position
		var height := body.get_point_depth(p) + p.y
		if result != null and is_finite(height):
			trace.store_csv_line(PackedStringArray([str(f), str(p.x), str(p.y), str(p.z), str(ship.linear_velocity.y),
				str(ship.rotation_degrees.x), str(height), str(surface.get_query_age(result))]))
		if mode == "profile":
			if f >= 180:
				_sample("viewport_ms", RenderingServer.viewport_get_measured_render_time_gpu(vp))
				_sample("vram_MiB", float(_rd.get_memory_usage(RenderingDevice.MEMORY_TOTAL)) / 1048576.0)
				_timestamps()
		elif (mode == "stills" and f in _STILLS) or (mode == "movie" and f >= 180 and f % 2 == 0):
			var path := folder + "/frame%03d.png" % f
			if mode == "movie":
				path = folder + "/frame%03d.jpg" % ((f - 180) >> 1)
			if not _capture(path):
				quit(1)
				return
		if mode == "stills" and f == 598 and variant not in ["turn", "stop"]:
			if not _measure_wake(water._interaction, ship.global_position, travel):
				quit(1)
				return
	trace.close()
	if mode == "stills":
		scene._set_paused(true)
		for view in [0, 11, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]:
			water.get_water_material().set_shader_parameter(&"water_debug_view", view)
			await RenderingServer.frame_post_draw
			if not _capture(folder + "/view%02d.png" % view):
				quit(1)
				return
	if mode == "profile":
		RenderingServer.frame_pre_draw.disconnect(draw_stamp)
	for label in _samples:
		var values : Array = _samples[label]
		values.sort()
		print("%s n=%d median=%.4f p95=%.4f" % [label, values.size(), values[values.size() >> 1], values[ceili(0.95 * values.size()) - 1]])
	print("Replay complete ", folder, " ", root.size, " ", ship.global_position)
	quit()


func _capture(path : String) -> bool:
	var img := root.get_texture().get_image()
	if img != null:
		var err := img.save_jpg(path, 0.98) if path.ends_with(".jpg") else img.save_png(path)
		if err == OK:
			return true
	push_error("Cannot capture " + path)
	return false


func _sample(label : String, value : float) -> void:
	if not _samples.has(label):
		_samples[label] = []
	_samples[label].append(value)


func _timestamps() -> void:
	var stamps := {}
	for i in _rd.get_captured_timestamps_count():
		var key := _rd.get_captured_timestamp_name(i)
		if key in ["tick", "update", "draw"]:
			stamps[key] = _rd.get_captured_timestamp_gpu_time(i)
	if stamps.has("tick") and stamps.has("update") and stamps.has("draw"):
		_sample("physics_ms", (stamps.update - stamps.tick) * 1e-6)
		_sample("update_ms", (stamps.draw - stamps.update) * 1e-6)


# Forward is -Z. Sample 1 m deep sections in the rest grid, over
# +/- 8 m either side of the boat. Never stall the profile run for a readback.
func _measure_wake(interaction : GREOceanInteraction, p : Vector3, travel : float) -> bool:
	var data := _rd.texture_get_data(interaction.foam_map.rid, 0)
	var size := interaction.map_size
	var dx := interaction.cell_size
	var offset := interaction.get_foam_offset()
	if data.size() < size * size * 8:
		push_error("Failed to read the wake map.")
		return false
	for distance : int in [6, 10, 15, 20, 25, 30]:
		var center := Vector2i(((Vector2(p.x, p.z + travel * distance) - offset) / dx).round())
		var half_rows := maxi(1, roundi(0.5 / dx))
		var width := 0.0
		var integral := 0.0
		var moment := 0.0
		var second := 0.0
		for x in range(-roundi(8.0 / dx), roundi(8.0 / dx)):
			var mean := 0.0
			for z in range(-half_rows, half_rows):
				var cell := Vector2i(posmod(center.x + x, size), posmod(center.y + z, size))
				mean += data.decode_half(8 * (cell.y * size + cell.x))
			mean /= 2.0 * half_rows
			if mean > 0.25:
				width += dx
			integral += mean * dx
			moment += mean * dx * (x * dx)
			second += mean * dx * (x * dx) * (x * dx)
		var norm := maxf(integral, 1e-8)
		print("astern=%dm width=%.2fm integral=%.4fm variance=%.4fm²" % [distance, width, integral, second / norm - pow(moment / norm, 2.0)])
	return true
