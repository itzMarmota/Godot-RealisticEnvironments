extends SceneTree
## Run with Forward+ and --fixed-fps 120. Exercise the real orbit controller
## between physics ticks and read the last wake mip across two camera cuts.

const _SCENE := preload("res://demo/ship_water_debug.tscn")


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var scene := _SCENE.instantiate()
	scene.initial_cruise_speed = 8.0
	root.add_child(scene)
	scene._spawn_ship(1)
	scene._apply_camera_preset(1)
	var ship : RigidBody3D = scene._ship
	var camera : Camera3D = scene.camera
	var sim : GREOceanInteraction = scene.water._interaction
	if sim == null:
		push_error("Camera regression needs Forward+ and interactive waves.")
		quit(1)
		return
	ship.position.z = -580.0
	var previous_tick := -1
	var previous := Vector3.ZERO
	var held := 0
	var slip := 0.0
	for frame in 840:
		await RenderingServer.frame_post_draw
		var offset := camera.global_position - ship.global_position
		var tick := Engine.get_physics_frames()
		if frame >= 600 and tick == previous_tick:
			held += 1
			slip = maxf(slip, Vector2(offset.x - previous.x, offset.z - previous.z).length())
		previous = offset
		previous_tick = tick
	var passed := held > 0 and slip < 0.001 and ship.global_position.z < -600.0
	print("Frames between physics ticks: ", held, ", max horizontal slip (m): ", slip)
	var rd := RenderingServer.get_rendering_device()
	var initial := 0.0
	scene._orbit_pitch = -0.42
	scene._orbit_distance = 70.0
	for yaw : float in [PI, 0.0, PI]:
		scene._orbit_yaw = yaw
		for i in 12:
			await RenderingServer.frame_post_draw
		var data := rd.texture_get_data(sim.foam_map.rid, 0)
		var area := data.decode_half(data.size() - 8) * pow(sim.map_size * sim.cell_size, 2)
		print("Orbit yaw (rad): ", yaw, ", wake area (m²): ", area)
		if initial == 0.0:
			initial = area
		passed = passed and area > 0.0 and area >= initial * 0.8
	scene._apply_camera_preset(4)
	for i in 6:
		await RenderingServer.frame_post_draw
	var window := sim.get_window()
	passed = passed and Vector2(window.x - camera.global_position.x, window.y - camera.global_position.z).length() <= 1.5 * sim.cell_size
	if not passed:
		push_error("Check orbit tracking, long runs and wake retention. Run with --fixed-fps 120.")
	quit(0 if passed else 1)
