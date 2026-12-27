extends Node3D
## Minimal interactive sandbox for tuning ship-water interaction:
## hull wake, 2.5D deck shallow-water overtopping, and 3D bow spray/sheets.

const SHIP_PRESETS := [
	{
		"name": "Caravel",
		"scene": preload("res://demo/floating_box.tscn"),
		"orbit_distance": 16.5,
		"focus_offset": Vector3(0.0, 2.0, -2.5),
		"drop_pitch_torque": 9.0,
		"drop_down_speed": 2.4,
	},
	{
		"name": "Rowboat",
		"scene": preload("res://demo/rowboat.tscn"),
		"orbit_distance": 6.5,
		"focus_offset": Vector3(0.0, 0.55, -0.5),
		"drop_pitch_torque": 3.5,
		"drop_down_speed": 1.6,
	},
	{
		"name": "SimpleBoat",
		"scene": preload("res://examples/simple_boat.tscn"),
		"orbit_distance": 6.0,
		"focus_offset": Vector3(0.0, 0.45, -0.4),
		"drop_pitch_torque": 3.5,
		"drop_down_speed": 1.6,
	},
]

const CAMERA_PRESETS := [
	{"name": "1: Bow 3/4", "yaw": 0.62, "pitch": -0.26, "dist_scale": 1.0, "focus_z_bias": -1.5, "free": false},
	{"name": "2: Side", "yaw": 1.52, "pitch": -0.14, "dist_scale": 1.05, "focus_z_bias": 0.0, "free": false},
	{"name": "3: Deck", "yaw": 0.42, "pitch": -0.58, "dist_scale": 0.72, "focus_z_bias": -0.6, "free": false},
	{"name": "4: Wide", "yaw": 2.45, "pitch": -0.32, "dist_scale": 1.55, "focus_z_bias": 0.5, "free": false},
	{"name": "5: Free", "yaw": 0.62, "pitch": -0.26, "dist_scale": 1.0, "focus_z_bias": 0.0, "free": true},
]

const SEA_PRESETS := [
	{"name": "Calm", "wind": 4.0},
	{"name": "Mod", "wind": 10.0},
	{"name": "Rough", "wind": 15.0},
	{"name": "Storm", "wind": 20.0},
]

const DEBUG_MODES := [
	{
		"name": "Shaded",
		"ocean": 0,
		"deck": 0,
		"fluid": 0,
		"legend": "Set Foam and Fine Spray to 0 to inspect the water sheets alone.",
	},
	{
		"name": "All Sim X-Ray",
		"ocean": 16,
		"deck": 1,
		"fluid": 1,
		"legend": "Ocean: wave height | Deck: SWE depth+grid | 3D MPM: cyan=sheet, orange=spray, white=mist.",
	},
	{
		"name": "Deck Topo",
		"ocean": 0,
		"deck": 3,
		"fluid": 0,
		"legend": "Baked 128x256 hull topography: green=bed B(x,z), red/yellow=rim mask(0.5..0.66), blue=outside.",
	},
	{
		"name": "Deck Depth",
		"ocean": 0,
		"deck": 1,
		"fluid": 0,
		"legend": "2.5D Deck SWE water depth h (blue->cyan->yellow, 10 cm iso-lines + cell grid).",
	},
	{
		"name": "Deck Velocity",
		"ocean": 0,
		"deck": 2,
		"fluid": 0,
		"legend": "2.5D Deck SWE flow velocity (hue=direction, brightness=speed, stripes move with flow).",
	},
	{
		"name": "3D Raw Splat",
		"ocean": 0,
		"deck": 0,
		"fluid": 4,
		"legend": "3D MPM raw unsmoothed anisotropic ellipsoids (cyan=sheet, orange=airborne spray).",
	},
	{
		"name": "3D Normals",
		"ocean": 0,
		"deck": 0,
		"fluid": 2,
		"legend": "World-space normals fitted to the nearest water sheet.",
	},
	{
		"name": "3D Depth",
		"ocean": 0,
		"deck": 0,
		"fluid": 3,
		"legend": "3D Fluid linear camera depth (teal=near, blue=far, white=0.5 m contour stripes).",
	},
	{
		"name": "Ocean Wave",
		"ocean": 16,
		"deck": 0,
		"fluid": 0,
		"legend": "Ocean interactive wake/bow-wave height field (GREOceanInteraction).",
	},
	{
		"name": "Ocean Slope",
		"ocean": 17,
		"deck": 0,
		"fluid": 0,
		"legend": "Ocean interactive wave surface slopes (GREOceanInteraction).",
	},
	{
		"name": "3D Rear Sheet",
		"ocean": 0,
		"deck": 0,
		"fluid": 5,
		"legend": "Rear sheet only. Cyan shows thickness and orange shows spray.",
	},
	{
		"name": "3D Overlap",
		"ocean": 0,
		"deck": 0,
		"fluid": 6,
		"legend": "Cyan = one layer. Gold = two layers in front of opaque geometry.",
	},
	{"name": "Foam Weight", "ocean": 11, "legend": "Final foam weight after opacity."},
	{"name": "Wake Foam", "ocean": 18, "legend": "Combined interaction foam before detail."},
	{"name": "Whitecaps (1km)", "ocean": 19, "legend": "1 km world-space far whitecap clipmap + horizon fallback."},
	{"name": "Stage A Front", "ocean": 20, "legend": "Active breaking crests and bow rollers (Stage A)."},
	{"name": "Stage B Residue", "ocean": 21, "legend": "Exposed residual foam after subtracting Stage A."},
	{"name": "Wake Sources", "ocean": 22, "legend": "New near-window foam sources this tick at 12x."},
	{"name": "Wet Flow", "ocean": 28, "legend": "Residual X/Z flow velocity in red/green. Brightness shows speed."},
	{"name": "Wake Curl", "ocean": 29, "legend": "Opposing rotations in orange and blue. Full intensity at 1/s."},
	{"name": "Stage A Mask", "ocean": 27, "legend": "Resolved Stage A thick breaking mask (drives micro-normal & SSS)."},
	{"name": "Target Area", "ocean": 23, "legend": "Combined coverage including the intensity control."},
	{"name": "Filtered Area", "ocean": 24, "legend": "Area after dual-phase detail filtering, before opacity."},
	{"name": "Compression", "ocean": 26, "legend": "Combined macro wave compression (1 - J): red crests, green troughs."},
	{"name": "Orbital Flow", "ocean": 25, "legend": "FFT velocity at rest coordinates. R/G show X/Z from -2 to 2 m/s. Blue shows speed."},
]

@export var initial_wind_speed := 15.0
@export var initial_wind_direction := 180.0
@export var initial_cruise_speed := 5.5
@export var move_speed := 14.0
@export var boost_multiplier := 3.5
@export var mouse_sensitivity := 0.003

@onready var sky_system : GRESkySystem = $SkySystem
@onready var water : GREOceanSystem = $Water
@onready var wind_system : GREWindSystem = $WindSystem
@onready var camera : Camera3D = $Camera3D
@onready var ocean_debug_panel : OceanDebugPanel = $OceanDebugPanel
@onready var ship_anchor : Node3D = $ShipAnchor

var _ship : RigidBody3D
var _buoyant : GREBuoyantBody
var _ship_index := 0
var _camera_preset_index := 0
var _debug_mode_index := 0
var _free_camera := false

var _orbit_yaw := 0.62
var _orbit_pitch := -0.26
var _orbit_distance := 16.5
var _orbit_focus_z_bias := -1.5
var _smoothed_focus := Vector3.ZERO
var _mouse_look := false
var _free_yaw := 0.0
var _free_pitch := 0.0

var _auto_cruise := true
var _heading_target := 0.0
var _target_speed := 5.5
var _saved_time_scale := 1.0
var _is_paused := false
var _last_real_msec := 0

var _ui_layer : CanvasLayer
var _panel : PanelContainer
var _telemetry_label : Label
var _wind_slider : HSlider
var _wind_value_label : Label
var _speed_slider : HSlider
var _speed_value_label : Label
var _deck_slider : HSlider
var _deck_value_label : Label
var _drain_slider : HSlider
var _drain_value_label : Label
var _spray_slider : HSlider
var _spray_value_label : Label
var _cruise_check : CheckBox
var _interaction_check : CheckBox
var _pause_button : Button
var _debug_legend_label : Label
var _camera_buttons : Array[Button] = []
var _ship_buttons : Array[Button] = []
var _time_buttons : Array[Button] = []
var _debug_buttons : Array[Button] = []
var _foam_checks : Array[CheckBox] = []
var _probe_check : CheckBox


func _ready() -> void:
	if Engine.is_editor_hint():
		return
	process_mode = Node.PROCESS_MODE_ALWAYS
	_last_real_msec = Time.get_ticks_msec()
	_target_speed = initial_cruise_speed

	# Keep simulation nodes pausable while this controller + UI stay live for frame inspection.
	sky_system.process_mode = Node.PROCESS_MODE_PAUSABLE
	# The ocean still projects frozen particles for the orbit camera.
	water.process_mode = Node.PROCESS_MODE_ALWAYS
	wind_system.process_mode = Node.PROCESS_MODE_PAUSABLE
	ship_anchor.process_mode = Node.PROCESS_MODE_PAUSABLE

	wind_system.wind_speed = initial_wind_speed
	wind_system.wind_direction = initial_wind_direction
	water.wind_source_path = water.get_path_to(wind_system)
	water.sky_source_path = water.get_path_to(sky_system)
	ocean_debug_panel.setup(water, wind_system, sky_system)
	ocean_debug_panel.visible = false

	_build_ui()
	_apply_debug_mode(0)
	_spawn_ship(0)
	_apply_camera_preset(0)
	camera.current = true
	Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)


func _exit_tree() -> void:
	Engine.time_scale = 1.0
	if get_tree() != null:
		get_tree().paused = false


func _process(_delta : float) -> void:
	if Engine.is_editor_hint():
		return
	var now_msec := Time.get_ticks_msec()
	var real_delta := clampf(float(now_msec - _last_real_msec) * 0.001, 0.0, 0.1)
	_last_real_msec = now_msec

	if _free_camera:
		_update_free_camera(real_delta)
	else:
		_update_orbit_camera(real_delta)
	_update_telemetry()


func _physics_process(delta : float) -> void:
	if Engine.is_editor_hint() or _is_paused or not is_instance_valid(_ship):
		return
	if not _auto_cruise:
		return
	# Drive the ship along -Z (head seas at 0 degrees, following seas at 180)
	# without clamping pitch or roll so slamming and overtopping behave physically.
	var ship_basis := _ship.global_transform.basis
	var forward_horiz := Vector3(-ship_basis.z.x, 0.0, -ship_basis.z.z)
	if forward_horiz.length_squared() < 0.001:
		forward_horiz = Vector3(0.0, 0.0, -1.0)
	else:
		forward_horiz = forward_horiz.normalized()

	var horiz_vel := Vector3(_ship.linear_velocity.x, 0.0, _ship.linear_velocity.z)
	var forward_speed := horiz_vel.dot(forward_horiz)
	var accel := clampf((_target_speed - forward_speed) * 2.2, -4.0, 5.0)
	_ship.apply_central_force(forward_horiz * (accel * _ship.mass))

	# Gentle heading-hold torque toward -Z so the ship keeps meeting waves straight on.
	var desired_heading := Vector3.FORWARD.rotated(Vector3.UP, _heading_target)
	var yaw_error := forward_horiz.signed_angle_to(desired_heading, Vector3.UP)
	var yaw_rate := _ship.angular_velocity.y
	var yaw_accel := clampf(yaw_error * 2.0 - yaw_rate * 1.4, -1.8, 1.8)
	var inertia_y := _ship.inertia.y if _ship.inertia.y > 0.1 else _ship.mass * 12.0
	_ship.apply_torque(Vector3(0.0, yaw_accel * inertia_y, 0.0))

	# Keep ship near world origin for clean debugging if it travels far.
	if _ship.global_position.length() > 600.0:
		var offset := Vector3(_ship.global_position.x, 0.0, _ship.global_position.z)
		_ship.global_position -= offset
		_smoothed_focus -= offset
		camera.global_position -= offset
	var _unused_delta := delta


func _unhandled_input(event : InputEvent) -> void:
	if Engine.is_editor_hint():
		return
	if event.is_action_pressed(&"toggle_debug_ui"):
		ocean_debug_panel.toggle_panel_visible()
		return
	if event.is_action_pressed(&"toggle_fullscreen"):
		var mode := DisplayServer.window_get_mode()
		DisplayServer.window_set_mode(
			DisplayServer.WINDOW_MODE_FULLSCREEN if mode == DisplayServer.WINDOW_MODE_WINDOWED
			else DisplayServer.WINDOW_MODE_WINDOWED
		)
		return
	if event.is_action_pressed(&"ui_cancel"):
		_mouse_look = false
		Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)
		return

	if event is InputEventKey:
		var key_event : InputEventKey = event
		if key_event.pressed and not key_event.echo:
			match key_event.keycode:
				KEY_F1:
					_panel.visible = not _panel.visible
				KEY_F2:
					_apply_debug_mode((_debug_mode_index + 1) % DEBUG_MODES.size())
				KEY_SPACE:
					_set_paused(not _is_paused)
				KEY_B:
					_trigger_bow_drop()
				KEY_R:
					_reset_ship()
				KEY_1:
					_apply_camera_preset(0)
				KEY_2:
					_apply_camera_preset(1)
				KEY_3:
					_apply_camera_preset(2)
				KEY_4:
					_apply_camera_preset(3)
				KEY_5:
					_apply_camera_preset(4)

	if event is InputEventMouseButton:
		var mb : InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_RIGHT:
			if ocean_debug_panel.visible and ocean_debug_panel.is_interacting():
				return
			_mouse_look = mb.pressed
			Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED if _mouse_look else Input.MOUSE_MODE_VISIBLE)
		elif mb.pressed and not _free_camera:
			if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
				_orbit_distance = maxf(2.5, _orbit_distance * 0.88)
			elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
				_orbit_distance = minf(80.0, _orbit_distance * 1.14)

	if event is InputEventMouseMotion and _mouse_look:
		var mm : InputEventMouseMotion = event
		if _free_camera:
			_free_yaw -= mm.relative.x * mouse_sensitivity
			_free_pitch = clampf(_free_pitch - mm.relative.y * mouse_sensitivity, -1.45, 1.35)
			camera.rotation = Vector3(_free_pitch, _free_yaw, 0.0)
		else:
			_orbit_yaw -= mm.relative.x * mouse_sensitivity
			_orbit_pitch = clampf(_orbit_pitch - mm.relative.y * mouse_sensitivity, -1.35, 0.35)


func _spawn_ship(index : int) -> void:
	_ship_index = clampi(index, 0, SHIP_PRESETS.size() - 1)
	if is_instance_valid(_ship):
		_ship.queue_free()
		_ship = null
		_buoyant = null

	var preset : Dictionary = SHIP_PRESETS[_ship_index]
	var scene : PackedScene = preset["scene"]
	var instance := scene.instantiate()
	ship_anchor.add_child(instance)
	if instance is RigidBody3D:
		_ship = instance
		if &"player_controlled" in _ship:
			_ship.set(&"player_controlled", false)
		_ship.global_transform = Transform3D(Basis.IDENTITY, Vector3(0.0, 0.5, 0.0))
		_buoyant = _find_buoyant_body(_ship)
		if _buoyant != null:
			_buoyant.debug_enabled = _probe_check.button_pressed
		# Hide floating combat/health UI if present on dev boat template.
		var hitboxes := _ship.get_node_or_null("Hitboxes")
		if hitboxes != null and &"debug_ui_enabled" in hitboxes:
			hitboxes.set(&"debug_ui_enabled", false)
		_smoothed_focus = _compute_target_focus()
	_refresh_ship_buttons()
	_apply_camera_preset(_camera_preset_index)


func _find_buoyant_body(root : Node) -> GREBuoyantBody:
	if root is GREBuoyantBody:
		return root
	for child in root.get_children():
		var found := _find_buoyant_body(child)
		if found != null:
			return found
	return null


func _reset_ship() -> void:
	if not is_instance_valid(_ship):
		return
	_ship.linear_velocity = Vector3.ZERO
	_ship.angular_velocity = Vector3.ZERO
	_ship.global_transform = Transform3D(Basis.IDENTITY, Vector3(0.0, 0.5, 0.0))
	_smoothed_focus = _compute_target_focus()


func _trigger_bow_drop() -> void:
	if not is_instance_valid(_ship):
		return
	var preset : Dictionary = SHIP_PRESETS[_ship_index]
	var down_speed : float = preset["drop_down_speed"]
	var pitch_rate : float = preset["drop_pitch_torque"] * 0.06
	# Plunge the bow downward while giving forward speed to reproduce a clean bow slam.
	var ship_basis := _ship.global_transform.basis
	var forward_dir := (-ship_basis.z).normalized()
	_ship.linear_velocity = forward_dir * maxf(_target_speed, 5.5) + Vector3(0.0, -down_speed, 0.0)
	_ship.angular_velocity += ship_basis.x * (-pitch_rate)


func _compute_target_focus() -> Vector3:
	if not is_instance_valid(_ship):
		return Vector3.ZERO
	var preset : Dictionary = SHIP_PRESETS[_ship_index]
	var local_offset : Vector3 = preset["focus_offset"] + Vector3(0.0, 0.0, _orbit_focus_z_bias)
	var ship_basis := _ship.global_transform.basis
	var yaw_basis := Basis(Vector3.UP, atan2(-ship_basis.z.x, -ship_basis.z.z) + PI)
	var pos := _ship.global_position
	return Vector3(pos.x, pos.y * 0.35 + water.water_level * 0.65, pos.z) + yaw_basis * local_offset


func _apply_camera_preset(index : int) -> void:
	_camera_preset_index = clampi(index, 0, CAMERA_PRESETS.size() - 1)
	var cam_preset : Dictionary = CAMERA_PRESETS[_camera_preset_index]
	var ship_preset : Dictionary = SHIP_PRESETS[_ship_index]
	_free_camera = cam_preset["free"]
	if _free_camera:
		_free_yaw = camera.rotation.y
		_free_pitch = camera.rotation.x
	else:
		_orbit_yaw = cam_preset["yaw"]
		_orbit_pitch = cam_preset["pitch"]
		_orbit_distance = float(ship_preset["orbit_distance"]) * float(cam_preset["dist_scale"])
		_orbit_focus_z_bias = float(cam_preset["focus_z_bias"])
		_smoothed_focus = _compute_target_focus()
		_update_orbit_camera(1.0)
	_refresh_camera_buttons()


func _update_orbit_camera(real_delta : float) -> void:
	if not is_instance_valid(_ship):
		return
	var target_focus := _compute_target_focus()
	var smooth := 1.0 - exp(-8.0 * real_delta)
	_smoothed_focus = _smoothed_focus.lerp(target_focus, smooth)

	var ship_basis := _ship.global_transform.basis
	var ship_yaw := atan2(-ship_basis.z.x, -ship_basis.z.z)
	var world_yaw := ship_yaw + _orbit_yaw
	var cos_pitch := cos(_orbit_pitch)
	var offset := Vector3(
		sin(world_yaw) * cos_pitch,
		-sin(_orbit_pitch),
		cos(world_yaw) * cos_pitch
	) * _orbit_distance
	camera.global_position = _smoothed_focus + offset
	camera.look_at(_smoothed_focus, Vector3.UP)


func _update_free_camera(real_delta : float) -> void:
	var direction := Vector3.ZERO
	var cam_basis := camera.global_transform.basis
	if Input.is_action_pressed(&"camera_move_forward") or Input.is_key_pressed(KEY_W):
		direction -= cam_basis.z
	if Input.is_action_pressed(&"camera_move_back") or Input.is_key_pressed(KEY_S):
		direction += cam_basis.z
	if Input.is_action_pressed(&"camera_move_left") or Input.is_key_pressed(KEY_A):
		direction -= cam_basis.x
	if Input.is_action_pressed(&"camera_move_right") or Input.is_key_pressed(KEY_D):
		direction += cam_basis.x
	if Input.is_action_pressed(&"camera_move_up") or Input.is_key_pressed(KEY_E):
		direction += Vector3.UP
	if Input.is_action_pressed(&"camera_move_down") or Input.is_key_pressed(KEY_Q):
		direction -= Vector3.UP
	if direction.length_squared() <= 0.0001:
		return
	var boost := boost_multiplier if (Input.is_action_pressed(&"camera_boost") or Input.is_key_pressed(KEY_SHIFT)) else 1.0
	camera.global_position += direction.normalized() * move_speed * boost * real_delta


func _set_paused(paused : bool) -> void:
	_is_paused = paused
	get_tree().paused = _is_paused
	if _pause_button != null:
		_pause_button.text = "Resume (Space)" if _is_paused else "Pause (Space)"


func _set_time_scale(scale_value : float) -> void:
	_saved_time_scale = scale_value
	Engine.time_scale = scale_value
	if _is_paused:
		_set_paused(false)
	_refresh_time_buttons()


func _update_telemetry() -> void:
	if _telemetry_label == null:
		return
	var fps := Engine.get_frames_per_second()
	if not is_instance_valid(_ship):
		_telemetry_label.text = "FPS: %d" % fps
		return
	var vel := _ship.linear_velocity
	var horiz_speed := Vector2(vel.x, vel.z).length()
	var pitch_deg := rad_to_deg(_ship.rotation.x)
	var roll_deg := rad_to_deg(_ship.rotation.z)
	_telemetry_label.text = (
		"FPS: %d | Speed: %.1f m/s | Vy: %+.1f m/s\n"
		+ "Pitch: %+.1f deg | Roll: %+.1f deg"
	) % [fps, horiz_speed, vel.y, pitch_deg, roll_deg]


func _build_ui() -> void:
	_ui_layer = CanvasLayer.new()
	_ui_layer.layer = 40
	_ui_layer.process_mode = Node.PROCESS_MODE_ALWAYS
	add_child(_ui_layer)

	_panel = PanelContainer.new()
	_panel.position = Vector2(10.0, 10.0)
	_panel.anchor_bottom = 1.0
	_panel.offset_bottom = -10.0
	_panel.custom_minimum_size.x = 410.0
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.06, 0.08, 0.11, 0.82)
	style.border_color = Color(0.28, 0.36, 0.46, 0.7)
	style.set_border_width_all(1)
	style.set_corner_radius_all(6)
	style.set_content_margin_all(7)
	_panel.add_theme_stylebox_override("panel", style)
	_ui_layer.add_child(_panel)

	var root_box := VBoxContainer.new()
	root_box.add_theme_constant_override("separation", 2)
	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_panel.add_child(scroll)
	root_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(root_box)

	var title := Label.new()
	title.text = "Ship-Water Debug (F1: UI | F2: Debug View | RMB: Orbit)"
	title.add_theme_font_size_override("font_size", 13)
	root_box.add_child(title)

	_telemetry_label = Label.new()
	_telemetry_label.add_theme_font_size_override("font_size", 12)
	_telemetry_label.modulate = Color(0.78, 0.9, 1.0)
	root_box.add_child(_telemetry_label)

	root_box.add_child(HSeparator.new())

	# Ship selector
	var ship_row := HBoxContainer.new()
	root_box.add_child(ship_row)
	for i in SHIP_PRESETS.size():
		var btn := Button.new()
		btn.text = SHIP_PRESETS[i]["name"]
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var idx := i
		btn.pressed.connect(func() -> void: _spawn_ship(idx))
		ship_row.add_child(btn)
		_ship_buttons.append(btn)

	# Camera presets
	var cam_row := HBoxContainer.new()
	root_box.add_child(cam_row)
	for i in CAMERA_PRESETS.size():
		var btn := Button.new()
		btn.text = CAMERA_PRESETS[i]["name"]
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		btn.add_theme_font_size_override("font_size", 11)
		var idx := i
		btn.pressed.connect(func() -> void: _apply_camera_preset(idx))
		cam_row.add_child(btn)
		_camera_buttons.append(btn)

	# Time controls
	var time_row := HBoxContainer.new()
	root_box.add_child(time_row)
	_pause_button = Button.new()
	_pause_button.text = "Pause (Space)"
	_pause_button.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_pause_button.pressed.connect(func() -> void: _set_paused(not _is_paused))
	time_row.add_child(_pause_button)

	for scale_val in [0.2, 0.5, 1.0]:
		var tbtn := Button.new()
		tbtn.text = "%.1fx" % scale_val
		var sv : float = scale_val
		tbtn.pressed.connect(func() -> void: _set_time_scale(sv))
		time_row.add_child(tbtn)
		_time_buttons.append(tbtn)

	# Ship actions
	var action_row := HBoxContainer.new()
	root_box.add_child(action_row)
	var drop_btn := Button.new()
	drop_btn.text = "Bow Drop (B)"
	drop_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	drop_btn.pressed.connect(_trigger_bow_drop)
	action_row.add_child(drop_btn)

	var reset_btn := Button.new()
	reset_btn.text = "Reset Ship (R)"
	reset_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	reset_btn.pressed.connect(_reset_ship)
	action_row.add_child(reset_btn)

	root_box.add_child(HSeparator.new())

	# Sea state presets + wind slider
	var sea_row := HBoxContainer.new()
	root_box.add_child(sea_row)
	for preset in SEA_PRESETS:
		var sbtn := Button.new()
		sbtn.text = preset["name"]
		sbtn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var w : float = preset["wind"]
		sbtn.pressed.connect(func() -> void:
			_wind_slider.value = w
		)
		sea_row.add_child(sbtn)

	var wind_widgets := _add_slider(root_box, "Wind Speed", 0.0, 24.0, 0.5, initial_wind_speed, "m/s")
	_wind_slider = wind_widgets[0]
	_wind_value_label = wind_widgets[1]
	_wind_slider.value_changed.connect(func(v : float) -> void:
		wind_system.wind_speed = v
		_wind_value_label.text = "%.1f m/s" % v
	)

	_cruise_check = CheckBox.new()
	_cruise_check.text = "Auto Cruise"
	_cruise_check.button_pressed = _auto_cruise
	_cruise_check.toggled.connect(func(on : bool) -> void: _auto_cruise = on)
	root_box.add_child(_cruise_check)

	var speed_widgets := _add_slider(root_box, "Cruise Speed", 0.0, 12.0, 0.5, _target_speed, "m/s")
	_speed_slider = speed_widgets[0]
	_speed_value_label = speed_widgets[1]
	_speed_slider.value_changed.connect(func(v : float) -> void:
		_target_speed = v
		_speed_value_label.text = "%.1f m/s" % v
	)

	root_box.add_child(HSeparator.new())

	# Layer isolation controls
	_interaction_check = CheckBox.new()
	_interaction_check.text = "Ocean Wake / Interaction (512)"
	_interaction_check.button_pressed = water.interaction_map_size > 0
	_interaction_check.toggled.connect(func(on : bool) -> void:
		water.interaction_map_size = 512 if on else 0
	)
	root_box.add_child(_interaction_check)

	var foam_widgets := _add_slider(root_box, "Foam", 0.0, 4.0, 0.05, water.foam_intensity, "")
	var foam_slider : HSlider = foam_widgets[0]
	var foam_value : Label = foam_widgets[1]
	foam_slider.value_changed.connect(func(v : float) -> void:
		water.foam_intensity = v
		foam_value.text = "%.2f" % v
	)

	var deck_widgets := _add_slider(root_box, "Deck Water", 0.0, 2.5, 0.05, water.deck_water_intensity, "")
	_deck_slider = deck_widgets[0]
	_deck_value_label = deck_widgets[1]
	_deck_slider.value_changed.connect(func(v : float) -> void:
		water.deck_water_intensity = v
		_deck_value_label.text = "%.2f" % v
	)

	var drain_widgets := _add_slider(root_box, "Deck Drain Life", 0.0, 20.0, 0.5, water.deck_water_lifetime, "s")
	_drain_slider = drain_widgets[0]
	_drain_value_label = drain_widgets[1]
	_drain_slider.value_changed.connect(func(v : float) -> void:
		water.deck_water_lifetime = v
		_drain_value_label.text = "%.1f s" % v
	)

	var spray_widgets := _add_slider(root_box, "3D Splash / Sheet", 0.0, 2.5, 0.05, water.spray_sheet_intensity, "")
	_spray_slider = spray_widgets[0]
	_spray_value_label = spray_widgets[1]
	_spray_slider.value_changed.connect(func(v : float) -> void:
		water.spray_sheet_intensity = v
		_spray_value_label.text = "%.2f" % v
	)

	root_box.add_child(HSeparator.new())

	var fine_widgets := _add_slider(root_box, "Fine Spray", 0.0, 4.0, 0.05, water.fine_spray_intensity, "")
	var fine_slider : HSlider = fine_widgets[0]
	var fine_label : Label = fine_widgets[1]
	fine_slider.value_changed.connect(func(v : float) -> void:
		water.fine_spray_intensity = v
		fine_label.text = "%.2f" % v
	)

	# Underlying simulation debug render selector
	var dbg_header := Label.new()
	dbg_header.text = "Debug Render (F2 cycle)"
	dbg_header.add_theme_font_size_override("font_size", 12)
	dbg_header.modulate = Color(1.0, 0.88, 0.55)
	root_box.add_child(dbg_header)

	var dbg_grid := GridContainer.new()
	dbg_grid.columns = 4
	dbg_grid.add_theme_constant_override("h_separation", 4)
	dbg_grid.add_theme_constant_override("v_separation", 4)
	root_box.add_child(dbg_grid)
	for i in DEBUG_MODES.size():
		var dbtn := Button.new()
		dbtn.text = DEBUG_MODES[i]["name"]
		dbtn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		dbtn.add_theme_font_size_override("font_size", 11)
		var mode_idx := i
		dbtn.pressed.connect(func() -> void: _apply_debug_mode(mode_idx))
		dbg_grid.add_child(dbtn)
		_debug_buttons.append(dbtn)

	_debug_legend_label = Label.new()
	_debug_legend_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_debug_legend_label.add_theme_font_size_override("font_size", 11)
	_debug_legend_label.modulate = Color(0.84, 0.88, 0.94)
	root_box.add_child(_debug_legend_label)

	var sources := Label.new()
	sources.text = "Foam sources · wake changes clear the trail"
	sources.add_theme_font_size_override("font_size", 12)
	root_box.add_child(sources)
	var checks := GridContainer.new()
	checks.columns = 3
	root_box.add_child(checks)
	for caption in ["Whitecaps", "Entry", "Separation", "Wake crests", "Deposits", "Wet transport"]:
		var check := CheckBox.new()
		check.text = caption
		check.add_theme_font_size_override("font_size", 12)
		check.button_pressed = true
		check.toggled.connect(_apply_foam_sources)
		checks.add_child(check)
		_foam_checks.append(check)
	_probe_check = CheckBox.new()
	_probe_check.text = "Probes"
	_probe_check.add_theme_font_size_override("font_size", 12)
	_probe_check.toggled.connect(func(on : bool) -> void:
		if is_instance_valid(_buoyant):
			_buoyant.debug_enabled = on
	)
	checks.add_child(_probe_check)

	_refresh_time_buttons()


func _apply_foam_sources(_pressed : bool) -> void:
	water.set_foam_debug_sources(_foam_checks[0].button_pressed, _foam_checks[1].button_pressed,
		_foam_checks[2].button_pressed, _foam_checks[3].button_pressed, _foam_checks[4].button_pressed, true, _foam_checks[5].button_pressed)


func _add_slider(parent : VBoxContainer, label_text : String, min_v : float, max_v : float, step_v : float, init_v : float, unit : String) -> Array:
	var header := HBoxContainer.new()
	parent.add_child(header)
	var lbl := Label.new()
	lbl.text = label_text
	lbl.custom_minimum_size.x = 118.0
	lbl.add_theme_font_size_override("font_size", 12)
	header.add_child(lbl)

	var val_lbl := Label.new()
	val_lbl.text = ("%.1f %s" % [init_v, unit]) if unit != "" else ("%.2f" % init_v)
	val_lbl.add_theme_font_size_override("font_size", 12)
	val_lbl.custom_minimum_size.x = 58.0
	val_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT

	var slider := HSlider.new()
	slider.min_value = min_v
	slider.max_value = max_v
	slider.step = step_v
	slider.value = init_v
	slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	slider.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	header.add_child(slider)
	header.add_child(val_lbl)
	return [slider, val_lbl]


func _refresh_camera_buttons() -> void:
	for i in _camera_buttons.size():
		_camera_buttons[i].modulate = Color(0.55, 0.88, 1.0) if i == _camera_preset_index else Color.WHITE


func _refresh_ship_buttons() -> void:
	for i in _ship_buttons.size():
		_ship_buttons[i].modulate = Color(0.55, 0.88, 1.0) if i == _ship_index else Color.WHITE


func _apply_debug_mode(index : int) -> void:
	_debug_mode_index = clampi(index, 0, DEBUG_MODES.size() - 1)
	var mode : Dictionary = DEBUG_MODES[_debug_mode_index]
	var ocean_view : int = mode["ocean"]
	var deck_view : int = mode.get("deck", 0)
	var fluid_view : int = mode.get("fluid", 0)
	water.get_water_material().set_shader_parameter(&"water_debug_view", ocean_view)
	water.set_interaction_debug_view(deck_view, fluid_view)
	if _debug_legend_label != null:
		_debug_legend_label.text = mode["legend"]
	for i in _debug_buttons.size():
		_debug_buttons[i].modulate = Color(1.0, 0.82, 0.35) if i == _debug_mode_index else Color.WHITE


func _refresh_time_buttons() -> void:
	var scales := [0.2, 0.5, 1.0]
	for i in _time_buttons.size():
		var active : bool = is_equal_approx(_saved_time_scale, scales[i]) and not _is_paused
		_time_buttons[i].modulate = Color(0.55, 0.88, 1.0) if active else Color.WHITE
