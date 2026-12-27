extends SceneTree
## Exercise real FFT scheduling without rendering the scene. Read the final area mip
## once per second, outside profiling. See docs/foam-replay.md.

const _OCEAN := preload("res://addons/gre_ocean_system/ocean_system.tscn")


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		push_error("Whitecap test needs Forward+.")
		quit(1)
		return
	var ocean : GREOceanSystem = _OCEAN.instantiate()
	ocean.spectrum = ocean.spectrum.duplicate()
	ocean.simulation_map_size = 256
	var generator := GREWaveGenerator.new()
	generator.init_gpu(ocean.simulation_map_size, ocean.cascades.size())
	if generator.context.failed:
		ocean.free()
		quit(1)
		return
	ocean._wave_generator = generator
	var passed := true
	for wind : int in [0, 5, 10, 15]:
		ocean.spectrum.wind_speed = wind
		ocean.spectrum.swell_height = 0.0 if wind == 0 else 0.65
		var baseline := 0.0
		for fps : int in [60, 30, 120]:
			if wind == 0 and fps != 60:
				continue
			for i in ocean.cascades.size():
				ocean._cascade_states[i] = GREWaveCascadeState.new(Vector2i(1287, 995 + i), 120.0 + PI * i)
			ocean._update_spectrum_bands()
			var total := 0.0
			var seconds := 2 if wind == 0 else 60
			for f in (seconds + 6) * fps:
				ocean._time = float(f) / fps
				ocean._update_waves(1.0 / fps)
				if f % 12 == 0:
					await process_frame
				if f < 6 * fps or f % fps != 0:
					continue
				var clear := 1.0
				for i in ocean.cascades.size():
					var maps := generator.output_descriptors[generator.cascade_newest_output[i]]
					var data := rd.texture_get_data(maps[&'normal_map'].rid, i * GREWaveCascadeState.SLOT_COUNT)
					if data.size() < 8:
						push_error("FFT readback failed.")
						ocean.free()
						quit(1)
						return
					var area := data.decode_half(data.size() - 2)
					passed = passed and is_finite(area) and area >= 0.0 and area <= 1.0
					clear *= 1.0 - area
				total += 1.0 - clear
			var mean := total / seconds
			if fps == 60:
				baseline = mean
			print("wind=%d fps=%d mean_area=%.7f" % [wind, fps, mean])
			passed = passed and (mean == 0.0 if wind == 0 else absf(mean - baseline) <= maxf(0.0001, baseline * 0.10))
			if wind >= 10 and mean <= 0.0:
				passed = false
	# Both slots now get reused. After a transition to still water no stale area may leak.
	ocean.spectrum.blend_duration = 0.7
	for wind : int in [8, 0]:
		ocean.spectrum.wind_speed = wind
		ocean.spectrum.wind_direction = 165.0
		ocean.spectrum.swell_height = 0.0
		for f in 240:
			ocean._time += 1.0 / 60.0
			ocean._update_waves(1.0 / 60.0)
			if f % 16 == 0:
				await process_frame
		for i in ocean.cascades.size():
			var state := ocean._cascade_states[i]
			var maps := generator.output_descriptors[generator.cascade_newest_output[i]]
			var bytes := rd.texture_get_data(maps[&'normal_map'].rid, i * GREWaveCascadeState.SLOT_COUNT + state.active_slot)
			if bytes.size() < 8:
				passed = false
			elif wind == 0:
				passed = passed and bytes.decode_half(bytes.size() - 2) == 0.0
	ocean.free()
	if not passed:
		push_error("Whitecap coverage or timestep tolerance failed.")
	quit(0 if passed else 1)
