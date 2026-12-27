extends SceneTree
## Closed, flat transport test. One pulse straddles the wrap seam. After the
## first physical tick run only the force and flux phases, without sources,
## decay or phase changes. Read unfiltered mass to catch clipping and loss.

const _N := 128
const _COUNT := _N * _N
const _DX := 0.25


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		push_error("Foam transport test needs Forward+.")
		quit(1)
		return
	var passed := true
	for fps : int in [30, 60, 120]:
		var sim := GREOceanInteraction.new()
		sim.init_gpu(_N, _DX)
		if sim.context.failed:
			quit(1)
			return
		# Two shoulders moving outwards with opposite shear.
		var input := PackedInt32Array()
		input.resize(5 * _COUNT)
		for z in range(-14, 15):
			for x in range(-4, 5):
				var i := posmod(z, _N) * _N + posmod(x, _N)
				var amount := roundi(420.0 * exp(-0.03 * z * z))
				input[2 * i] = amount
				input[3 * _COUNT + 2 * i] = roundi(4.0 * amount * tanh(0.8 * x))
				input[3 * _COUNT + 2 * i + 1] = roundi(6.0 * amount * exp(-0.23 * x * x))
		rd.buffer_update(sim.feedback_buffer.rid, 0, input.size() * 4, input.to_byte_array())
		sim.step(1.0 / fps, null, {}, 100.0, Vector3.ZERO)
		var initial := _measure(sim)
		var widest := initial.w
		var worst := 0.0
		for second in 10:
			for batch in 5:
				var cl := sim.context.compute_list_begin()
				for f in int(fps * 0.2):
					sim._transport(cl, 1.0 / fps)
				sim.context.compute_list_end()
				await process_frame
			var result := _measure(sim)
			if not result.is_finite() or result.x < 0.0:
				passed = false
				break
			widest = maxf(widest, result.w)
			for c in 3:
				worst = maxf(worst, absf(result[c] - initial[c]) / maxf(initial[c], 1e-8))
		print("fps=%d mass_error=%.8f lateral_rms=%.3f -> %.3f m" % [fps, worst, initial.w, widest])
		passed = passed and initial.x > 0.0 and worst < 0.005 and widest > initial.w + 0.15
	if not passed:
		push_error("Transport mass, positivity, finiteness or spreading check failed.")
	quit(0 if passed else 1)


func _measure(sim : GREOceanInteraction) -> Vector4:
	var bytes := sim.context.device.buffer_get_data(sim._foam_buffer.rid, sim._foam_read_half * _COUNT * 16, _COUNT * 16)
	if bytes.size() != _COUNT * 16:
		return -Vector4.ONE
	var sums := Vector4.ZERO
	for i in _COUNT:
		var q := Vector4(bytes.decode_float(i * 16), bytes.decode_float(i * 16 + 4),
			bytes.decode_float(i * 16 + 8), bytes.decode_float(i * 16 + 12))
		if not q.is_finite() or q[q.min_axis_index()] < 0.0:
			return -Vector4.ONE
		var x := mini(i % _N, _N - i % _N) * _DX
		sums += Vector4(q.x, q.z, q.w, q.x * x * x)
	sums.w = sqrt(sums.w / maxf(sums.x, 1e-8))
	return sums
