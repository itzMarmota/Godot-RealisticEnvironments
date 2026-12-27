extends SceneTree
## Run in Forward+ with --script res://demo/foam_coverage_test.gd.
## Each 256-pixel square samples 65,536 rest positions at a fixed input area.

const _SIDE := 256
const _SOURCE := """
shader_type canvas_item;
render_mode unshaded;
uniform sampler2D foam_detail : filter_linear_mipmap, repeat_enable;
uniform float foam_detail_tile_size = 3.0;
uniform float test_lod;
uniform float front_share;
uniform bool check_sources;
#include "res://addons/gre_ocean_system/shaders/spatial/foam_coverage.gdshaderinc"
void fragment() {
	vec2 p = mod(FRAGCOORD.xy, 256.0);
	// Two incommensurate offsets per index cover many tiles without aligning
	// the samples with the regular texel grid.
	vec2 rest = mod(mat2(vec2(0.383, 5.627), vec2(-2.711, 0.401)) * p, 100.0) - 50.0;
	float area = floor(FRAGCOORD.x / 256.0) / 20.0;
	vec2 requested = vec2(area, area * front_share);
	vec4 field = surface_foam(vec4(requested, 0.45, -0.23), vec2(0.0), vec2(0.0));
	vec2 masks = foam_area_flow(rest, test_lod, field.rg, field.ba);
	float weight = masks.x * foam_opacity(field.r, field.g);
	COLOR = vec4(masks.x, weight, masks.y, 1.0);
	if (check_sources) {
		vec4 combined = surface_foam(vec4(0.4, 0.2, 0.0, 0.0), vec2(0.5, 0.3), vec2(1.0));
		COLOR = vec4(combined.rg, combined.b, 1.0);
	}
}
"""

func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	if RenderingServer.get_rendering_device() == null:
		push_error("Coverage test needs Forward+.")
		quit(1)
		return
	var vp := SubViewport.new()
	vp.size = Vector2i(_SIDE * 21, _SIDE)
	vp.use_hdr_2d = true
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	root.add_child(vp)
	var mat := ShaderMaterial.new()
	mat.shader = Shader.new()
	mat.shader.code = _SOURCE
	mat.set_shader_parameter(&"foam_detail", preload("res://addons/gre_ocean_system/textures/foam_detail.png"))
	var rect := ColorRect.new()
	rect.size = vp.size
	rect.material = mat
	vp.add_child(rect)
	# Read total, active and the wake's share of the pattern flow.
	mat.set_shader_parameter(&"check_sources", true)
	for gain : Vector2 in [Vector2.ZERO, Vector2.RIGHT, Vector2.DOWN, Vector2.ONE, Vector2(0.5, 1.5), Vector2(4, 4)]:
		mat.set_shader_parameter(&"whitecap_intensity", gain.x)
		mat.set_shader_parameter(&"wake_foam_intensity", gain.y)
		await RenderingServer.frame_post_draw
		var output := vp.get_texture().get_image()
		if output == null or output.is_empty():
			push_error("Missing foam source comparison.")
			quit(1)
			return
		var pixel := output.get_pixel(0, 0)
		var a := minf(0.4 * gain.x, 1.0)
		var b := minf(0.5 * gain.y, 1.0)
		var total := a + b - a * b
		var active := 1.0 - (1.0 - 0.2 * gain.x) * (1.0 - minf(0.3 * gain.y, 1.0))
		var expected_mix := Vector3(total, active, b / maxf(total, 0.001))
		if Vector3(pixel.r, pixel.g, pixel.b).distance_to(expected_mix) > 0.002:
			push_error("Foam source isolation failed for %s." % gain)
			quit(1)
			return
	mat.set_shader_parameter(&"check_sources", false)
	mat.set_shader_parameter(&"whitecap_intensity", 1.0)
	mat.set_shader_parameter(&"wake_foam_intensity", 1.0)
	var worst := 0.0
	var opacity_error := 0.0
	for wind in [Vector2.DOWN, Vector2(0.8, 0.6)]:
		mat.set_shader_parameter(&"wind_direction", wind)
		mat.set_shader_parameter(&"foam_phase", Vector3.ZERO if wind == Vector2.DOWN else Vector3(85.43, 0.71, 0.26))
		for level in 39:
			var share := 0.5 * (level % 3)
			var lod := floorf(level / 3.0) * 0.5
			mat.set_shader_parameter(&"front_share", share)
			mat.set_shader_parameter(&"foam_flow_time", 0.37 + share)
			mat.set_shader_parameter(&"test_lod", lod)
			await RenderingServer.frame_post_draw
			var img := vp.get_texture().get_image()
			if img == null or img.get_size() != vp.size:
				push_error("Cannot read the test viewport.")
				quit(1)
				return
			img.convert(Image.FORMAT_RGBAH)
			var error := 0.0
			for i in 21:
				var tile := img.get_region(Rect2i(i * _SIDE, 0, _SIDE, _SIDE))
				tile.generate_mipmaps()
				var at := tile.get_mipmap_offset(tile.get_mipmap_count())
				var data := tile.get_data()
				var amount := float(i) / 20.0
				var mean := data.decode_half(at)
				if i == 10 and share == 1.0 and lod == 0.0:
					print("Target=0.5 with full front, measured=", mean)
				var front := amount * share
				var expected := amount * lerpf(0.38, 1.0, smoothstep(0.0, 0.8, maxf(amount, front * 1.45)))
				error = maxf(error, absf(data.decode_half(at + 4) - front))
				opacity_error = maxf(opacity_error, absf(data.decode_half(at + 2) - expected))
				if (i == 0 or i == 20) and mean != amount:
					push_error("Foam endpoints changed or shader failed.")
					quit(1)
					return
				error = maxf(error, absf(mean - amount))
			worst = maxf(worst, error)
			if wind == Vector2.DOWN and lod == 0.0 and share == 1.0:
				print("Equal total and front at LOD 0, maximum area error ", error)
	print("Max area error ", worst, ", max mixing weight error ", opacity_error)
	if maxf(worst, opacity_error) > 0.02:
		push_error("Foam calibration outside tolerance.")
		quit(1)
		return
	quit()
