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
#include "res://addons/gre_ocean_system/shaders/spatial/foam_coverage.gdshaderinc"
void fragment() {
	vec2 p = mod(FRAGCOORD.xy, 256.0);
	// Two incommensurate offsets per index cover many tiles without aligning
	// the samples with the regular texel grid.
	vec2 rest = mod(mat2(vec2(0.383, 5.627), vec2(-2.711, 0.401)) * p, 100.0) - 50.0;
	float area = floor(FRAGCOORD.x / 256.0) / 20.0;
	float resolved = foam_area(rest, test_lod, area);
	COLOR = vec4(resolved, resolved * foam_opacity(area, 0.0), area, 1.0);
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
	var worst := 0.0
	var opacity_error := 0.0
	for wind in [Vector2.DOWN, Vector2(0.8, 0.6)]:
		mat.set_shader_parameter(&"wind_direction", wind)
		mat.set_shader_parameter(&"foam_phase", Vector3.ZERO if wind == Vector2.DOWN else Vector3(85.43, 0.71, 0.26))
		for level in 13:
			var lod := level * 0.5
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
				var expected := amount * lerpf(0.38, 1.0, smoothstep(0.0, 0.8, amount))
				opacity_error = maxf(opacity_error, absf(data.decode_half(at + 2) - expected))
				if (i == 0 or i == 20) and mean != amount:
					push_error("Foam endpoints changed or shader failed.")
					quit(1)
					return
				error = maxf(error, absf(mean - amount))
			worst = maxf(worst, error)
			print("Wind ", wind, " LOD ", lod, " max error ", error)
	print("Max area error ", worst, ", max mixing weight error ", opacity_error)
	if maxf(worst, opacity_error) > 0.02:
		push_error("Foam calibration outside tolerance.")
		quit(1)
		return
	quit()
