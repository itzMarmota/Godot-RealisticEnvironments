// Preserve hardware occlusion for continuous water, but never punch solid
// holes in mist and later transparencies with subpixel splash particles.
shader_type spatial;
render_mode cull_disabled, unshaded, depth_draw_always;

uniform sampler2D fluid_surface_map : filter_nearest, repeat_disable;
uniform int fluid_debug_mode = 0;

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	ivec2 size = textureSize(fluid_surface_map, 0) / 2;
	ivec2 pixel = min(ivec2(SCREEN_UV * vec2(size)), size - 1);
	vec4 tap = texelFetch(fluid_surface_map, pixel, 0);
	if (tap.w < 0.72 || fluid_debug_mode == 5) {
		tap = texelFetch(fluid_surface_map, pixel + ivec2(size.x, 0), 0);
	}
	if (tap.w < 0.72) discard;
	float z = tap.x / tap.w;
	vec4 clip = PROJECTION_MATRIX * vec4(0.0, 0.0, -z, 1.0);
	DEPTH = clamp(clip.z / clip.w, 0.0, 1.0);
	ALPHA = 0.0;
}
