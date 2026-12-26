// Fine spray remains transparent and depth-tested against the hull, sea,
// decks and SSFR sheets. It never contributes depth to the liquid filter.
shader_type spatial;
render_mode cull_disabled, skip_vertex_transform, depth_draw_never;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_surface_optics.gdshaderinc"

uniform sampler2D spray_map : filter_nearest, repeat_disable;
uniform float spray_density = 1.0;
uniform int fluid_debug_mode = 0;

varying flat float density;
varying flat float mist;
varying flat vec4 haze;
varying flat float radius;
varying flat vec2 detail_offset;

void vertex() {
	int width = textureSize(spray_map, 0).x;
	ivec2 uv = ivec2((2 * INSTANCE_ID) % width, (2 * INSTANCE_ID) / width);
	vec4 source = texelFetch(spray_map, uv, 0);
	vec3 p = (VIEW_MATRIX * vec4(source.xyz, 1.0)).xyz;
	radius = abs(source.w);
	haze = vec4(0.0);
	detail_offset = fract(vec2(0.7548777, 0.5698403) * float(INSTANCE_ID));
	mist = source.w < 0.0 ? 1.0 : 0.0;
	density = 0.0;
	NORMAL = vec3(0.0, 0.0, 1.0);
	if (source.w == 0.0 || p.z > -0.10) {
		VERTEX = vec3(0.0, 0.0, 1.0);
	} else {
		vec4 motion = texelFetch(spray_map, uv + ivec2(1, 0), 0);
		vec3 v = mat3(VIEW_MATRIX) * motion.xyz;
		// Project velocity into the image plane, including off-axis perspective.
		vec2 lateral = v.xy - v.z * p.xy / p.z;
		float speed = length(lateral);
		vec2 along = speed > 0.001 ? lateral / speed : vec2(0.0, 1.0);
		vec2 across = vec2(along.y, -along.x);
		float pixel = -2.0 * p.z / max(VIEWPORT_SIZE.y * abs(PROJECTION_MATRIX[1][1]), 1.0);
		if (aerial_perspective_enabled) {
			haze = aerial_perspective_fog(source.xyz);
		}
		float half_width = max(radius, pixel * 1.08);
		float stretch = mix(min(speed * 0.0025, radius * 2.4), radius * 0.48, mist);
		vec2 corner = UV * 2.0 - 1.0;
		p.xy += across * (corner.x * half_width) + along * (corner.y * (half_width + stretch));
		VERTEX = p;
		// Conserve projected coverage when antialiasing subpixel drops.
		float area = radius * (radius + stretch) / (half_width * (half_width + stretch));
		density = motion.w * spray_density * area * smoothstep(0.12, 0.7, -p.z);
	}
}

void fragment() {
	vec2 d = UV * 2.0 - 1.0;
	float r2 = dot(d, d);
	if (r2 >= 1.0) discard;
	// A broader extinction profile for droplets, a soft tail for mist.
	float fleck = 1.0 - smoothstep(0.06, 1.0, r2);
	float profile = mix(1.25 * fleck, 0.046 * pow(1.0 - r2, 3.0), mist);
	if (mist > 0.5) {
		// Sample in parcel space so the density pattern expands and drifts
		// with the mist instead of sliding over it as the camera moves.
		float grain = texture(foam_detail, detail_offset + d * 0.08).r;
		profile *= 0.35 + 1.30 * grain;
		// Fade the intersecting volume against opaque hulls, spars and sails.
		float z = scene_view_depth(SCREEN_UV, INV_PROJECTION_MATRIX);
		if (z > 0.0) profile *= smoothstep(0.0, radius, z + VERTEX.z);
	}
	ALPHA = 1.0 - exp(-density * profile);
	ALBEDO = vec3(1.0);
	ROUGHNESS = 1.0;
	SPECULAR = 0.0;
	FOG = haze;
	if (fluid_debug_mode == 1) {
		ALBEDO = vec3(0.0);
		EMISSION = mix(vec3(1.0, 0.65, 0.14), vec3(1.0), mist) / max(scene_exposure, 1e-5);
		ALPHA = min(1.0, ALPHA * 3.0);
	}
}

void light() {
	// Broad forward scattering brightens suspended water against the sun.
	float forward = max(dot(-VIEW, LIGHT), 0.0);
	float phase = 0.66 + 2.4 * pow(forward, 8.0);
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * phase / PI;
}
