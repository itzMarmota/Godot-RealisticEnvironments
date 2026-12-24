shader_type spatial;
render_mode unshaded, depth_test_disabled, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
stencil_mode read, compare_not_equal, 128;
/*
 * The view from a camera under the water (GREOceanSystem shows it while the camera is below
 * the waves): a full-screen pass drawn before the water's surface. Everything the camera
 * sees lies behind water: the opaque scene is dimmed by the water between (beam
 * attenuation a + b) and the water adds its own light along the way. The surface itself,
 * drawn afterwards, shades its own path (water.gdshaderinc, seen from below).
 *
 * The water's light: the light at the surface (underwater_irradiance), dimmed with depth
 * by the downwelling attenuation K_d, scattered toward the camera. Its diffuse part makes
 * the deep water's radiance (water_subsurface_reflectance(): rrs looking down, brighter
 * looking up, where the path climbs toward the light); the sun's direct part scatters
 * once with the particles' forward lobe (the glow around the sun's refracted direction)
 * and is focused and spread by the waves above (caustic_focus()): the light shafts.
 */

#define MAX_CASCADES 8

// Set by GREOceanSystem with the water material's names and values.
uniform vec3 water_absorption = vec3(0.45, 0.07, 0.03);
uniform vec3 water_scattering = vec3(0.03, 0.035, 0.04);
uniform float water_scattering_anisotropy = 0.85;
uniform float normal_scale = 1.0;
uniform int fragment_cascade_limit = 4;
uniform float water_level = 0.0;
uniform float scene_exposure = 1.0;
uniform vec3 sky_sun_direction = vec3(0.0, 0.2, -1.0);
uniform float sky_sun_visibility = 1.0;
uniform vec3 sky_moon_direction = vec3(0.0, -1.0, 0.0);
uniform float sky_moon_visibility = 0.0;
uniform vec4 map_scales[MAX_CASCADES];
uniform vec4 spectrum_blend_states[MAX_CASCADES];
uniform int num_cascades = 0;
uniform sampler2DArray displacements_a : filter_linear_mipmap, repeat_enable;
uniform sampler2DArray displacements_b : filter_linear_mipmap, repeat_enable;
uniform sampler2DArray normals_a : hint_normal, filter_linear_mipmap, repeat_enable;
uniform sampler2DArray normals_b : hint_normal, filter_linear_mipmap, repeat_enable;
uniform vec4 wave_frame_blends[MAX_CASCADES];
uniform bool interaction_enabled = false;
uniform sampler2D interaction_map : filter_linear_mipmap, repeat_enable;
uniform vec4 interaction_window = vec4(0.0, 0.0, 1.0, 1.0);
// Irradiance on a level surface just above the water (scene units, unexposed): the sky
// source's light meter, or GREOceanSystem's stand-in without one.
uniform vec3 underwater_irradiance = vec3(3.14159);
// The rough sea's bubbles and stirred-up matter (1/m, GREOceanSystem.underwater_storm_churn).
uniform float underwater_churn = 0.0;
// Steps of the light-shaft march (GREOceanSystem.shader_quality; 0: no shafts).
uniform int underwater_shaft_steps = 6;

uniform sampler2D screen_texture : hint_screen_texture, filter_nearest, repeat_disable;
uniform sampler2D depth_texture : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D normal_roughness_texture : hint_normal_roughness_texture, filter_nearest, repeat_disable;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_common.gdshaderinc"

void vertex() {
	// A quad over the whole screen (QuadMesh of size 2), whatever the transform.
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	vec2 ndc = SCREEN_UV * 2.0 - 1.0;
	vec4 near_clip = INV_PROJECTION_MATRIX * vec4(ndc, 1.0, 1.0);
	vec3 near_view = near_clip.xyz / near_clip.w;
	vec3 near_world = (INV_VIEW_MATRIX * vec4(near_view, 1.0)).xyz;
	// Per-pixel split waterline: discard pixels whose near-plane entry lies above the wave surface.
	float surface_y = water_level + wave_surface_height(near_world.xz);
	if (near_world.y >= surface_y) {
		discard;
	}
	vec3 direction = normalize((INV_VIEW_MATRIX * vec4(normalize(near_view), 0.0)).xyz);
	float camera_depth = surface_y - near_world.y;
	bool use_sun = sky_sun_visibility > 0.0 && sky_sun_direction.y > 0.0;
	vec3 uw_light_dir = use_sun ? normalize(sky_sun_direction) : normalize(sky_moon_direction);
	float uw_light_vis = use_sun ? sky_sun_visibility : sky_moon_visibility;
	float pixel_angle = 2.0 / (abs(PROJECTION_MATRIX[1][1]) * VIEWPORT_SIZE.y);

	// The scene's distance; where nothing was drawn the water goes on.
	float depth = textureLod(depth_texture, SCREEN_UV, 0.0).r;
	float scene_distance = 1.0e6;
	vec3 scene = textureLod(screen_texture, SCREEN_UV, 0.0).rgb;
	if (depth > 0.0) {
		vec4 point_clip = INV_PROJECTION_MATRIX * vec4(ndc, depth, 1.0);
		vec3 point_view = point_clip.xyz / point_clip.w;
		scene_distance = length(point_view - near_view);
		// Downwelling depth dimming and caustics on submerged opaque geometry.
		vec3 hit_world = (INV_VIEW_MATRIX * vec4(point_view, 1.0)).xyz;
		float hit_surface_y = water_level + wave_surface_height(hit_world.xz);
		float object_depth = max(hit_surface_y - hit_world.y, 0.0);
		if (object_depth > 0.0) {
			vec3 hit_normal = normalize((INV_VIEW_MATRIX * vec4(textureLod(normal_roughness_texture, SCREEN_UV, 0.0).xyz * 2.0 - 1.0, 0.0)).xyz);
			float caustics = underwater_caustic_factor(hit_world, hit_normal, object_depth, uw_light_dir, uw_light_vis, pixel_angle * scene_distance);
			scene *= exp(-underwater_downwelling() * object_depth) * caustics;
		}
	}
	// Rays climbing to the surface leave the water there (the surface covers the rest).
	float path = direction.y > 1e-4 ? min(scene_distance, camera_depth / direction.y) : scene_distance;

	vec3 attenuation = underwater_attenuation();
	vec3 transmittance = exp(-attenuation * path);
	vec3 inscatter = underwater_path_light(direction, camera_depth, path, underwater_irradiance, uw_light_dir, uw_light_vis);

	// Light shafts: the waves above focus the sun/moon's light unevenly. Rays that climb to the
	// surface are drawn over by it (its own pass adds their shafts).
	if (direction.y <= 0.0 || path < camera_depth / max(direction.y, 1e-4))
		inscatter += underwater_shafts(near_world, direction, path, surface_y, underwater_irradiance, uw_light_dir, uw_light_vis,
			pixel_angle, interleaved_gradient_noise(FRAGCOORD.xy));

	// Unshaded ALBEDO is not exposed by Godot: the scene behind is (it was lit exposed).
	ALBEDO = scene * transmittance + inscatter * scene_exposure;
}
