// Shared sky, atmosphere, aerial perspective, Fresnel, water optics and GGX specular
// helpers for GREOceanSystem's auxiliary water surfaces (deck_water.gdshader and
// fluid_surface.gdshader). Both materials receive the same uniforms forwarded by
// GREOceanSystem._set_water_shader_parameter().

#define MAX_CASCADES 8
#define EARTH_RADIUS 6371000.0
#define REFRACTION_NEAR 0.05
#define REFRACTION_THICKNESS 0.25

// Shared ocean optical & sky uniforms forwarded by GREOceanSystem.
uniform vec4 foam_color : source_color = vec4(0.92, 0.95, 0.97, 1.0);
uniform vec3 water_absorption = vec3(0.45, 0.07, 0.03);
uniform vec3 water_scattering = vec3(0.03, 0.035, 0.04);
uniform float water_scattering_anisotropy : hint_range(0.0, 0.99) = 0.85;
uniform float clear_roughness : hint_range(0.0, 1.0) = 0.08;
uniform float foam_roughness : hint_range(0.0, 1.0) = 0.24;
uniform float normal_scale : hint_range(0.0, 2.0) = 1.0;
uniform float foam_intensity : hint_range(0.0, 4.0) = 1.0;
uniform sampler2D foam_detail : hint_default_white, filter_linear_mipmap, repeat_enable;
uniform float foam_detail_tile_size = 3.0;

uniform vec4 sky_top_color : source_color = vec4(0.12, 0.42, 0.78, 1.0);
uniform vec4 sky_horizon_color : source_color = vec4(0.58, 0.78, 0.94, 1.0);
uniform vec4 sky_ground_horizon_color : source_color = vec4(0.16, 0.24, 0.28, 1.0);
uniform vec4 sky_ground_bottom_color : source_color = vec4(0.01, 0.02, 0.03, 1.0);
uniform vec3 sky_sun_direction = vec3(0.0, 0.2, -1.0);
uniform float sky_sun_visibility : hint_range(0.0, 1.0) = 1.0;
uniform vec3 sky_moon_direction = vec3(0.0, -1.0, 0.0);
uniform float sky_moon_visibility : hint_range(0.0, 1.0) = 0.0;

uniform bool sky_clouds_enabled = false;
uniform samplerCube sky_cloud_cubemap : filter_linear_mipmap;
uniform bool sky_stars_enabled = false;
uniform samplerCube sky_star_cubemap : filter_linear_mipmap;
uniform mat3 sky_star_basis = mat3(1.0);
uniform float sky_star_radiance_scale = 0.0;

uniform bool sky_atmosphere_enabled = false;
uniform sampler3D sky_atmosphere_transmittance : filter_linear, repeat_disable;
uniform sampler3D sky_atmosphere_inscatter : filter_linear, repeat_disable;
uniform sampler3D sky_atmosphere_inscatter_lobe : filter_linear, repeat_disable;
uniform vec4 sky_atmosphere_light = vec4(0.0, 1.0, 0.0, 0.97);

uniform bool aerial_perspective_enabled = false;
uniform sampler3D aerial_transmittance : filter_linear, repeat_disable;
uniform sampler3D aerial_inscatter : filter_linear, repeat_disable;
uniform sampler3D aerial_inscatter_lobe : filter_linear, repeat_disable;
uniform vec4 aerial_observer;
uniform float aerial_max_distance = 1.0;

uniform float sky_reflection_strength : hint_range(0.0, 2.0) = 1.0;
uniform float sky_reflection_f0 : hint_range(0.0, 0.12) = 0.02;
uniform float sun_specular_strength : hint_range(0.0, 4.0) = 1.0;
uniform float scene_exposure = 1.0;
uniform float underwater_churn = 0.12;
uniform int underwater_shaft_steps = 0;
uniform bool screen_space_reflections_enabled = true;

// Wave cascade maps required by ocean_common.gdshaderinc and micro-ripples.
uniform int fragment_cascade_limit : hint_range(1, 8) = 4;
uniform int num_cascades = 0;
uniform vec4 map_scales[MAX_CASCADES];
uniform vec4 spectrum_blend_states[MAX_CASCADES];
uniform vec4 wave_frame_blends[MAX_CASCADES];
uniform sampler2DArray displacements_a : filter_linear_mipmap, repeat_enable;
uniform sampler2DArray displacements_b : filter_linear_mipmap, repeat_enable;
uniform sampler2DArray normals_a : hint_normal, filter_linear_mipmap, repeat_enable;
uniform sampler2DArray normals_b : hint_normal, filter_linear_mipmap, repeat_enable;
uniform float water_level = 0.0;
uniform bool interaction_enabled = false;
uniform sampler2D interaction_map : filter_linear_mipmap, repeat_enable;
uniform vec4 interaction_window = vec4(0.0, 0.0, 1.0, 1.0);

uniform sampler2D scene_color : hint_screen_texture, filter_linear_mipmap, repeat_disable;
uniform sampler2D scene_depth : hint_depth_texture, filter_nearest, repeat_disable;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_common.gdshaderinc"

float saturate(float v) {
	return clamp(v, 0.0, 1.0);
}

vec3 safe_normalize_vec3(vec3 value, vec3 fallback) {
	return dot(value, value) < 1e-6 ? fallback : normalize(value);
}

float fresnel_schlick(float no_v, float f0) {
	return f0 + (1.0 - f0) * pow(1.0 - saturate(no_v), 5.0);
}

float rough_fresnel(float no_v, float sigma, float f0) {
	float mean = pow(1.0 - saturate(no_v), 5.0 * exp(-2.69 * sigma)) / (1.0 + 22.7 * pow(sigma, 1.5));
	return f0 + (1.0 - f0) * mean;
}

float fresnel_dielectric(float cos_i, float eta) {
	float sin2_t = eta * eta * (1.0 - cos_i * cos_i);
	if (sin2_t >= 1.0) {
		return 1.0;
	}
	float cos_t = sqrt(1.0 - sin2_t);
	float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
	float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
	return 0.5 * (rs * rs + rp * rp);
}

vec3 sample_sky_gradient(vec3 direction) {
	float upper_blend = smoothstep(0.0, 0.55, direction.y);
	vec3 upper_sky = mix(sky_horizon_color.rgb, sky_top_color.rgb, upper_blend);
	float lower_blend = smoothstep(0.0, 0.55, -direction.y);
	vec3 lower_sky = mix(sky_ground_horizon_color.rgb, sky_ground_bottom_color.rgb, lower_blend);
	float horizon_blend = smoothstep(-0.035, 0.055, direction.y);
	return mix(lower_sky, upper_sky, horizon_blend);
}

float atmosphere_light_azimuth_x(vec3 direction) {
	vec2 light_xz = sky_atmosphere_light.xz;
	float d = length(direction.xz);
	float l = length(light_xz);
	float cos_phi = d > 1e-5 && l > 1e-5 ? dot(direction.xz, light_xz) / (d * l) : 1.0;
	return acos(clamp(cos_phi, -1.0, 1.0)) / PI;
}

float atmosphere_lobe_hg(float cos_theta) {
	float g = sky_atmosphere_light.w;
	float denominator = 1.0 + g * g - 2.0 * g * cos_theta;
	return (1.0 - g * g) / (4.0 * PI * denominator * sqrt(denominator));
}

void atmosphere_sea_volumes(vec3 direction, float slice, out vec3 transmittance, out vec3 inscatter, out vec3 lobe) {
	vec3 size = vec3(textureSize(sky_atmosphere_transmittance, 0));
	float x = atmosphere_light_azimuth_x(direction);
	float zenith = acos(clamp(direction.y, -1.0, 1.0)) / (0.5 * PI);
	float y = zenith < 1.0 ? 0.5 * (1.0 - sqrt(1.0 - zenith)) : 0.5 + 0.5 * sqrt(min(zenith - 1.0, 1.0));
	y = y < 0.5 ? clamp(y, 0.5 / size.y, 0.5 - 0.5 / size.y) : clamp(y, 0.5 + 0.5 / size.y, 1.0 - 0.5 / size.y);
	vec3 uvw = vec3(0.5 / size.x + x * (1.0 - 1.0 / size.x), y, (slice + 0.5) / size.z);
	transmittance = textureLod(sky_atmosphere_transmittance, uvw, 0.0).rgb;
	inscatter = textureLod(sky_atmosphere_inscatter, uvw, 0.0).rgb;
	lobe = textureLod(sky_atmosphere_inscatter_lobe, uvw, 0.0).rgb;
}

vec3 sample_water_sky(vec3 direction, float roughness) {
	vec3 dir = normalize(vec3(direction.x, abs(direction.y) + 1e-4, direction.z));
	vec3 sky = vec3(0.0);
	if (sky_atmosphere_enabled) {
		vec3 tr_end;
		vec3 ins_end;
		vec3 lobe_end;
		atmosphere_sea_volumes(dir, 1.0, tr_end, ins_end, lobe_end);
		float cap = roughness * roughness * 1.6;
		sky = ins_end + lobe_end * atmosphere_lobe_hg(min(dot(dir, sky_atmosphere_light.xyz), cos(cap)));
		if (sky_stars_enabled && sky_star_radiance_scale > 0.0) {
			float star_lod = clamp(roughness * 6.0, 0.0, 6.0);
			sky += textureLod(sky_star_cubemap, sky_star_basis * dir, star_lod).rgb * sky_star_radiance_scale * scene_exposure * tr_end;
		}
		if (sky_clouds_enabled) {
			float cloud_lod = clamp(roughness * 5.0, 0.0, 5.0);
			vec4 cloud = textureLod(sky_cloud_cubemap, dir, cloud_lod);
			if (cloud.a > 0.0) {
				vec3 tr_c;
				vec3 ins_c;
				vec3 lobe_c;
				atmosphere_sea_volumes(dir, 0.0, tr_c, ins_c, lobe_c);
				vec3 air_front = ins_c + lobe_c * atmosphere_lobe_hg(min(dot(dir, sky_atmosphere_light.xyz), cos(cap)));
				sky = air_front + (sky - air_front) * (1.0 - cloud.a) + cloud.rgb * tr_c;
			}
		}
	} else {
		sky = sample_sky_gradient(dir) * scene_exposure;
		if (sky_clouds_enabled) {
			vec4 cloud = textureLod(sky_cloud_cubemap, dir, clamp(roughness * 5.0, 0.0, 5.0));
			sky = sky * (1.0 - cloud.a) + cloud.rgb;
		}
	}
	return sky;
}

vec4 aerial_perspective_fog(vec3 position) {
	vec3 offset = position - aerial_observer.xyz;
	float dist = length(offset);
	if (dist < 1e-3) {
		return vec4(0.0);
	}
	vec3 direction = offset / dist;
	vec3 size = vec3(textureSize(aerial_transmittance, 0));
	float h = max(aerial_observer.w, 0.0);
	float horizon_mu = -sqrt(h * (2.0 * EARTH_RADIUS + h)) / (EARTH_RADIUS + h);
	float beta = acos(clamp(-horizon_mu, -1.0, 1.0));
	float zenith_horizon = PI - beta;
	float zenith = acos(clamp(direction.y, -1.0, 1.0));
	float y = zenith < zenith_horizon
		? 0.5 * (1.0 - sqrt(max(1.0 - zenith / zenith_horizon, 0.0)))
		: 0.5 + 0.5 * sqrt(clamp((zenith - zenith_horizon) / max(beta, 1e-6), 0.0, 1.0));
	float slice = sqrt(clamp(dist / aerial_max_distance, 0.0, 1.0)) * (size.z - 2.0);
	y = y < 0.5 ? clamp(y, 0.5 / size.y, 0.5 - 0.5 / size.y) : clamp(y, 0.5 + 0.5 / size.y, 1.0 - 0.5 / size.y);
	vec3 uvw = vec3(0.5 / size.x + atmosphere_light_azimuth_x(direction) * (1.0 - 1.0 / size.x), y, (slice + 0.5) / size.z);
	vec3 transmittance = textureLod(aerial_transmittance, uvw, 0.0).rgb;
	vec3 inscatter = textureLod(aerial_inscatter, uvw, 0.0).rgb + textureLod(aerial_inscatter_lobe, uvw, 0.0).rgb * atmosphere_lobe_hg(dot(direction, sky_atmosphere_light.xyz));
	float opacity = 1.0 - dot(transmittance, vec3(1.0 / 3.0));
	return opacity > 1e-5 ? vec4(inscatter / opacity, opacity) : vec4(0.0);
}

vec3 water_body_albedo() {
	vec3 subsurface = water_subsurface_reflectance();
	return PI * 0.52 * subsurface / (1.0 - 1.7 * subsurface);
}

float scene_view_depth(vec2 screen_uv, mat4 inv_projection) {
	float depth = textureLod(scene_depth, screen_uv, 0.0).r;
	if (depth <= 0.0) {
		return 0.0;
	}
	vec4 view = inv_projection * vec4(screen_uv * 2.0 - 1.0, depth, 1.0);
	return -view.z / view.w;
}

vec4 scene_view_position(vec2 screen_uv, mat4 inv_projection) {
	float depth = textureLod(scene_depth, screen_uv, 0.0).r;
	if (depth <= 0.0) {
		return vec4(0.0);
	}
	vec4 view = inv_projection * vec4(screen_uv * 2.0 - 1.0, depth, 1.0);
	return vec4(view.xyz / view.w, 1.0);
}

vec2 screen_project(vec3 view_position, mat4 projection) {
	vec4 clip = projection * vec4(view_position, 1.0);
	return clip.xy / clip.w * 0.5 + 0.5;
}

float ggx_distribution(float no_h, float roughness) {
	float alpha = max(roughness * roughness, 0.0009);
	float alpha2 = alpha * alpha;
	float denom = no_h * no_h * (alpha2 - 1.0) + 1.0;
	return alpha2 / max(PI * denom * denom, 1e-5);
}

float smith_ggx_visibility(float no_v, float no_l, float roughness) {
	float alpha = max(roughness * roughness, 0.0009);
	float alpha2 = alpha * alpha;
	float lambda_v = no_l * sqrt(no_v * no_v * (1.0 - alpha2) + alpha2);
	float lambda_l = no_v * sqrt(no_l * no_l * (1.0 - alpha2) + alpha2);
	return 0.5 / max(lambda_v + lambda_l, 1e-5);
}

float water_specular_brdf(vec3 normal, vec3 view, vec3 light_direction, float roughness) {
	vec3 half_vector = safe_normalize_vec3(view + light_direction, normal);
	float no_v = max(dot(normal, view), 0.0001);
	float no_l = saturate(dot(normal, light_direction));
	return ggx_distribution(saturate(dot(normal, half_vector)), roughness)
		* smith_ggx_visibility(no_v, no_l, roughness)
		* fresnel_schlick(saturate(dot(view, half_vector)), sky_reflection_f0);
}
