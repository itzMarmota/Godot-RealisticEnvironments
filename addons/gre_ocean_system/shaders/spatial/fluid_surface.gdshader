// Screen-Space Fluid Rendering (SSFR) 3D free-surface liquid shader for overturning bow
// wave sheets and overboard scupper waterfalls (GREOceanFluid3D).
//
// Reconstructs smooth 3D view-space and world-space liquid normals from the bilaterally
// smoothed half-resolution fluid surface texture (fluid_surface_map), writes hardware
// DEPTH so volumetric clouds and downstream transparent effects sort accurately, and
// shades the continuous 3D water sheet with GREOceanSystem's physical water optics
// (screen-space refraction, Beer-Lambert absorption & aerated seawater scattering, rough
// Fresnel sky/cloud/SSR reflection, lacy Weber breakup foam, sun GGX glints and backlit
// subsurface transmission).
shader_type spatial;
render_mode cull_disabled, depth_draw_always;

#define MAX_CASCADES 8
#define EARTH_RADIUS 6371000.0
#define FOAM_WRAP 0.65
#define FOAM_TRANSMISSION 0.72
#define FOAM_TRANSMISSION_POWER 3.5
#define SCREEN_REFLECTION_STEPS 12
#define SCREEN_REFLECTION_MAX_DISTANCE 90.0
#define SCREEN_REFLECTION_EDGE_FADE 0.1
#define REFRACTION_NEAR 0.05
#define REFRACTION_THICKNESS 0.25

// Smoothed SSFR surface texture: R = linear view depth (m), G = optical thickness (m),
// B = aeration/foam [0..1], A = liquid coverage [0..1].
uniform sampler2D fluid_surface_map : filter_linear, repeat_disable;
uniform float fluid_time = 0.0;
// 0 = shaded pure water, 1 = X-Ray thickness & coverage, 2 = world normals, 3 = linear depth contours, 4 = raw unsmoothed splat
uniform int fluid_debug_mode = 0;

// Shared ocean optical & sky uniforms forwarded by GREOceanSystem.
uniform vec4 foam_color : source_color = vec4(0.92, 0.95, 0.97, 1.0);
uniform vec3 water_absorption = vec3(0.45, 0.07, 0.03);
uniform vec3 water_scattering = vec3(0.03, 0.035, 0.04);
uniform float water_scattering_anisotropy : hint_range(0.0, 0.99) = 0.85;
uniform float clear_roughness : hint_range(0.0, 1.0) = 0.08;
uniform float foam_roughness : hint_range(0.0, 1.0) = 0.26;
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

varying float v_foam_factor;
varying float v_specular_scale;
varying float v_sheet_coverage;
varying float v_sheet_backlit;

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

vec3 sample_fluid_sky(vec3 direction, float roughness) {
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

vec3 view_pos_at_depth(vec2 uv, float z_lin, mat4 inv_proj) {
	vec2 ndc = uv * 2.0 - 1.0;
	vec4 near_clip = inv_proj * vec4(ndc, 1.0, 1.0);
	vec3 near_view = near_clip.xyz / near_clip.w;
	return near_view * (z_lin / max(-near_view.z, 1e-5));
}

vec4 unpack_fluid_surface(vec4 raw) {
	if (raw.a < 0.008) {
		return vec4(0.0);
	}
	float inv_a = 1.0 / raw.a;
	return vec4(raw.r * inv_a, raw.g, clamp(raw.b * inv_a, 0.0, 1.0), raw.a);
}

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	vec4 surf = unpack_fluid_surface(textureLod(fluid_surface_map, SCREEN_UV, 0.0));
	float z_fluid = surf.r;
	float thickness = surf.g;
	float foam_conc = surf.b;
	float coverage = surf.a;

	if (coverage < 0.04 || z_fluid <= 0.12 || thickness < 0.004) {
		discard;
	}

	// Occlude fluid strictly behind closer opaque ship geometry, masts, sails and rigging.
	float z_scene = scene_view_depth(SCREEN_UV, INV_PROJECTION_MATRIX);
	if (z_scene > 0.0 && z_fluid > z_scene + 0.01) {
		discard;
	}

	vec3 p_view = view_pos_at_depth(SCREEN_UV, z_fluid, INV_PROJECTION_MATRIX);
	vec4 clip_pos = PROJECTION_MATRIX * vec4(p_view, 1.0);
	DEPTH = clamp(clip_pos.z / clip_pos.w, 0.0, 1.0);

	// Reconstruct smooth 3D view-space liquid surface normal using silhouette-safe one-sided
	// differences across the premultiplied half-res depth buffer.
	vec2 texel = 1.0 / vec2(textureSize(fluid_surface_map, 0));
	vec4 sL = unpack_fluid_surface(textureLod(fluid_surface_map, SCREEN_UV - vec2(texel.x, 0.0), 0.0));
	vec4 sR = unpack_fluid_surface(textureLod(fluid_surface_map, SCREEN_UV + vec2(texel.x, 0.0), 0.0));
	vec4 sU = unpack_fluid_surface(textureLod(fluid_surface_map, SCREEN_UV - vec2(0.0, texel.y), 0.0));
	vec4 sD = unpack_fluid_surface(textureLod(fluid_surface_map, SCREEN_UV + vec2(0.0, texel.y), 0.0));

	vec3 pL = (sL.a > 0.03 && sL.r > 0.1) ? view_pos_at_depth(SCREEN_UV - vec2(texel.x, 0.0), sL.r, INV_PROJECTION_MATRIX) : p_view;
	vec3 pR = (sR.a > 0.03 && sR.r > 0.1) ? view_pos_at_depth(SCREEN_UV + vec2(texel.x, 0.0), sR.r, INV_PROJECTION_MATRIX) : p_view;
	vec3 pU = (sU.a > 0.03 && sU.r > 0.1) ? view_pos_at_depth(SCREEN_UV - vec2(0.0, texel.y), sU.r, INV_PROJECTION_MATRIX) : p_view;
	vec3 pD = (sD.a > 0.03 && sD.r > 0.1) ? view_pos_at_depth(SCREEN_UV + vec2(0.0, texel.y), sD.r, INV_PROJECTION_MATRIX) : p_view;

	vec3 ddx_L = p_view - pL;
	vec3 ddx_R = pR - p_view;
	vec3 ddx = (sL.a <= 0.03) ? ddx_R : ((sR.a <= 0.03) ? ddx_L : (abs(ddx_L.z) < abs(ddx_R.z) ? ddx_L : ddx_R));

	vec3 ddy_U = p_view - pU;
	vec3 ddy_D = pD - p_view;
	vec3 ddy = (sU.a <= 0.03) ? ddy_D : ((sD.a <= 0.03) ? ddy_U : (abs(ddy_U.z) < abs(ddy_D.z) ? ddy_U : ddy_D));

	// SCREEN_UV +X is right (+X view), +Y is down (-Y view), so cross(ddx, -ddy) points toward +Z view (camera).
	vec3 n_view = safe_normalize_vec3(cross(ddx, -ddy), vec3(0.0, 0.0, 1.0));
	if (n_view.z < 0.0) {
		n_view = -n_view;
	}
	// Gently curve outer sheet rims toward grazing angle so droplets & sheet edges catch Fresnel highlights.
	vec2 rim_grad = vec2(sL.a - sR.a, sD.a - sU.a);
	if (dot(rim_grad, rim_grad) > 1e-4) {
		n_view = normalize(n_view + vec3(rim_grad * 0.55, 0.0));
	}

	vec3 world_pos = (INV_VIEW_MATRIX * vec4(p_view, 1.0)).xyz;
	vec3 world_normal = normalize((INV_VIEW_MATRIX * vec4(n_view, 0.0)).xyz);

	// Subtle capillary liquid surface ripple detail in world space so close-up water sheets shimmer.
	if (num_cascades > 0) {
		uint fine_idx = uint(max(num_cascades - 1, 0));
		float layer_id = spectrum_blend_states[fine_idx].x;
		float b_w = wave_frame_blends[fine_idx].x;
		vec2 w_uv = (world_pos.xz + vec2(world_pos.y * 0.55, -fluid_time * 0.65)) * 0.36;
		vec2 rip = mix(textureLod(normals_a, vec3(w_uv, layer_id), 1.0).xy, textureLod(normals_b, vec3(w_uv, layer_id), 1.0).xy, b_w);
		vec3 rip_world = vec3(-rip.x, 0.0, -rip.y) * (0.22 * normal_scale * (1.0 - foam_conc * 0.5));
		world_normal = normalize(world_normal + rip_world);
		n_view = normalize((VIEW_MATRIX * vec4(world_normal, 0.0)).xyz);
	}

	vec3 view_dir_world = normalize(CAMERA_POSITION_WORLD - world_pos);
	if (dot(world_normal, view_dir_world) < 0.0) {
		world_normal = -world_normal;
		n_view = -n_view;
	}
	NORMAL = n_view;

	if (fluid_debug_mode > 0) {
		vec3 dbg_col = vec3(0.0);
		if (fluid_debug_mode == 1) {
			// X-Ray: coherent liquid sheet (deep blue -> cyan) vs airborne spray droplets (orange -> yellow-white).
			float tn = saturate(thickness / 0.65);
			vec3 sheet_col = mix(vec3(0.08, 0.35, 0.95), vec3(0.10, 0.92, 0.98), tn);
			vec3 spray_col = mix(vec3(1.0, 0.42, 0.08), vec3(1.0, 0.96, 0.60), tn);
			dbg_col = mix(sheet_col, spray_col, saturate(foam_conc));
			float edge_rim = smoothstep(0.38, 0.06, coverage);
			dbg_col = mix(dbg_col, vec3(1.0, 0.25, 0.90), edge_rim * 0.55);
		} else if (fluid_debug_mode == 2) {
			// Reconstructed 3D world-space surface normals (RGB = N * 0.5 + 0.5).
			dbg_col = world_normal * 0.5 + 0.5;
		} else if (fluid_debug_mode == 3) {
			// Linear view depth gradient + 0.5 m depth contour stripes.
			float zn = saturate((z_fluid - 2.0) / 35.0);
			float stripe = 1.0 - smoothstep(0.04, 0.12, abs(fract(z_fluid * 2.0) - 0.5));
			dbg_col = mix(vec3(0.15, 0.95, 0.75), vec3(0.12, 0.18, 0.75), zn);
			dbg_col = mix(dbg_col, vec3(1.0), stripe * 0.5);
		} else {
			// Mode 4: Raw unsmoothed 3D anisotropic splat ellipsoids (blue=sheet, orange=spray droplets).
			float tn = saturate(thickness / 0.50);
			float stripe = 1.0 - smoothstep(0.05, 0.14, abs(fract(z_fluid * 2.5) - 0.5));
			vec3 base_c = mix(vec3(0.08, 0.75, 0.95), vec3(1.0, 0.42, 0.10), saturate(foam_conc));
			dbg_col = mix(base_c * 0.65, base_c * 1.15, tn);
			dbg_col = mix(dbg_col, vec3(1.0, 1.0, 0.9), stripe * 0.32);
		}
		ALBEDO = vec3(0.0);
		METALLIC = 0.0;
		ROUGHNESS = 1.0;
		SPECULAR = 0.0;
		EMISSION = dbg_col / max(scene_exposure, 1e-5);
		FOG = vec4(0.0);
		v_foam_factor = 0.0;
		v_sheet_coverage = 1.0;
		v_sheet_backlit = 0.0;
		v_specular_scale = 0.0;
	} else {

	float no_v = saturate(dot(world_normal, view_dir_world));
	float sheet_roughness = clamp(clear_roughness + 0.04, 0.04, 0.24);
	float sky_fresnel = rough_fresnel(no_v, sheet_roughness, sky_reflection_f0);

	// Foam temporarily disabled while tuning pure 3D fluid geometry and ship-water interaction.
	float foam_mask = 0.0;

	// Smooth liquid coverage feathering at outer spray edges + suppress fp16 division Fresnel spikes at low coverage.
	float contact_fade = z_scene > 0.0 ? smoothstep(0.0, 0.12, z_scene - z_fluid + 0.01) : 1.0;
	float edge_solid = smoothstep(0.14, 0.68, coverage);
	float sheet_presence = saturate(smoothstep(0.08, 0.58, coverage) * contact_fade);
	sky_fresnel *= edge_solid;

	// Screen-space refraction through the 3D liquid sheet.
	vec3 behind_straight = textureLod(scene_color, SCREEN_UV, 0.0).rgb;
	vec3 refr_world = refract(-view_dir_world, world_normal, 1.0 / WATER_IOR);
	vec3 refr_view = (VIEW_MATRIX * vec4(refr_world, 0.0)).xyz;
	vec2 refr_uv = screen_project(p_view + refr_view * (clamp(thickness * 0.75, 0.02, 0.55) * edge_solid), PROJECTION_MATRIX);
	vec2 offset = refr_uv - SCREEN_UV;
	vec2 room = mix(SCREEN_UV, vec2(1.0) - SCREEN_UV, step(vec2(0.0), offset));
	refr_uv = SCREEN_UV + sign(offset) * min(abs(offset), 0.45 * room);

	float refr_scene_z = scene_view_depth(refr_uv, INV_PROJECTION_MATRIX);
	if (refr_scene_z > 0.0 && refr_scene_z < z_fluid - 0.02) {
		refr_uv = SCREEN_UV;
	}
	vec3 refr_color = textureLod(scene_color, refr_uv, 0.0).rgb;

	// Pure seawater Beer-Lambert transmittance (no white-foam/bubble scatter while tuning).
	float eff_thick = clamp(thickness * 1.15, 0.005, 1.8);
	vec3 clear_beam = water_absorption + water_scattering + WATER_MOLECULAR_SCATTERING;
	vec3 water_tr = exp(-clear_beam * eff_thick);
	vec3 water_col = water_body_albedo() * (1.0 - sky_fresnel) / max(1.0 - sky_reflection_f0, 0.1);
	vec3 body_albedo = water_col * (vec3(1.0) - water_tr) * sheet_presence;

	vec3 liquid_transmitted = refr_color * water_tr * (1.0 - sky_fresnel);
	vec3 refl_dir = reflect(-view_dir_world, world_normal);
	vec3 refl_color = sample_fluid_sky(refl_dir, sheet_roughness);
	float refl_weight = saturate(sky_reflection_strength * sky_fresnel);
	vec3 liquid_emission = liquid_transmitted + refl_color * refl_weight;

	// Blend cleanly to straight background at ultra-thin edges (sheet_presence -> 0).
	vec3 final_emission = mix(behind_straight, liquid_emission, sheet_presence);

	ALBEDO = body_albedo;
	METALLIC = 0.0;
	ROUGHNESS = sheet_roughness;
	SPECULAR = 0.0;
	EMISSION = final_emission / max(scene_exposure, 1e-5);
	FOG = aerial_perspective_enabled ? (aerial_perspective_fog(world_pos) * vec4(1.0, 1.0, 1.0, sheet_presence)) : vec4(0.0);

	v_foam_factor = foam_mask;
	v_sheet_coverage = sheet_presence;
	v_sheet_backlit = saturate(exp(-eff_thick * 0.9)) * sheet_presence;
	v_specular_scale = sun_specular_strength * sheet_presence;
	}
}

void light() {
	float no_l = dot(NORMAL, LIGHT);
	vec3 up = (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
	float light_height = max(dot(up, LIGHT), 0.0);
	float body_light = light_height * (1.0 - fresnel_dielectric(light_height, 1.0 / WATER_IOR)) / max(1.0 - sky_reflection_f0, 0.1);
	float back_scatter = FOAM_TRANSMISSION * pow(max(dot(-VIEW, LIGHT), 0.0), FOAM_TRANSMISSION_POWER);
	float foam_light = max(no_l + FOAM_WRAP, 0.0) / (1.0 + FOAM_WRAP) + back_scatter;
	vec3 lit = LIGHT_COLOR * ATTENUATION;
	DIFFUSE_LIGHT += lit * (mix(body_light, foam_light, v_foam_factor) + back_scatter * v_sheet_backlit * 0.35) / PI;
	if (no_l > 0.0 && v_specular_scale > 0.0) {
		SPECULAR_LIGHT += lit * (no_l / PI) * water_specular_brdf(NORMAL, VIEW, LIGHT, ROUGHNESS) * v_specular_scale;
	}
}
