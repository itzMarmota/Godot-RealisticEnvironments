// Screen-Space Fluid Rendering (SSFR) 3D free-surface liquid shader for the local
// Narrow-Band GPU MLS-MPM hull-water solver (GREOceanFluid3D). Shares ocean optics via
// ocean_surface_optics.gdshaderinc, reconstructs silhouette-safe 3D normals from the
// premultiplied Narrow-Range filtered surface buffer, writes hardware DEPTH, and shades
// pure refractive seawater sheets and airborne droplets.
shader_type spatial;
render_mode cull_disabled, depth_draw_always;

#define FOAM_WRAP 0.65
#define FOAM_TRANSMISSION 0.72
#define FOAM_TRANSMISSION_POWER 3.5

// Smoothed premultiplied SSFR surface texture: (z * cov, thickness, spray * cov, cov).
uniform sampler2D fluid_surface_map : filter_linear, repeat_disable;
uniform float fluid_time = 0.0;
// 0 = shaded pure water, 1 = X-Ray sheet/spray, 2 = world normals, 3 = linear depth contours, 4 = raw unsmoothed splat
uniform int fluid_debug_mode = 0;

varying float v_foam_factor;
varying float v_specular_scale;
varying float v_sheet_coverage;
varying float v_sheet_backlit;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_surface_optics.gdshaderinc"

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
	float spray_factor = surf.b;
	float coverage = surf.a;

	if (coverage < 0.04 || z_fluid <= 0.12 || thickness < 0.004) {
		discard;
	}

	float z_scene = scene_view_depth(SCREEN_UV, INV_PROJECTION_MATRIX);
	if (z_scene > 0.0 && z_fluid > z_scene + 0.01) {
		discard;
	}

	vec3 p_view = view_pos_at_depth(SCREEN_UV, z_fluid, INV_PROJECTION_MATRIX);
	vec4 clip_pos = PROJECTION_MATRIX * vec4(p_view, 1.0);
	DEPTH = clamp(clip_pos.z / clip_pos.w, 0.0, 1.0);

	// Reconstruct silhouette-safe 3D liquid normals using one-sided differences across the
	// premultiplied half-resolution depth buffer.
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

	vec3 n_view = safe_normalize_vec3(cross(ddx, -ddy), vec3(0.0, 0.0, 1.0));
	if (n_view.z < 0.0) {
		n_view = -n_view;
	}
	vec2 rim_grad = vec2(sL.a - sR.a, sD.a - sU.a);
	if (dot(rim_grad, rim_grad) > 1e-4) {
		n_view = normalize(n_view + vec3(rim_grad * 0.55, 0.0));
	}

	vec3 world_pos = (INV_VIEW_MATRIX * vec4(p_view, 1.0)).xyz;
	vec3 world_normal = normalize((INV_VIEW_MATRIX * vec4(n_view, 0.0)).xyz);

	if (num_cascades > 0) {
		uint fine_idx = uint(max(num_cascades - 1, 0));
		float layer_id = spectrum_blend_states[fine_idx].x;
		float b_w = wave_frame_blends[fine_idx].x;
		vec2 w_uv = (world_pos.xz + vec2(world_pos.y * 0.55, -fluid_time * 0.65)) * 0.36;
		vec2 rip = mix(textureLod(normals_a, vec3(w_uv, layer_id), 1.0).xy, textureLod(normals_b, vec3(w_uv, layer_id), 1.0).xy, b_w);
		vec3 rip_world = vec3(-rip.x, 0.0, -rip.y) * (0.22 * normal_scale * (1.0 - spray_factor * 0.5));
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
			float tn = saturate(thickness / 0.65);
			vec3 sheet_col = mix(vec3(0.08, 0.35, 0.95), vec3(0.10, 0.92, 0.98), tn);
			vec3 spray_col = mix(vec3(1.0, 0.42, 0.08), vec3(1.0, 0.96, 0.60), tn);
			dbg_col = mix(sheet_col, spray_col, saturate(spray_factor));
			float edge_rim = smoothstep(0.38, 0.06, coverage);
			dbg_col = mix(dbg_col, vec3(1.0, 0.25, 0.90), edge_rim * 0.55);
		} else if (fluid_debug_mode == 2) {
			dbg_col = world_normal * 0.5 + 0.5;
		} else if (fluid_debug_mode == 3) {
			float zn = saturate((z_fluid - 2.0) / 35.0);
			float stripe = 1.0 - smoothstep(0.04, 0.12, abs(fract(z_fluid * 2.0) - 0.5));
			dbg_col = mix(vec3(0.15, 0.95, 0.75), vec3(0.12, 0.18, 0.75), zn);
			dbg_col = mix(dbg_col, vec3(1.0), stripe * 0.5);
		} else {
			float tn = saturate(thickness / 0.50);
			float stripe = 1.0 - smoothstep(0.05, 0.14, abs(fract(z_fluid * 2.5) - 0.5));
			vec3 base_c = mix(vec3(0.08, 0.75, 0.95), vec3(1.0, 0.42, 0.10), saturate(spray_factor));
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

		float contact_fade = z_scene > 0.0 ? smoothstep(0.0, 0.12, z_scene - z_fluid + 0.01) : 1.0;
		float edge_solid = smoothstep(0.14, 0.68, coverage);
		float sheet_presence = saturate(smoothstep(0.08, 0.58, coverage) * contact_fade);
		sky_fresnel *= edge_solid;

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

		float eff_thick = clamp(thickness * 1.15, 0.005, 1.8);
		vec3 clear_beam = water_absorption + water_scattering + WATER_MOLECULAR_SCATTERING;
		vec3 water_tr = exp(-clear_beam * eff_thick);
		vec3 water_col = water_body_albedo() * (1.0 - sky_fresnel) / max(1.0 - sky_reflection_f0, 0.1);
		vec3 body_albedo = water_col * (vec3(1.0) - water_tr) * sheet_presence;

		vec3 liquid_transmitted = refr_color * water_tr * (1.0 - sky_fresnel);
		vec3 refl_dir = reflect(-view_dir_world, world_normal);
		vec3 refl_color = sample_water_sky(refl_dir, sheet_roughness);
		float refl_weight = saturate(sky_reflection_strength * sky_fresnel);
		vec3 liquid_emission = liquid_transmitted + refl_color * refl_weight;

		vec3 final_emission = mix(behind_straight, liquid_emission, sheet_presence);

		ALBEDO = body_albedo;
		METALLIC = 0.0;
		ROUGHNESS = sheet_roughness;
		SPECULAR = 0.0;
		EMISSION = final_emission / max(scene_exposure, 1e-5);
		FOG = aerial_perspective_enabled ? (aerial_perspective_fog(world_pos) * vec4(1.0, 1.0, 1.0, sheet_presence)) : vec4(0.0);

		v_foam_factor = 0.0;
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
