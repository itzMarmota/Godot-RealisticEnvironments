// Continuous shallow-water green-water surface and dynamic wet-deck film rendered on
// active ships (GREOceanDeckWater). Shares the main ocean's physical water optics via
// ocean_surface_optics.gdshaderinc (refraction, Beer-Lambert absorption, rough Fresnel
// sky/cloud/SSR reflection, sun GGX glints, caustics and aerial haze).
shader_type spatial;
render_mode cull_disabled, depth_draw_always;

#define FOAM_WRAP 0.6
#define FOAM_TRANSMISSION 0.5
#define FOAM_TRANSMISSION_POWER 4.0
#define SCREEN_REFLECTION_STEPS 16
#define SCREEN_REFLECTION_MAX_DISTANCE 120.0
#define SCREEN_REFLECTION_EDGE_FADE 0.1

// Per-ship instance uniforms set by GREOceanDeckWater on each slot's ShaderMaterial.
uniform float ship_layer = 0.0;
uniform vec4 ship_grid_bounds = vec4(-1.0, -1.0, 2.0, 2.0); // xy = bounds_min, zw = bounds_size
uniform vec2 ship_cell_size = vec2(0.06, 0.06);             // dx, dz (m)
uniform float deck_time = 0.0;
uniform float deck_foam_intensity = 1.0;
// 0 = shaded, 1 = SWE depth + grid, 2 = SWE velocity field, 3 = baked hull topography (B/mask/rim)
uniform int deck_debug_mode = 0;

// Shared GPU texture arrays across active ships.
uniform sampler2DArray hull_topography : filter_linear, repeat_disable;
uniform sampler2DArray deck_state : filter_linear, repeat_disable;
uniform sampler2DArray deck_aux : filter_linear, repeat_disable;

uniform sampler2D scene_normal_roughness : hint_normal_roughness_texture, filter_nearest, repeat_disable;

varying vec3 v_world_pos;
varying vec2 v_local_xz;
varying float v_water_depth;
varying float v_wetness;
varying float v_valid;
varying float v_foam_factor;
varying float v_specular_scale;
varying float v_wet_film_only;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_surface_optics.gdshaderinc"

vec3 find_reflected_scene(vec3 origin, vec3 direction, mat4 projection, mat4 inv_projection) {
	vec3 end = origin + direction * SCREEN_REFLECTION_MAX_DISTANCE;
	if (end.z > -REFRACTION_NEAR) {
		end = origin + direction * ((-REFRACTION_NEAR - origin.z) / min(direction.z, -1e-4));
	}
	vec2 start_uv = screen_project(origin, projection);
	vec2 delta = screen_project(end, projection) - start_uv;
	float start_k = 1.0 / -origin.z;
	float end_k = 1.0 / -end.z;
	float u_max = 1.0;
	for (int axis = 0; axis < 2; ++axis) {
		float end_uv = start_uv[axis] + delta[axis];
		if (end_uv < 0.0) {
			u_max = min(u_max, -start_uv[axis] / delta[axis]);
		} else if (end_uv > 1.0) {
			u_max = min(u_max, (1.0 - start_uv[axis]) / delta[axis]);
		}
	}
	float previous_depth = -origin.z;
	for (int i = 1; i <= SCREEN_REFLECTION_STEPS; ++i) {
		float step_fraction = float(i) / float(SCREEN_REFLECTION_STEPS);
		float u = u_max * step_fraction * step_fraction;
		vec2 uv = start_uv + delta * u;
		float ray_depth = 1.0 / mix(start_k, end_k, u);
		float scene = scene_view_depth(uv, inv_projection);
		if (scene > 0.0 && ray_depth >= scene) {
			if (ray_depth - scene <= abs(ray_depth - previous_depth) + REFRACTION_THICKNESS) {
				vec2 edge = min(uv, 1.0 - uv);
				float coverage = smoothstep(0.0, SCREEN_REFLECTION_EDGE_FADE, min(edge.x, edge.y));
				coverage *= 1.0 - smoothstep(0.0, 0.6, direction.z);
				return vec3(uv, coverage);
			}
			return vec3(0.0);
		}
		previous_depth = ray_depth;
	}
	return vec3(0.0);
}

void vertex() {
	vec2 uv = UV;
	vec2 texel = 1.0 / vec2(textureSize(hull_topography, 0).xy);
	vec4 topo = textureLod(hull_topography, vec3(uv, ship_layer), 0.0);
	vec4 st = textureLod(deck_state, vec3(uv, ship_layer), 0.0);
	vec4 aux = textureLod(deck_aux, vec3(uv, ship_layer), 0.0);

	vec4 st_W = textureLod(deck_state, vec3(uv - vec2(texel.x, 0.0), ship_layer), 0.0);
	vec4 st_E = textureLod(deck_state, vec3(uv + vec2(texel.x, 0.0), ship_layer), 0.0);
	vec4 st_N = textureLod(deck_state, vec3(uv - vec2(0.0, texel.y), ship_layer), 0.0);
	vec4 st_S = textureLod(deck_state, vec3(uv + vec2(0.0, texel.y), ship_layer), 0.0);

	vec4 tp_W = textureLod(hull_topography, vec3(uv - vec2(texel.x, 0.0), ship_layer), 0.0);
	vec4 tp_E = textureLod(hull_topography, vec3(uv + vec2(texel.x, 0.0), ship_layer), 0.0);
	vec4 tp_N = textureLod(hull_topography, vec3(uv - vec2(0.0, texel.y), ship_layer), 0.0);
	vec4 tp_S = textureLod(hull_topography, vec3(uv + vec2(0.0, texel.y), ship_layer), 0.0);

	float h = st.r;
	float wetness = aux.r;
	v_local_xz = ship_grid_bounds.xy + uv * ship_grid_bounds.zw;

	float b_here = topo.r;
	float local_y = b_here;
	v_valid = 0.0;

	float max_wet_eta = -1e5;
	float wet_eta_sum = 0.0;
	float wet_eta_cnt = 0.0;
	if (tp_W.g > 0.5 && st_W.r >= 0.0015) { float e = tp_W.r + st_W.r; max_wet_eta = max(max_wet_eta, e); wet_eta_sum += e; wet_eta_cnt += 1.0; }
	if (tp_E.g > 0.5 && st_E.r >= 0.0015) { float e = tp_E.r + st_E.r; max_wet_eta = max(max_wet_eta, e); wet_eta_sum += e; wet_eta_cnt += 1.0; }
	if (tp_N.g > 0.5 && st_N.r >= 0.0015) { float e = tp_N.r + st_N.r; max_wet_eta = max(max_wet_eta, e); wet_eta_sum += e; wet_eta_cnt += 1.0; }
	if (tp_S.g > 0.5 && st_S.r >= 0.0015) { float e = tp_S.r + st_S.r; max_wet_eta = max(max_wet_eta, e); wet_eta_sum += e; wet_eta_cnt += 1.0; }

	if (deck_debug_mode == 3) {
		v_valid = topo.g >= 0.46 ? 1.0 : 0.0;
		local_y = b_here + 0.04;
	} else if (topo.g < 0.5) {
		local_y = wet_eta_cnt > 0.0 ? (max_wet_eta + 0.003) : b_here;
		v_valid = 0.0;
	} else if (h >= 0.0015) {
		v_valid = 1.0;
		local_y = b_here + h + 0.003;
		float min_nb_b = min(min(tp_W.r, tp_E.r), min(tp_N.r, tp_S.r));
		float min_nb_in = min(min(tp_W.g, tp_E.g), min(tp_N.g, tp_S.g));
		if (min_nb_in < 0.5 && b_here > min_nb_b + 0.08 && wet_eta_cnt > 0.0) {
			local_y = min(local_y, (wet_eta_sum / wet_eta_cnt) + 0.05);
		}
	} else if (wet_eta_cnt > 0.0) {
		v_valid = 1.0;
		local_y = (b_here > max_wet_eta + 0.035) ? (max_wet_eta + 0.003) : (b_here + 0.003);
	} else if (wetness > 0.015 && topo.g > 0.65) {
		float max_step = max(
			max(abs(tp_E.r - b_here), abs(tp_W.r - b_here)),
			max(abs(tp_S.r - b_here), abs(tp_N.r - b_here))
		);
		if (max_step <= 0.14) {
			v_valid = 1.0;
			local_y = b_here + 0.0035;
		}
	}

	VERTEX = vec3(v_local_xz.x, local_y, v_local_xz.y);
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_water_depth = h;
	v_wetness = wetness;
}

void fragment() {
	if (deck_debug_mode != 3 && (v_valid < 0.05 || (v_water_depth < 0.0008 && v_wetness < 0.015))) {
		discard;
	}

	vec2 grid_dim = vec2(textureSize(hull_topography, 0).xy);
	vec2 texel = 1.0 / grid_dim;
	vec4 topo_C = textureLod(hull_topography, vec3(UV, ship_layer), 0.0);
	if (deck_debug_mode == 3 && topo_C.g < 0.48) {
		discard;
	}
	if (deck_debug_mode != 3 && topo_C.g < 0.66) {
		discard;
	}
	vec4 st_C = textureLod(deck_state, vec3(UV, ship_layer), 0.0);
	vec4 aux_C = textureLod(deck_aux, vec3(UV, ship_layer), 0.0);

	float h_C = max(v_water_depth, st_C.r);
	float wetness = max(v_wetness, aux_C.r);
	float turbulence = aux_C.g;
	vec2 flow_vel = aux_C.ba;

	if (deck_debug_mode > 0) {
		vec2 cell_f = fract(UV * grid_dim);
		float grid_line = 1.0 - smoothstep(0.04, 0.10, min(min(cell_f.x, 1.0 - cell_f.x), min(cell_f.y, 1.0 - cell_f.y)));
		vec3 dbg_col = vec3(0.0);

		if (deck_debug_mode == 3) {
			float contour = 1.0 - smoothstep(0.03, 0.08, abs(fract(topo_C.r * 2.0) - 0.5));
			float rel_h = saturate((topo_C.r - topo_C.b) / max(topo_C.a - topo_C.b, 0.25));
			float edge_line = 1.0 - smoothstep(0.008, 0.028, abs(topo_C.g - 0.5));
			if (topo_C.g < 0.5) {
				dbg_col = mix(vec3(0.06, 0.09, 0.16), vec3(0.18, 0.24, 0.36), grid_line * 0.45);
			} else if (topo_C.g < 0.66) {
				dbg_col = mix(vec3(0.95, 0.22, 0.15), vec3(1.0, 0.85, 0.2), (topo_C.g - 0.5) / 0.16);
			} else {
				dbg_col = mix(vec3(0.08, 0.55, 0.26), vec3(0.95, 0.72, 0.12), rel_h);
				dbg_col = mix(dbg_col, vec3(1.0), contour * 0.45);
			}
			dbg_col = mix(dbg_col, vec3(0.05, 0.05, 0.05), grid_line * 0.22);
			dbg_col = mix(dbg_col, vec3(1.0, 0.15, 0.95), edge_line);
		} else if (deck_debug_mode == 1) {
			if (h_C < 0.001) {
				dbg_col = mix(vec3(0.03, 0.10, 0.14), vec3(0.08, 0.22, 0.28), saturate(wetness));
			} else {
				float dn = saturate(h_C / 0.60);
				vec3 c_low = vec3(0.05, 0.35, 0.95);
				vec3 c_mid = vec3(0.05, 0.90, 0.85);
				vec3 c_hi = vec3(1.0, 0.95, 0.30);
				dbg_col = dn < 0.5 ? mix(c_low, c_mid, dn * 2.0) : mix(c_mid, c_hi, (dn - 0.5) * 2.0);
				float iso = 1.0 - smoothstep(0.03, 0.09, abs(fract(h_C * 10.0) - 0.5));
				dbg_col = mix(dbg_col, vec3(1.0), iso * 0.55);
			}
			dbg_col = mix(dbg_col, vec3(0.02, 0.02, 0.04), grid_line * 0.35);
		} else {
			if (h_C < 0.001) {
				discard;
			}
			float spd = length(flow_vel);
			float ang = atan(flow_vel.y, flow_vel.x);
			vec3 dir_col = 0.5 + 0.5 * cos(ang + vec3(0.0, 2.094, 4.188));
			vec2 flow_dir = spd > 0.05 ? (flow_vel / spd) : vec2(0.0, 1.0);
			float stripe = smoothstep(0.3, 0.85, sin(dot(v_local_xz, flow_dir) * 8.0 - deck_time * clamp(spd * 4.0, 2.0, 16.0)));
			dbg_col = dir_col * mix(0.25, 1.0, saturate(spd / 3.5)) * mix(0.65, 1.15, stripe);
			dbg_col = mix(dbg_col, vec3(0.04), grid_line * 0.25);
		}

		ALBEDO = vec3(0.0);
		METALLIC = 0.0;
		ROUGHNESS = 1.0;
		SPECULAR = 0.0;
		EMISSION = dbg_col / max(scene_exposure, 1e-5);
		FOG = vec4(0.0);
		v_foam_factor = 0.0;
		v_wet_film_only = 1.0;
		v_specular_scale = 0.0;
	} else {
		vec4 straight_point = scene_view_position(SCREEN_UV, INV_PROJECTION_MATRIX);
		vec3 up_view = normalize((VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
		vec3 ship_up_view = normalize((VIEW_MATRIX * MODEL_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz);

		float water_presence = smoothstep(0.0008, 0.0055, h_C);
		v_wet_film_only = 1.0 - water_presence;

		if (water_presence < 0.02) {
			if (straight_point.w == 0.0 || abs(dot(VERTEX - straight_point.xyz, ship_up_view)) > 0.09) {
				discard;
			}
		}

		float eta_C = topo_C.r + h_C;
		vec4 tp_W = textureLod(hull_topography, vec3(UV - vec2(texel.x, 0.0), ship_layer), 0.0);
		vec4 tp_E = textureLod(hull_topography, vec3(UV + vec2(texel.x, 0.0), ship_layer), 0.0);
		vec4 tp_N = textureLod(hull_topography, vec3(UV - vec2(0.0, texel.y), ship_layer), 0.0);
		vec4 tp_S = textureLod(hull_topography, vec3(UV + vec2(0.0, texel.y), ship_layer), 0.0);

		float h_W = textureLod(deck_state, vec3(UV - vec2(texel.x, 0.0), ship_layer), 0.0).r;
		float h_E = textureLod(deck_state, vec3(UV + vec2(texel.x, 0.0), ship_layer), 0.0).r;
		float h_N = textureLod(deck_state, vec3(UV - vec2(0.0, texel.y), ship_layer), 0.0).r;
		float h_S = textureLod(deck_state, vec3(UV + vec2(0.0, texel.y), ship_layer), 0.0).r;

		float eta_W = (tp_W.g > 0.45 && h_W > 0.0015) ? (tp_W.r + h_W) : (tp_W.r > eta_C ? eta_C : min(tp_W.r, eta_C));
		float eta_E = (tp_E.g > 0.45 && h_E > 0.0015) ? (tp_E.r + h_E) : (tp_E.r > eta_C ? eta_C : min(tp_E.r, eta_C));
		float eta_N = (tp_N.g > 0.45 && h_N > 0.0015) ? (tp_N.r + h_N) : (tp_N.r > eta_C ? eta_C : min(tp_N.r, eta_C));
		float eta_S = (tp_S.g > 0.45 && h_S > 0.0015) ? (tp_S.r + h_S) : (tp_S.r > eta_C ? eta_C : min(tp_S.r, eta_C));

		vec2 slope = vec2(
			(eta_E - eta_W) / max(2.0 * ship_cell_size.x, 0.02),
			(eta_S - eta_N) / max(2.0 * ship_cell_size.y, 0.02)
		) * water_presence;

		// Crossfade two short advection intervals so changing velocity cannot
		// stretch the texture in proportion to the entire simulation uptime.
		vec2 phase = fract(vec2(deck_time * 1.25) + vec2(0.0, 0.5));
		vec2 flow_uv1 = v_local_xz - flow_vel * (phase.x - 0.5) * 0.8;
		vec2 flow_uv2 = v_local_xz - flow_vel * (phase.y - 0.5) * 0.8;
		float blend_flow = abs(2.0 * phase.x - 1.0);
		if (num_cascades > 0 && water_presence > 0.01) {
			uint fine_idx = uint(max(num_cascades - 1, 0));
			float layer_id = spectrum_blend_states[fine_idx].x;
			float b_w = wave_frame_blends[fine_idx].x;
			vec2 rip1 = mix(textureLod(normals_a, vec3(flow_uv1 * 0.42, layer_id), 1.0).xy, textureLod(normals_b, vec3(flow_uv1 * 0.42, layer_id), 1.0).xy, b_w);
			vec2 rip2 = mix(textureLod(normals_a, vec3(flow_uv2 * 0.42, layer_id), 1.0).xy, textureLod(normals_b, vec3(flow_uv2 * 0.42, layer_id), 1.0).xy, b_w);
			float ripple_amp = smoothstep(0.003, 0.07, h_C) * (0.28 + 0.65 * turbulence) * normal_scale;
			slope += mix(rip1, rip2, blend_flow) * ripple_amp;
		}

		vec3 local_normal = normalize(vec3(-slope.x, 1.0, -slope.y));
		mat3 ship_basis = mat3(
			normalize(MODEL_MATRIX[0].xyz),
			normalize(MODEL_MATRIX[1].xyz),
			normalize(MODEL_MATRIX[2].xyz)
		);
		vec3 world_normal = normalize(ship_basis * local_normal);
		vec3 view_dir_world = normalize(CAMERA_POSITION_WORLD - v_world_pos);
		if (dot(world_normal, view_dir_world) < 0.0) {
			world_normal = -world_normal;
		}
		NORMAL = normalize((VIEW_MATRIX * vec4(world_normal, 0.0)).xyz);

		float no_v = saturate(dot(world_normal, view_dir_world));
		float surf_roughness = mix(
			mix(0.42, 0.065, wetness),
			clamp(clear_roughness + 0.14 * turbulence, 0.04, 0.32),
			water_presence
		);
		float sky_fresnel = rough_fresnel(no_v, surf_roughness, sky_reflection_f0);
		// st_C.a is the advected SWE foam concentration. A damp film does not foam.
		float air = saturate(st_C.a * foam_intensity * deck_foam_intensity) * smoothstep(0.003, 0.04, h_C);
		float tile = max(foam_detail_tile_size * 0.72, 0.01);
		float meters_per_pixel = 2.0 * max(-VERTEX.z, 0.01) / (abs(PROJECTION_MATRIX[1][1]) * VIEWPORT_SIZE.y);
		float lod = log2(max(meters_per_pixel * float(textureSize(foam_detail, 0).x) / tile, 1.0));
		float lace = mix(textureLod(foam_detail, flow_uv1 / tile, lod).r,
			textureLod(foam_detail, flow_uv2 / tile, lod).r, blend_flow);
		v_foam_factor = mix(air, smoothstep(0.9 - air, 1.1 - air, lace),
			0.7 * (1.0 - smoothstep(1.5, 5.5, lod))) * smoothstep(0.0, 0.18, air);

		vec3 behind = textureLod(scene_color, SCREEN_UV, 0.0).rgb;
		vec3 transmitted_radiance = behind;
		vec3 body_albedo = vec3(0.0);

		if (water_presence > 0.005) {
			vec3 refr_world = refract(-view_dir_world, world_normal, 1.0 / WATER_IOR);
			vec3 refr_view = (VIEW_MATRIX * vec4(refr_world, 0.0)).xyz;
			float est_path = clamp(h_C / max(abs(dot(refr_world, ship_basis[1])), 0.28), 0.0, 1.6);
			vec2 refr_uv = screen_project(VERTEX + refr_view * min(est_path * 0.75, 0.65), PROJECTION_MATRIX);
			vec2 offset = refr_uv - SCREEN_UV;
			vec2 room = mix(SCREEN_UV, vec2(1.0) - SCREEN_UV, step(vec2(0.0), offset));
			refr_uv = SCREEN_UV + sign(offset) * min(abs(offset), 0.45 * room);

			vec4 hit = scene_view_position(refr_uv, INV_PROJECTION_MATRIX);
			if (hit.w == 0.0 || dot(hit.xyz - VERTEX, ship_up_view) > 0.015) {
				refr_uv = SCREEN_UV;
				hit = straight_point;
			}
			vec3 refr_color = textureLod(scene_color, refr_uv, 0.0).rgb;
			float actual_path = hit.w > 0.0 ? clamp(distance(hit.xyz, VERTEX), h_C * 0.75, h_C * 2.4 + 0.08) : (h_C * 1.4);
			float vert_depth = hit.w > 0.0 ? clamp(dot(VERTEX - hit.xyz, up_view), h_C * 0.5, h_C * 1.8 + 0.06) : h_C;

			refr_color *= mix(1.0, 0.74, saturate(wetness * 0.8));

			if (hit.w > 0.0 && sky_sun_visibility > 0.0 && sky_sun_direction.y > 0.05) {
				vec3 hit_world = (INV_VIEW_MATRIX * vec4(hit.xyz, 1.0)).xyz;
				vec3 raw_n = (INV_VIEW_MATRIX * vec4(textureLod(scene_normal_roughness, refr_uv, 0.0).xyz * 2.0 - 1.0, 0.0)).xyz;
				vec3 hit_normal = safe_normalize_vec3(raw_n, ship_basis[1]);
				float meters_per_px = 2.0 * max(-hit.z, 0.01) / (abs(PROJECTION_MATRIX[1][1]) * VIEWPORT_SIZE.y);
				float caustics = underwater_caustic_factor(hit_world, hit_normal, vert_depth, normalize(sky_sun_direction), sky_sun_visibility, meters_per_px);
				float deck_focus = clamp(1.0 + ((eta_E + eta_W - 2.0 * eta_C) + (eta_S + eta_N - 2.0 * eta_C)) * (-12.0) * min(vert_depth, 0.45), 0.72, 1.60);
				refr_color *= mix(1.0, clamp(caustics, 0.5, 2.2) * deck_focus, smoothstep(0.008, 0.06, vert_depth));
			}

			vec3 clear_beam = water_absorption + water_scattering + WATER_MOLECULAR_SCATTERING;
			vec3 water_tr = exp(-clear_beam * (actual_path * 1.38) - (water_absorption + water_backscattering()) * (vert_depth * 0.85));
			vec3 water_col = water_body_albedo() * (1.0 - sky_fresnel) / max(1.0 - sky_reflection_f0, 0.1);
			body_albedo = water_col * (vec3(1.0) - water_tr) * water_presence;
			transmitted_radiance = refr_color * water_tr * (1.0 - sky_fresnel);
		}

		float wet_darken = mix(1.0, 0.66, saturate(wetness)) * (1.0 - sky_fresnel * saturate(wetness));
		vec3 final_transmitted = mix(behind * wet_darken, transmitted_radiance, water_presence);

		vec3 refl_dir = reflect(-view_dir_world, world_normal);
		vec3 refl_color = sample_water_sky(refl_dir, surf_roughness);
		if (screen_space_reflections_enabled) {
			vec3 refl_view = (VIEW_MATRIX * vec4(refl_dir, 0.0)).xyz;
			vec3 ssr = find_reflected_scene(VERTEX, refl_view, PROJECTION_MATRIX, INV_PROJECTION_MATRIX);
			if (ssr.z > 0.0) {
				vec3 ssr_col = textureLod(scene_color, ssr.xy, clamp(surf_roughness * 4.0, 0.0, 3.0)).rgb;
				refl_color = mix(refl_color, ssr_col, ssr.z);
			}
		}
		float refl_weight = saturate(sky_reflection_strength * sky_fresnel * mix(saturate(wetness), 1.0, water_presence));

		ALBEDO = mix(body_albedo, foam_color.rgb, v_foam_factor);
		METALLIC = 0.0;
		ROUGHNESS = mix(surf_roughness, foam_roughness, v_foam_factor);
		SPECULAR = 0.0;
		EMISSION = (final_transmitted + refl_color * refl_weight) * (1.0 - v_foam_factor) / max(scene_exposure, 1e-5);
		FOG = aerial_perspective_enabled ? aerial_perspective_fog(v_world_pos) : vec4(0.0);
		v_specular_scale = sun_specular_strength * (1.0 - v_foam_factor) * mix(saturate(wetness) * 0.75, 1.0, water_presence);
	}
}

void light() {
	float no_l = dot(NORMAL, LIGHT);
	vec3 up = (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
	float light_height = max(dot(up, LIGHT), 0.0);
	float body_light = light_height * (1.0 - fresnel_dielectric(light_height, 1.0 / WATER_IOR)) / max(1.0 - sky_reflection_f0, 0.1);
	float foam_light = max(no_l + FOAM_WRAP, 0.0) / (1.0 + FOAM_WRAP)
		+ FOAM_TRANSMISSION * pow(max(dot(-VIEW, LIGHT), 0.0), FOAM_TRANSMISSION_POWER);
	vec3 lit = LIGHT_COLOR * ATTENUATION;
	DIFFUSE_LIGHT += lit * mix(body_light * (1.0 - v_wet_film_only), foam_light, v_foam_factor) / PI;
	if (no_l > 0.0 && v_specular_scale > 0.0) {
		SPECULAR_LIGHT += lit * (no_l / PI) * water_specular_brdf(NORMAL, VIEW, LIGHT, ROUGHNESS) * v_specular_scale;
	}
}
