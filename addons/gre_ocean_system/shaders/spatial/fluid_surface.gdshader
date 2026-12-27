// Screen-Space Fluid Rendering (SSFR) 3D free-surface liquid shader for the local
// Narrow-Band GPU MLS-MPM hull-water solver. One draw per depth layer,
// back to front, tested against the hull, deck and already rendered ocean.
shader_type spatial;
// Test each optical layer at its reconstructed depth. fluid_depth.gdshader
// commits only solid coverage after both transparent passes.
render_mode cull_disabled, depth_draw_never;

#define FOAM_WRAP 0.65
#define FOAM_TRANSMISSION 0.72
#define FOAM_TRANSMISSION_POWER 3.5

// Columns = front / rear. Rows = premultiplied surface / fitted gradients.
uniform sampler2D fluid_surface_map : filter_nearest, repeat_disable;
uniform bool rear_sheet = false;
uniform float sheet_gap;
uniform sampler2D contact_map : filter_linear, repeat_disable;
uniform vec3 contact_grid; // world XZ of first column, spacing (m)
uniform sampler2D interaction_foam_map : filter_linear_mipmap, repeat_enable;
uniform vec2 interaction_foam_offset;
uniform sampler2D interaction_flow_map : filter_linear, repeat_enable;
uniform float sheet_aeration = 1.0;
uniform float fluid_time = 0.0;
// 1 X-ray, 2 normals, 3 depth, 4 raw splats, 5 rear only, 6 overlap.
uniform int fluid_debug_mode = 0;

varying float v_foam_factor;
varying float v_specular_scale;
varying vec3 v_view;
varying float v_sheet_backlit;

#include "res://addons/gre_ocean_system/shaders/spatial/ocean_surface_optics.gdshaderinc"

#include "res://addons/gre_ocean_system/shaders/spatial/foam_coverage.gdshaderinc"

vec3 view_pos_at_depth(vec2 uv, float z_lin, mat4 inv_proj) {
	vec2 ndc = uv * 2.0 - 1.0;
	vec4 near_clip = inv_proj * vec4(ndc, 1.0, 1.0);
	vec3 near_view = near_clip.xyz / near_clip.w;
	return near_view * (z_lin / max(-near_view.z, 1e-5));
}

// Depth-aware bilinear upsampling. The rear sheet at one texel can be the
// front sheet next door. Regroup the four rays before interpolating, so an
// occluding droplet never produces a fictitious surface halfway to the hull.
float surface_depth(vec4 s) {
	return s.w > 0.0005 ? s.x / s.w : 1e6;
}

vec4 resolve_sheet(vec2 uv, out vec4 gradient, out vec2 behind) {
	ivec2 size = textureSize(fluid_surface_map, 0) / 2;
	vec2 pixel = uv * vec2(size) - 0.5;
	ivec2 base = ivec2(floor(pixel));
	vec2 f = fract(pixel);
	vec4 weights = vec4(1.0 - f.x, f.x, 1.0 - f.x, f.x) * vec4(1.0 - f.y, 1.0 - f.y, f.y, f.y);
	ivec2 coords[4];
	vec4 front[4];
	vec4 back[4];
	float z0 = 1e6;
	behind = vec2(0.0);
	gradient = vec4(0.0);
	for (int i = 0; i < 4; ++i) {
		coords[i] = clamp(base + ivec2(i % 2, i / 2), ivec2(0), size - 1);
		front[i] = texelFetch(fluid_surface_map, coords[i], 0);
		z0 = min(z0, surface_depth(front[i]));
	}
	if (z0 > 1e5) return vec4(0.0);
	float split = z0 + sheet_gap * 0.55;
	float z1 = 1e6;
	for (int i = 0; i < 4; ++i) {
		back[i] = texelFetch(fluid_surface_map, coords[i] + ivec2(size.x, 0), 0);
		float z = surface_depth(front[i]);
		z1 = min(z1, z > split ? z : surface_depth(back[i]));
	}
	if (rear_sheet && z1 > 1e5) return vec4(0.0);

	vec4 sum = vec4(0.0);
	for (int i = 0; i < 4; ++i) {
		bool near_hit = surface_depth(front[i]) <= split;
		vec4 far_tap = near_hit ? back[i] : front[i];
		bool far_hit = z1 < 1e5 && abs(surface_depth(far_tap) - z1) < sheet_gap * 0.55;
		if (far_hit) behind += far_tap.xw * weights[i];
		if (rear_sheet ? far_hit : near_hit) {
			vec4 tap = rear_sheet ? far_tap : front[i];
			ivec2 at = coords[i] + ivec2(rear_sheet && near_hit ? size.x : 0, size.y);
			gradient += texelFetch(fluid_surface_map, at, 0) * (tap.w * weights[i]);
			sum += tap * weights[i];
		}
	}
	if (behind.y > 0.0) behind.x /= behind.y;
	if (sum.w < 0.001) return vec4(0.0);
	gradient /= sum.w;
	return vec4(sum.x / sum.w, sum.y, sum.z / sum.w, sum.w);
}

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	if (fluid_debug_mode == 5 && !rear_sheet) discard;
	if (fluid_debug_mode != 0 && fluid_debug_mode != 5 && rear_sheet) discard;
	vec4 gradient;
	vec2 behind;
	vec4 surf = resolve_sheet(SCREEN_UV, gradient, behind);
	float z_fluid = surf.r;
	float thickness = surf.g;
	float spray_factor = surf.b;
	float coverage = surf.a;

	if (coverage < 0.012 || z_fluid <= 0.12 || thickness < 0.00015) {
		discard;
	}

	float z_scene = scene_view_depth(SCREEN_UV, INV_PROJECTION_MATRIX);
	if (z_scene > 0.0 && z_fluid > z_scene + 0.01) {
		discard;
	}

	vec3 p_view = view_pos_at_depth(SCREEN_UV, z_fluid, INV_PROJECTION_MATRIX);
	vec4 clip_pos = PROJECTION_MATRIX * vec4(p_view, 1.0);
	DEPTH = clamp(clip_pos.z / clip_pos.w, 0.0, 1.0);

	// Differentiate the perspective ray times the fitted linear depth.
	// Reconstruct in view space at full resolution without differencing
	// unrelated depths on opposite sides of an occlusion.
	vec2 dims = vec2(textureSize(fluid_surface_map, 0)) * 0.5;
	vec2 pixel_span = 2.0 * z_fluid / (dims * abs(vec2(PROJECTION_MATRIX[0][0], PROJECTION_MATRIX[1][1])));
	vec3 ray = p_view / z_fluid;
	vec3 tangent_x = vec3(pixel_span.x, 0.0, 0.0) + ray * gradient.x;
	vec3 tangent_y = vec3(0.0, -pixel_span.y, 0.0) + ray * gradient.y;
	vec3 n_view = normalize(cross(tangent_y, tangent_x));
	vec2 rim = vec2(-gradient.z, gradient.w);
	n_view = normalize(n_view + vec3(rim * 0.32, 0.0));
	float rear_coverage = behind.y;
	if (z_scene > 0.0) rear_coverage *= smoothstep(0.0, 0.12, z_scene - behind.x + 0.01);

	vec3 world_pos = (INV_VIEW_MATRIX * vec4(p_view, 1.0)).xyz;
	vec3 world_normal = normalize((INV_VIEW_MATRIX * vec4(n_view, 0.0)).xyz);

	// The particle solver has already inverted horizontal wave displacement.
	// Follow that same rest position across the toe of the sheet, including
	// the interactive wave that advanced after the particle step.
	float cell = max(contact_grid.z, 0.001);
	vec2 column = (world_pos.xz - contact_grid.xy) / cell;
	vec4 contact = textureLod(contact_map, (column + 0.5) / vec2(textureSize(contact_map, 0)), 0.0);
	vec2 rest = world_pos.xz + contact.xy;
	vec3 wake = vec3(0.0);
	vec2 foam_band = vec2(0.0);
	vec2 foam_velocity = vec2(0.0);
	if (interaction_enabled) {
		vec2 off = abs(rest - interaction_window.xy) / interaction_window.z;
		float fade = 1.0 - smoothstep(0.8, 1.0, max(off.x, off.y));
		wake = textureLod(interaction_map, rest * interaction_window.w, 0.0).xyz * fade;
		foam_velocity = textureLod(interaction_flow_map, (rest - interaction_foam_offset) * interaction_window.w, 0.0).xy;
		foam_band = textureLod(interaction_foam_map, (rest - interaction_foam_offset) * interaction_window.w, 0.0).xy * fade;
	}
	// The sheet was attached before the ocean step. Span both heights
	// when the wave moves through the sheet within a single tick.
	float clearance = world_pos.y - (water_level + contact.z + max(wake.x, contact.w));
	float foot = (1.0 - smoothstep(0.0, 1.22 * cell, clearance)) * (1.0 - smoothstep(0.64, 0.97, spray_factor));
	if (num_cascades > 0) {
		uint fine_idx = uint(num_cascades - 1);
		vec2 w_uv = (world_pos.xz + vec2(world_pos.y * 0.55, -fluid_time * 0.65)) * 0.36;
		vec2 rip = cascade_slope(fine_idx, w_uv / max(map_scales[fine_idx].xy, vec2(1e-6)), 1.0);
		vec3 rip_world = vec3(-rip.x, 0.0, -rip.y) * (0.22 * normal_scale * (1.0 - spray_factor * 0.5));
		world_normal = normalize(world_normal + rip_world);
	}
	// Blend the contact with the same natural history and wake mask as the ocean.
	vec4 contact_foam = surface_foam(natural_whitecaps(rest, vec2(0.0), vec2(0.0), 0.0), foam_band, foam_velocity);
	if (foot > 0.0) {
		vec2 slope = wake.yz;
		for (uint i = 0u; i < uint(min(num_cascades, fragment_cascade_limit)); ++i) {
			slope += cascade_slope(i, rest, 0.0);
		}
		vec3 sea_normal = normalize(vec3(-slope.x * normal_scale, 1.0, -slope.y * normal_scale));
		if (dot(world_normal, sea_normal) < 0.0) sea_normal = -sea_normal;
		world_normal = normalize(mix(world_normal, sea_normal, foot * 0.86));
	}
	n_view = normalize((VIEW_MATRIX * vec4(world_normal, 0.0)).xyz);
	vec3 view_dir_world = normalize(CAMERA_POSITION_WORLD - world_pos);
	if (dot(world_normal, view_dir_world) < 0.0) {
		world_normal = -world_normal;
		n_view = -n_view;
	}
	NORMAL = n_view;
	v_view = normalize(-p_view);

	if (fluid_debug_mode > 0) {
		vec3 dbg_col = vec3(0.0);
		if (fluid_debug_mode == 1 || fluid_debug_mode == 5) {
			float tn = saturate(thickness / 0.65);
			vec3 sheet_col = mix(vec3(0.08, 0.35, 0.95), vec3(0.10, 0.92, 0.98), tn);
			vec3 spray_col = mix(vec3(1.0, 0.42, 0.08), vec3(1.0, 0.96, 0.60), tn);
			dbg_col = mix(sheet_col, spray_col, saturate(spray_factor));
			float edge_rim = 1.0 - smoothstep(0.06, 0.38, coverage);
			dbg_col = mix(dbg_col, vec3(1.0, 0.25, 0.90), edge_rim * 0.55);
		} else if (fluid_debug_mode == 6) {
			dbg_col = mix(vec3(0.04, 0.78, 0.94), vec3(1.0, 0.48, 0.04), smoothstep(0.04, 0.42, rear_coverage));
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
		ALPHA = 1.0;
		v_sheet_backlit = 0.0;
		v_specular_scale = 0.0;
	} else {
		float no_v = saturate(dot(world_normal, view_dir_world));
		// Resolve the bubbly edge at the pixel footprint. Dense cores stay
		// translucent while thinner, fragmented tips scatter more light.
		float meters_per_px = 2.0 * z_fluid / max(abs(PROJECTION_MATRIX[1][1]) * VIEWPORT_SIZE.y, 1.0);
		float tile = max(foam_detail_tile_size, 0.01);
		float lod = log2(max(meters_per_px * float(textureSize(foam_detail, 0).x) / tile, 1.0));
		// Project on all three planes. A single oblique projection collapses
		// vertical sheets into long parallel stripes at some bow angles.
		vec3 weights = world_normal * world_normal;
		weights *= weights;
		weights /= max(dot(weights, vec3(1.0)), 1e-5);
		vec3 uvw = world_pos / tile;
		vec3 pattern = vec3(textureLod(foam_detail, uvw.yz, lod).r,
			textureLod(foam_detail, uvw.xz, lod).r,
			textureLod(foam_detail, uvw.xy, lod).r);
		float lace = dot(pattern, weights);
		float aeration = (0.94 * spray_factor + 0.04) * mix(0.58, 1.0, smoothstep(0.0, 0.11, thickness));
		float air = saturate(foam_intensity * sheet_aeration * max(aeration, contact_foam.g * sqrt(foot)));
		float bubbles = smoothstep(0.91 - air, 1.09 - air, lace);
		float foam = mix(air, bubbles, 0.68 * (1.0 - smoothstep(1.5, 5.5, lod))) * smoothstep(0.0, 0.12, air);
		if (foot > 0.0) {
			vec2 amount = clamp(contact_foam.rg * foam_intensity, vec2(0.0), vec2(1.0));
			float sea_lod = max(0.0, lod - log2(max(no_v, 0.18)));
			float sea_weight = foam_area_flow(rest, sea_lod, amount, contact_foam.ba).x * foam_opacity(amount.x, amount.y);
			foam = mix(foam, sea_weight, foot);
		}
		float sheet_roughness = mix(clamp(clear_roughness + 0.09, 0.09, 0.28), foam_roughness, foam);
		float sky_fresnel = rough_fresnel(no_v, sheet_roughness, sky_reflection_f0);

		float contact_fade = z_scene > 0.0 ? smoothstep(0.0, 0.12, z_scene - z_fluid + 0.01) : 1.0;
		float edge_solid = smoothstep(0.14, 0.68, coverage);
		// Entrained air tears the thin rim into a lace pattern. Keep thick
		// continuous water and isolated ballistic droplets unaffected.
		float edge_noise = textureLod(foam_detail, (uvw.xz + uvw.y * vec2(0.38, -0.72)) * 2.7, lod + 1.4).r;
		float breakup = 4.0 * coverage * (1.0 - coverage) * air;
		float edge_cov = saturate(coverage + (edge_noise - 0.5) * breakup * 0.60);
		float sheet_presence = smoothstep(0.0, 1.0, edge_cov) * contact_fade;
		// Thin isolated droplets share a pixel with air.
		// Keep their rims translucent beside the full-resolution fine spray.
		float isolated = smoothstep(0.64, 0.98, spray_factor) * (1.0 - smoothstep(0.008, 0.045, thickness));
		sheet_presence *= 1.0 - 0.62 * isolated;
		// Let the actual sea supply the last part of the transition.
		sheet_presence *= 1.0 - foot * 0.76;
		if (sheet_presence < 0.01) discard;

		// The screen copy precedes the transparent ocean. Refract only nearby
		// opaque hits. Over open water transmit the already drawn framebuffer.
		vec3 refr_world = refract(-view_dir_world, world_normal, 1.0 / WATER_IOR);
		vec3 refr_view = (VIEW_MATRIX * vec4(refr_world, 0.0)).xyz;
		vec2 refr_uv = screen_project(p_view + refr_view * (clamp(thickness * 0.75, 0.02, 0.55) * edge_solid), PROJECTION_MATRIX);
		vec2 offset = refr_uv - SCREEN_UV;
		vec2 room = mix(SCREEN_UV, vec2(1.0) - SCREEN_UV, step(vec2(0.0), offset));
		refr_uv = SCREEN_UV + sign(offset) * min(abs(offset), 0.45 * room);

		float refr_scene_z = scene_view_depth(refr_uv, INV_PROJECTION_MATRIX);
		float hit = step(z_fluid, refr_scene_z) * (1.0 - smoothstep(0.4, 2.0, refr_scene_z - z_fluid));
		// The opaque screen copy predates both water layers. Where the
		// rear sheet is present, transmit its already blended radiance.
		if (!rear_sheet) hit *= 1.0 - smoothstep(0.0, 1.0, rear_coverage);
		vec3 refr_color = textureLod(scene_color, refr_uv, 0.0).rgb;

		float eff_thick = clamp(thickness * 1.15, 0.005, 1.8);
		vec3 clear_beam = water_absorption + water_scattering + WATER_MOLECULAR_SCATTERING;
		vec3 water_tr = exp(-clear_beam * eff_thick);
		vec3 water_col = water_body_albedo() * (1.0 - sky_fresnel) / max(1.0 - sky_reflection_f0, 0.1);
		vec3 body_albedo = water_col * (vec3(1.0) - water_tr);
		vec3 refl_dir = reflect(-view_dir_world, world_normal);
		vec3 refl_color = sample_water_sky(refl_dir, sheet_roughness);
		float refl_weight = saturate(sky_reflection_strength * sky_fresnel);
		vec3 transmitted = refr_color * water_tr * (1.0 - sky_fresnel) * hit;
		// Source-over blending has scalar transmittance. Divide the reflected,
		// scattered and refracted contributions by opacity exactly once.
		float through = (1.0 - foam) * (1.0 - sky_fresnel) * (1.0 - hit);
		float opacity = max(1.0 - through * dot(water_tr, vec3(0.333333)), 0.04);
		float clear_weight = (1.0 - foam) / opacity;
		ALPHA = sheet_presence * opacity;
		ALBEDO = mix(body_albedo, foam_color.rgb, foam) / opacity;
		METALLIC = 0.0;
		ROUGHNESS = sheet_roughness;
		SPECULAR = 0.0;
		EMISSION = (transmitted + refl_color * refl_weight) * clear_weight / max(scene_exposure, 1e-5);
		FOG = aerial_perspective_enabled ? aerial_perspective_fog(world_pos) : vec4(0.0);

		v_foam_factor = foam;
		v_sheet_backlit = exp(-eff_thick * 0.9) * (1.0 - foam);
		v_specular_scale = sun_specular_strength * clear_weight;
	}
}

void light() {
	float no_l = dot(NORMAL, LIGHT);
	vec3 up = (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
	float light_height = max(dot(up, LIGHT), 0.0);
	float body_light = light_height * (1.0 - fresnel_dielectric(light_height, 1.0 / WATER_IOR)) / max(1.0 - sky_reflection_f0, 0.1);
	float back_scatter = FOAM_TRANSMISSION * pow(max(dot(-v_view, LIGHT), 0.0), FOAM_TRANSMISSION_POWER);
	float foam_light = max(no_l + FOAM_WRAP, 0.0) / (1.0 + FOAM_WRAP) + back_scatter;
	vec3 lit = LIGHT_COLOR * ATTENUATION;
	DIFFUSE_LIGHT += lit * (mix(body_light, foam_light, v_foam_factor) + back_scatter * v_sheet_backlit * 0.35) / PI;
	if (no_l > 0.0 && v_specular_scale > 0.0) {
		SPECULAR_LIGHT += lit * (no_l / PI) * water_specular_brdf(NORMAL, v_view, LIGHT, ROUGHNESS) * v_specular_scale;
	}
}
