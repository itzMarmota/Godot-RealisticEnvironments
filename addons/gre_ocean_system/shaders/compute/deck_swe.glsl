#[compute]
#version 460
/*
 * Ship-local 2.5D non-inertial Shallow Water Equations solver (GREOceanDeckWater).
 *
 * Solves green-water wave overtopping, multi-level deck sloshing, obstacle diffraction
 * (cannons, masts, hatches, cabin bulkheads, thwarts), dynamic deck wetting and
 * scupper/gunwale drainage in each active ship's moving reference frame:
 *   - Audusse et al. (2004) well-balanced hydrostatic reconstruction + Rusanov flux
 *     (unconditionally positivity-preserving under CFL, exact lake-at-rest across vertical
 *     steps, automatic reflecting walls and gunwale spillovers).
 *   - 6-DOF non-inertial ship forces: tilted gravity, linear surge/heave/sway acceleration,
 *     Euler angular acceleration, centrifugal and Coriolis forces, plus Manning wood drag.
 *   - Live multi-cascade FFT + interactive ocean wave sampling along the hull perimeter
 *     with Bernoulli/Wagner slamming run-up, and closed-loop overboard drainage feedback
 *     into GREOceanInteraction.
 */

#include "interaction_common.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

struct DeckShip {
	mat4 local_to_world;
	mat4 world_to_local;
	vec4 grid_params;          // [bounds_min.x, bounds_min.z, dx, dz]
	vec4 hull_params;          // [draft, hull_bottom_min, self_bailing, strength]
	vec4 body_linear_vel;      // [world vx, vy, vz, com_local.y]
	vec4 body_angular_local;   // [local wx, wy, wz, com_local.x]
	vec4 body_accel_local;     // [local (g - a_com).xyz, com_local.z]
	vec4 body_ang_accel_local; // [local alpha.xyz, clear_state_flag]
	vec4 water_vel_world;      // [ambient water vx, 0, vz, unused]
};

layout(std430, set = 0, binding = 0) restrict readonly buffer DeckShipBuffer {
	DeckShip ships[];
};

// Static baked topography per ship layer: R = B(x,z), G = inside_mask, B = hull_bottom, A = rim_y.
layout(rgba32f, set = 0, binding = 1) restrict readonly uniform image2DArray topo_img;
// Conserved SWE state: R = h (m), G = hu (m^2/s), B = hv (m^2/s), A = foam.
layout(rgba32f, set = 0, binding = 2) restrict readonly uniform image2DArray state_in;
layout(rgba32f, set = 0, binding = 3) restrict writeonly uniform image2DArray state_out;
// Auxiliary surface state: R = wetness (0..1), G = turbulence, B = smooth u, A = smooth v.
layout(rgba16f, set = 0, binding = 4) restrict readonly uniform image2DArray aux_in;
layout(rgba16f, set = 0, binding = 5) restrict writeonly uniform image2DArray aux_out;
// Overboard drainage deposits into GREOceanInteraction: [2*idx] = foam_x1024, [2*idx+1] = impulse_x1024.
layout(std430, set = 0, binding = 6) restrict buffer FeedbackBuffer {
	int interaction_feedback[];
};
// GREOceanInteraction.state_buffer (input half, then output half of h + i dh/dt).
layout(std430, set = 0, binding = 7) restrict readonly buffer InteractionStateBuffer {
	vec2 interaction_state[];
};
// 3D airborne bow-sheet re-entry intake per cell: 4 fixed-point (x1024) ints [dh, dhu, dhv, dfoam_mass].
layout(std430, set = 0, binding = 8) restrict buffer DeckIntakeBuffer {
	int deck_intake[];
};
struct WaterfallSource {
	vec4 pos_flux; // xyz = world spout pos, w = volume flux (m^3)
	vec4 vel_foam; // xyz = world launch vel, w = foam concentration
};
// Overboard scupper and gunwale waterfall emitters consumed each tick by fluid_sim.glsl.
layout(std430, set = 0, binding = 9) restrict buffer WaterfallEmitBuffer {
	uvec4 waterfall_count;
	WaterfallSource waterfall_sources[];
};
const uint MAX_WATERFALL_SOURCES = 1024u;

layout(push_constant) restrict readonly uniform PushConstants {
	float dt;
	uint substep_index;
	uint substep_count;
	uint cascade_count;
	float water_level;
	float drift_x;
	float drift_z;
	int inter_origin_x;
	int inter_origin_z;
	int inter_map_size;
	float inter_cell_size;
	uint active_ship_count;
};

#define OCEAN_SAMPLING_SET 1
#define OCEAN_CASCADE_BUFFER_BINDING 0
#define OCEAN_DISPLACEMENT_A_BINDING 1
#define OCEAN_DISPLACEMENT_B_BINDING 2
#include "ocean_sampling.glslinc"

const float EPS_H = 0.0025;
const float DRY_H = 1e-5;
const float MAX_DEPTH = 0.65;
const float MANNING_CF = 0.016;
const float SCUPPER_COEFF = 0.42;
const float BILGE_BAIL_RATE = 0.018;
const float FOAM_DECAY_RATE = 1.15;
const float WETNESS_DRY_RATE = 0.085;

vec2 desingularize_vel(float h, vec2 hu, float max_speed) {
	if (h <= DRY_H) {
		return vec2(0.0);
	}
	float h2 = h * h;
	float h4 = h2 * h2;
	float eps4 = EPS_H * EPS_H * EPS_H * EPS_H;
	vec2 u = (1.41421356 * h * hu) / sqrt(h4 + max(h4, eps4));
	float spd = length(u);
	return spd > max_speed ? u * (max_speed / spd) : u;
}

float sample_interaction_height(vec2 world_xz) {
	if (inter_map_size <= 0 || inter_cell_size <= 0.0) {
		return 0.0;
	}
	float window_half = 0.5 * float(inter_map_size) * inter_cell_size;
	vec2 window_center = (vec2(inter_origin_x, inter_origin_z) + 0.5 * float(inter_map_size)) * inter_cell_size;
	vec2 rel = abs(world_xz - window_center) / max(window_half, 1e-3);
	float edge = max(rel.x, rel.y);
	if (edge >= 1.0) {
		return 0.0;
	}
	float fade = 1.0 - smoothstep(0.8, 1.0, edge);
	ivec2 cell = ivec2(floor(world_xz / inter_cell_size));
	ivec2 origin = ivec2(inter_origin_x, inter_origin_z);
	ivec2 texel = cell & (inter_map_size - 1);
	if (interaction_cell(texel, origin, inter_map_size) != cell) {
		return 0.0;
	}
	uint count = uint(inter_map_size * inter_map_size);
	float raw_h = interaction_state[count + uint(texel.y * inter_map_size + texel.x)].x;
	return 2.0 * tanh(raw_h * 0.5) * fade;
}

void deposit_ocean_feedback(vec2 world_xz, float foam_add, float impulse_add) {
	if (inter_map_size <= 0 || inter_cell_size <= 0.0) {
		return;
	}
	ivec2 cell = ivec2(floor(world_xz / inter_cell_size));
	ivec2 origin = ivec2(inter_origin_x, inter_origin_z);
	ivec2 texel = cell & (inter_map_size - 1);
	if (interaction_cell(texel, origin, inter_map_size) != cell) {
		return;
	}
	uint idx = uint(texel.y * inter_map_size + texel.x) * 2u;
	int f_fixed = int(clamp(foam_add, 0.0, 0.5) * 1024.0);
	int i_fixed = int(clamp(impulse_add, -1.5, 1.5) * 1024.0);
	if (f_fixed > 0) {
		atomicAdd(interaction_feedback[idx], f_fixed);
	}
	if (i_fixed != 0) {
		atomicAdd(interaction_feedback[idx + 1u], i_fixed);
	}
}

// Evaluates the outside sea elevation (in ship-local Y) and ghost overtopping state
// right outside the hull skin at grid cell (gx, gz).
vec4 evaluate_sea_ghost(
	DeckShip ship,
	ivec2 gpos,
	ivec2 grid_size,
	int layer,
	float rim_b,
	float max_speed,
	out float sea_y_local,
	out vec2 n_out_world_xz,
	out vec2 p_world_xz
) {
	float dx = ship.grid_params.z;
	float dz = ship.grid_params.w;
	vec2 local_xz = ship.grid_params.xy + (vec2(gpos) + 0.5) * vec2(dx, dz);

	// Outward hull normal in ship-local XZ from 3x3 inside_mask gradient.
	float in_w = imageLoad(topo_img, ivec3(max(gpos.x - 1, 0), gpos.y, layer)).g;
	float in_e = imageLoad(topo_img, ivec3(min(gpos.x + 1, grid_size.x - 1), gpos.y, layer)).g;
	float in_n = imageLoad(topo_img, ivec3(gpos.x, max(gpos.y - 1, 0), layer)).g;
	float in_s = imageLoad(topo_img, ivec3(gpos.x, min(gpos.y + 1, grid_size.y - 1), layer)).g;
	vec2 grad_in = vec2((in_e - in_w) / max(dx, 1e-3), (in_s - in_n) / max(dz, 1e-3));
	float gl = length(grad_in);
	vec2 n_out_local = gl > 1e-4 ? (-grad_in / gl) : normalize(local_xz + vec2(1e-5, 0.0));

	vec3 p_local = vec3(local_xz.x, rim_b, local_xz.y);
	vec3 p_world = (ship.local_to_world * vec4(p_local, 1.0)).xyz;
	p_world_xz = p_world.xz;
	vec3 n_out_w3 = mat3(ship.local_to_world) * vec3(n_out_local.x, 0.0, n_out_local.y);
	float nw_len = length(n_out_w3.xz);
	n_out_world_xz = nw_len > 1e-4 ? (n_out_w3.xz / nw_len) : vec2(0.0, -1.0);

	vec2 rest_xz = ocean_invert_horizontal_displacement(p_world.xz);
	vec3 wave_disp;
	vec3 wave_vel;
	ocean_sample_displacement_and_velocity(rest_xz, wave_disp, wave_vel);
	float sea_y_world = water_level + wave_disp.y + sample_interaction_height(p_world.xz);

	// Hull point kinematics and Wagner/Bernoulli slamming wave run-up along the outer planks.
	vec3 com_local = vec3(ship.body_angular_local.w, ship.body_linear_vel.w, ship.body_accel_local.w);
	vec3 v_point_world = ship.body_linear_vel.xyz + mat3(ship.local_to_world) * cross(ship.body_angular_local.xyz, p_local - com_local);
	vec3 v_water_world = vec3(drift_x, 0.0, drift_z) + wave_vel;
	vec3 v_rel = v_point_world - v_water_world;

	float keel_world_y = (ship.local_to_world * vec4(local_xz.x, ship.hull_params.y, local_xz.y, 1.0)).y;
	float submergence = clamp((sea_y_world - keel_world_y) / max(ship.hull_params.x, 0.15), 0.0, 1.6);
	float v_push = max(dot(v_rel.xz, n_out_world_xz), 0.0);
	float v_plunge = max(-v_rel.y, 0.0);
	float v_impact = v_push + 0.85 * v_plunge;
	float strength = ship.hull_params.w;
	float runup = min((v_impact * v_impact / 19.62) * 0.34 * submergence * strength, 1.15);

	vec3 sea_eff_world = vec3(p_world.x, sea_y_world + runup, p_world.z);
	sea_y_local = (ship.world_to_local * vec4(sea_eff_world, 1.0)).y;

	float head = (sea_y_local - rim_b) * min(strength, 1.5);
	if (head <= 0.005 || strength <= 0.0) {
		return vec4(0.0);
	}
	float h_ghost = min(head * 0.68, 0.46);
	vec2 v_in_local = -(mat3(ship.world_to_local) * v_rel).xz;
	vec2 u_in = -n_out_local * (0.72 * sqrt(9.81 * h_ghost)) + 0.42 * v_in_local;
	// Ensure overtopping momentum points inward over the gunwale.
	float inward = dot(u_in, -n_out_local);
	if (inward < 0.18) {
		u_in += (-n_out_local) * (0.18 - inward);
	}
	float spd = length(u_in);
	if (spd > max_speed) {
		u_in *= max_speed / spd;
	}
	float crest_foam = clamp(0.20 + 0.045 * v_impact + 0.42 * h_ghost, 0.16, 0.68);
	return vec4(h_ghost, h_ghost * u_in.x, h_ghost * u_in.y, crest_foam);
}

// 1D Audusse hydrostatic reconstruction + Rusanov numerical flux along X (axis 0) or Z (axis 1).
// Returns vec4(flux_h, flux_hu, flux_hv, flux_foam), and writes reconstructed depths h_L_star, h_R_star.
vec4 rusanov_flux(
	float b_L, vec4 s_L, vec2 u_L,
	float b_R, vec4 s_R, vec2 u_R,
	float gy, int axis,
	out float h_L_star, out float h_R_star
) {
	float b_star = max(b_L, b_R);
	h_L_star = max(0.0, b_L + s_L.x - b_star);
	h_R_star = max(0.0, b_R + s_R.x - b_star);
	if (h_L_star <= DRY_H && h_R_star <= DRY_H) {
		return vec4(0.0);
	}

	float un_L = axis == 0 ? u_L.x : u_L.y;
	float un_R = axis == 0 ? u_R.x : u_R.y;

	vec3 U_L = vec3(h_L_star, h_L_star * u_L.x, h_L_star * u_L.y);
	vec3 U_R = vec3(h_R_star, h_R_star * u_R.x, h_R_star * u_R.y);

	float p_L = 0.5 * gy * h_L_star * h_L_star;
	float p_R = 0.5 * gy * h_R_star * h_R_star;

	vec3 F_L = axis == 0
		? vec3(h_L_star * u_L.x, h_L_star * u_L.x * u_L.x + p_L, h_L_star * u_L.x * u_L.y)
		: vec3(h_L_star * u_L.y, h_L_star * u_L.x * u_L.y, h_L_star * u_L.y * u_L.y + p_L);
	vec3 F_R = axis == 0
		? vec3(h_R_star * u_R.x, h_R_star * u_R.x * u_R.x + p_R, h_R_star * u_R.x * u_R.y)
		: vec3(h_R_star * u_R.y, h_R_star * u_R.x * u_R.y, h_R_star * u_R.y * u_R.y + p_R);

	float s_max = max(abs(un_L) + sqrt(gy * h_L_star), abs(un_R) + sqrt(gy * h_R_star));
	vec3 flux = 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L);
	// Upwind passive scalar transport for whitewater foam concentration.
	float foam_flux = flux.x >= 0.0 ? flux.x * s_L.w : flux.x * s_R.w;
	return vec4(flux, foam_flux);
}

void main() {
	ivec3 gid = ivec3(gl_GlobalInvocationID);
	ivec3 grid_dim = imageSize(topo_img);
	if (gid.x >= grid_dim.x || gid.y >= grid_dim.y || uint(gid.z) >= active_ship_count) {
		return;
	}
	int layer = gid.z;
	DeckShip ship = ships[layer];
	int intake_base = ((layer * grid_dim.y + gid.y) * grid_dim.x + gid.x) * 4;

	// Newly assigned ship slot: start clean and dry on substep 0.
	if (substep_index == 0u && ship.body_ang_accel_local.w > 0.5) {
		deck_intake[intake_base] = 0;
		deck_intake[intake_base + 1] = 0;
		deck_intake[intake_base + 2] = 0;
		deck_intake[intake_base + 3] = 0;
		imageStore(state_out, gid, vec4(0.0));
		imageStore(aux_out, gid, vec4(0.0));
		return;
	}

	vec4 topo_C = imageLoad(topo_img, gid);
	// Outside open-sea cells stay zeroed; perimeter interior cells evaluate sea overtopping directly.
	if (topo_C.g < 0.5) {
		if (substep_index == 0u && deck_intake[intake_base] != 0) {
			deck_intake[intake_base] = 0;
			deck_intake[intake_base + 1] = 0;
			deck_intake[intake_base + 2] = 0;
			deck_intake[intake_base + 3] = 0;
		}
		imageStore(state_out, gid, vec4(0.0));
		imageStore(aux_out, gid, vec4(0.0));
		return;
	}

	float dx = max(ship.grid_params.z, 0.01);
	float dz = max(ship.grid_params.w, 0.01);
	float safe_dt = max(dt, 1e-5);
	// Strict CFL velocity bound: guarantees (|u| + sqrt(g h)) * dt / min(dx, dz) < 0.45.
	float min_cell = min(dx, dz);
	float cfl_budget = 0.21 * min_cell / safe_dt;

	vec2 local_xz = ship.grid_params.xy + (vec2(gid.xy) + 0.5) * vec2(dx, dz);
	vec4 s_C = imageLoad(state_in, gid);
	// Consume airborne 3D bow-sheet water landing onto this deck cell on substep 0.
	if (substep_index == 0u && deck_intake[intake_base] != 0) {
		float in_dh = max(float(atomicExchange(deck_intake[intake_base], 0)) / 1024.0, 0.0);
		float in_dhu = float(atomicExchange(deck_intake[intake_base + 1], 0)) / 1024.0;
		float in_dhv = float(atomicExchange(deck_intake[intake_base + 2], 0)) / 1024.0;
		float in_dfm = max(float(atomicExchange(deck_intake[intake_base + 3], 0)) / 1024.0, 0.0);
		if (in_dh > 1e-5) {
			float prev_foam_mass = s_C.x * s_C.w;
			s_C.x = min(s_C.x + in_dh, MAX_DEPTH);
			s_C.y += in_dhu;
			s_C.z += in_dhv;
			s_C.w = clamp((prev_foam_mass + in_dfm) / max(s_C.x, 1e-3), 0.0, 0.85);
		}
	}
	vec4 a_C = imageLoad(aux_in, gid);
	float b_C = topo_C.r;

	// Effective local gravity & non-inertial body acceleration at this deck point.
	vec3 com_local = vec3(ship.body_angular_local.w, ship.body_linear_vel.w, ship.body_accel_local.w);
	vec3 r_vec = vec3(local_xz.x, b_C + 0.5 * s_C.x, local_xz.y) - com_local;
	vec3 omega = ship.body_angular_local.xyz;
	vec3 alpha = ship.body_ang_accel_local.xyz;
	vec3 g_eff_base = ship.body_accel_local.xyz - cross(alpha, r_vec) - cross(omega, cross(omega, r_vec));
	float gy = clamp(-g_eff_base.y, 2.0, 24.0);
	float max_wave_c = sqrt(gy * MAX_DEPTH);
	float max_speed = clamp(cfl_budget - max_wave_c, 0.8, 11.0);
	// If dt is unusually large relative to cell size, shrink effective step to keep CFL stable.
	float eff_dt = min(safe_dt, 0.22 * min_cell / max(max_speed + max_wave_c, 1.0));

	vec2 u_C = desingularize_vel(s_C.x, s_C.yz, max_speed);

	// Load 4 neighbors (clamped to grid; outer 2 rings of grid are guaranteed outside mask == 0).
	ivec2 p_W = ivec2(max(gid.x - 1, 0), gid.y);
	ivec2 p_E = ivec2(min(gid.x + 1, grid_dim.x - 1), gid.y);
	ivec2 p_N = ivec2(gid.x, max(gid.y - 1, 0));
	ivec2 p_S = ivec2(gid.x, min(gid.y + 1, grid_dim.y - 1));

	vec4 t_W = imageLoad(topo_img, ivec3(p_W, layer));
	vec4 t_E = imageLoad(topo_img, ivec3(p_E, layer));
	vec4 t_N = imageLoad(topo_img, ivec3(p_N, layer));
	vec4 t_S = imageLoad(topo_img, ivec3(p_S, layer));

	bool near_sea = false;
	float min_sea_y_local = 1e6;
	vec2 sea_out_dir_world = vec2(0.0);
	vec2 sea_world_pos = vec2(0.0);

	vec4 s_W;
	if (t_W.g < 0.5) {
		float sy; vec2 nw; vec2 pw;
		s_W = evaluate_sea_ghost(ship, p_W, grid_dim.xy, layer, max(b_C, t_W.a), max_speed, sy, nw, pw);
		t_W.r = max(b_C, t_W.a);
		near_sea = true; min_sea_y_local = min(min_sea_y_local, sy); sea_out_dir_world = nw; sea_world_pos = pw;
	} else {
		s_W = imageLoad(state_in, ivec3(p_W, layer));
	}

	vec4 s_E;
	if (t_E.g < 0.5) {
		float sy; vec2 nw; vec2 pw;
		s_E = evaluate_sea_ghost(ship, p_E, grid_dim.xy, layer, max(b_C, t_E.a), max_speed, sy, nw, pw);
		t_E.r = max(b_C, t_E.a);
		near_sea = true; min_sea_y_local = min(min_sea_y_local, sy); sea_out_dir_world = nw; sea_world_pos = pw;
	} else {
		s_E = imageLoad(state_in, ivec3(p_E, layer));
	}

	vec4 s_N;
	if (t_N.g < 0.5) {
		float sy; vec2 nw; vec2 pw;
		s_N = evaluate_sea_ghost(ship, p_N, grid_dim.xy, layer, max(b_C, t_N.a), max_speed, sy, nw, pw);
		t_N.r = max(b_C, t_N.a);
		near_sea = true; min_sea_y_local = min(min_sea_y_local, sy); sea_out_dir_world = nw; sea_world_pos = pw;
	} else {
		s_N = imageLoad(state_in, ivec3(p_N, layer));
	}

	vec4 s_S;
	if (t_S.g < 0.5) {
		float sy; vec2 nw; vec2 pw;
		s_S = evaluate_sea_ghost(ship, p_S, grid_dim.xy, layer, max(b_C, t_S.a), max_speed, sy, nw, pw);
		t_S.r = max(b_C, t_S.a);
		near_sea = true; min_sea_y_local = min(min_sea_y_local, sy); sea_out_dir_world = nw; sea_world_pos = pw;
	} else {
		s_S = imageLoad(state_in, ivec3(p_S, layer));
	}

	vec2 u_W = desingularize_vel(s_W.x, s_W.yz, max_speed);
	vec2 u_E = desingularize_vel(s_E.x, s_E.yz, max_speed);
	vec2 u_N = desingularize_vel(s_N.x, s_N.yz, max_speed);
	vec2 u_S = desingularize_vel(s_S.x, s_S.yz, max_speed);

	float h_W_plus, h_C_minus_x;
	vec4 F_W = rusanov_flux(t_W.r, s_W, u_W, b_C, s_C, u_C, gy, 0, h_W_plus, h_C_minus_x);
	float h_C_plus_x, h_E_minus;
	vec4 F_E = rusanov_flux(b_C, s_C, u_C, t_E.r, s_E, u_E, gy, 0, h_C_plus_x, h_E_minus);

	float h_N_plus, h_C_minus_z;
	vec4 F_N = rusanov_flux(t_N.r, s_N, u_N, b_C, s_C, u_C, gy, 1, h_N_plus, h_C_minus_z);
	float h_C_plus_z, h_S_minus;
	vec4 F_S = rusanov_flux(b_C, s_C, u_C, t_S.r, s_S, u_S, gy, 1, h_C_plus_z, h_S_minus);

	// Well-balanced Audusse hydrostatic bed-slope source terms.
	float S_bx = 0.5 * gy * (h_C_plus_x * h_C_plus_x - h_C_minus_x * h_C_minus_x) / dx;
	float S_bz = 0.5 * gy * (h_C_plus_z * h_C_plus_z - h_C_minus_z * h_C_minus_z) / dz;

	float h_new = s_C.x - eff_dt * ((F_E.x - F_W.x) / dx + (F_S.x - F_N.x) / dz);
	h_new = clamp(h_new, 0.0, MAX_DEPTH);

	vec2 hu_new = vec2(0.0);
	float foam_conc = 0.0;
	float drained_h = 0.0;

	// Track water spilling overboard over the gunwales this substep.
	if (t_W.g < 0.5 && F_W.x < 0.0) drained_h += (-F_W.x) * eff_dt / dx;
	if (t_E.g < 0.5 && F_E.x > 0.0) drained_h += F_E.x * eff_dt / dx;
	if (t_N.g < 0.5 && F_N.x < 0.0) drained_h += (-F_N.x) * eff_dt / dz;
	if (t_S.g < 0.5 && F_S.x > 0.0) drained_h += F_S.x * eff_dt / dz;

	if (h_new > DRY_H) {
		hu_new.x = s_C.y - eff_dt * ((F_E.y - F_W.y) / dx + (F_S.y - F_N.y) / dz - S_bx);
		hu_new.y = s_C.z - eff_dt * ((F_E.z - F_W.z) / dx + (F_S.z - F_N.z) / dz - S_bz);

		// Non-inertial horizontal driving acceleration (pitch/roll tilt + surge/sway + Coriolis).
		vec3 coriolis = 2.0 * cross(omega, vec3(u_C.x, 0.0, u_C.y));
		vec2 accel_xz = clamp(g_eff_base.xz - coriolis.xz, vec2(-18.0), vec2(18.0));
		hu_new += eff_dt * h_new * accel_xz;

		// Semi-implicit Manning wood-plank friction (unconditionally stable on thin films).
		vec2 u_mid = desingularize_vel(h_new, hu_new, max_speed);
		float friction = MANNING_CF * length(u_mid) / max(h_new, 0.015);
		hu_new /= (1.0 + eff_dt * friction);

		// Scupper orifice drainage along the deck gutter inside above-waterline bulwarks,
		// rapid shedding off narrow perched handrail tops, or slow open-bilge bail-out.
		float in_w3 = imageLoad(topo_img, ivec3(max(gid.x - 3, 0), gid.y, layer)).g;
		float in_e3 = imageLoad(topo_img, ivec3(min(gid.x + 3, grid_dim.x - 1), gid.y, layer)).g;
		float in_n3 = imageLoad(topo_img, ivec3(gid.x, max(gid.y - 3, 0), layer)).g;
		float in_s3 = imageLoad(topo_img, ivec3(gid.x, min(gid.y + 3, grid_dim.y - 1), layer)).g;
		bool in_scupper_gutter = (min(min(in_w3, in_e3), min(in_n3, in_s3)) < 0.5) && (b_C < topo_C.a - 0.04);
		float min_nb_b = min(min(t_W.r, t_E.r), min(t_N.r, t_S.r));

		if (near_sea && b_C > min_nb_b + 0.10 && min_sea_y_local < b_C + 0.02) {
			// Narrow bulwark handrail crest once the wave drops: shed perched water off the rail.
			float shed_dh = h_new * (1.0 - exp(-12.0 * eff_dt));
			float ratio = (h_new - shed_dh) / h_new;
			h_new -= shed_dh;
			hu_new *= ratio;
			drained_h += shed_dh * 0.5;
		} else if ((near_sea || in_scupper_gutter) && ship.hull_params.z > 0.5) {
			float scupper_dh = min(h_new, SCUPPER_COEFF * sqrt(2.0 * gy * h_new) * eff_dt);
			float ratio = (h_new - scupper_dh) / h_new;
			h_new -= scupper_dh;
			hu_new *= ratio;
			drained_h += scupper_dh;
		} else if (ship.hull_params.z < 0.5) {
			float bail_dh = min(h_new, BILGE_BAIL_RATE * eff_dt);
			float ratio = (h_new - bail_dh) / h_new;
			h_new -= bail_dh;
			hu_new *= ratio;
		}

		// Clamp final velocity to CFL limit.
		vec2 u_final = desingularize_vel(h_new, hu_new, max_speed);
		hu_new = h_new * u_final;

		// Foam advection + hydraulic-jump / obstacle-impact whitewater generation.
		float foam_mass = s_C.x * s_C.w - eff_dt * ((F_E.w - F_W.w) / dx + (F_S.w - F_N.w) / dz);
		foam_conc = clamp(foam_mass / max(h_new, 1e-3), 0.0, 0.85);
		foam_conc *= exp(-FOAM_DECAY_RATE * eff_dt);

		// Converging bore fronts (div u < 0) and impacts against obstacles (cannons, masts, walls).
		float div_u = (u_E.x - u_W.x) / (2.0 * dx) + (u_S.y - u_N.y) / (2.0 * dz);
		float jump = max(-div_u - 0.55, 0.0);
		float speed_now = length(u_final);
		bool hits_obstacle = (
			(t_W.g > 0.5 && t_W.r > b_C + h_new && u_C.x < -0.55)
			|| (t_E.g > 0.5 && t_E.r > b_C + h_new && u_C.x > 0.55)
			|| (t_N.g > 0.5 && t_N.r > b_C + h_new && u_C.y < -0.55)
			|| (t_S.g > 0.5 && t_S.r > b_C + h_new && u_C.y > 0.55)
		);
		float obstacle_churn = hits_obstacle ? speed_now * 0.28 : 0.0;
		foam_conc = clamp(foam_conc + eff_dt * (0.18 * jump + obstacle_churn), 0.0, 0.78);
	} else {
		h_new = 0.0;
	}

	// Closed-loop feedback: overboard waterfalls churn foam and ripples in the sea alongside the hull,
	// and spawn 3D falling liquid streams from scupper ports and overflowing bulwarks.
	if (drained_h > 1e-4) {
		float area_cell = dx * dz;
		if (near_sea) {
			vec2 drop_xz = sea_world_pos + sea_out_dir_world * 0.45;
			deposit_ocean_feedback(drop_xz, drained_h * area_cell * 20.0, -drained_h * area_cell * 7.0);
		}
		bool is_scupper_port = ((gid.y & 7) == 2);
		if (substep_index == substep_count - 1u && drained_h > 0.0005 && (near_sea || is_scupper_port)) {
			// Compute outward hull normal and world spout position at deck/scupper height.
			float in_wl = imageLoad(topo_img, ivec3(max(gid.x - 3, 0), gid.y, layer)).g;
			float in_el = imageLoad(topo_img, ivec3(min(gid.x + 3, grid_dim.x - 1), gid.y, layer)).g;
			float in_nl = imageLoad(topo_img, ivec3(gid.x, max(gid.y - 3, 0), layer)).g;
			float in_sl = imageLoad(topo_img, ivec3(gid.x, min(gid.y + 3, grid_dim.y - 1), layer)).g;
			vec2 g_in = vec2(in_el - in_wl, in_sl - in_nl);
			vec2 n_loc = length(g_in) > 1e-3 ? normalize(-g_in) : normalize(local_xz + vec2(1e-4, 0.0));
			vec3 spout_local = vec3(local_xz.x + n_loc.x * (dx * 2.2), b_C + 0.04, local_xz.y + n_loc.y * (dz * 2.2));
			vec3 spout_world = (ship.local_to_world * vec4(spout_local, 1.0)).xyz;
			vec3 n_world = normalize(mat3(ship.local_to_world) * vec3(n_loc.x, -0.12, n_loc.y));
			float jet_spd = clamp(1.1 + sqrt(2.0 * gy * max(h_new, 0.04)) * 0.65, 1.1, 3.8);
			vec3 v_ship_pt = ship.body_linear_vel.xyz + mat3(ship.local_to_world) * cross(omega, spout_local - com_local);
			uint w_slot = atomicAdd(waterfall_count.x, 1u);
			if (w_slot < MAX_WATERFALL_SOURCES) {
				float flux_vol = drained_h * float(substep_count) * area_cell * (is_scupper_port && !near_sea ? 4.5 : 1.5);
				waterfall_sources[w_slot].pos_flux = vec4(spout_world, flux_vol);
				waterfall_sources[w_slot].vel_foam = vec4(v_ship_pt + n_world * jet_spd, clamp(foam_conc + 0.28, 0.25, 0.85));
			}
		}
	}

	// Update surface wetness, turbulent energy and smoothed velocity for water & wet-wood rendering.
	float wetness = a_C.r;
	if (h_new > 0.0015) {
		wetness = 1.0;
	} else {
		wetness = max(0.0, wetness - WETNESS_DRY_RATE * eff_dt);
	}
	vec2 u_out = h_new > DRY_H ? (hu_new / h_new) : vec2(0.0);
	float turb_target = clamp(length(u_out) * 0.18 + foam_conc * 0.5, 0.0, 1.0);
	float turb = mix(a_C.g, turb_target, clamp(eff_dt * 5.0, 0.0, 1.0));
	vec2 u_smooth = mix(a_C.ba, u_out, clamp(eff_dt * 8.0, 0.0, 1.0));

	imageStore(state_out, gid, vec4(h_new, hu_new.x, hu_new.y, foam_conc));
	imageStore(aux_out, gid, vec4(wetness, turb, u_smooth.x, u_smooth.y));
}
