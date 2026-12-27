#[compute]
#version 460
// World-space 1 km far whitecap clipmap (512x512 @ 2 m/cell).
// Evaluates combined multi-cascade wave breaking (no periodic FFT tiling),
// advects Stage A (active breaking front) and Stage B (residual foam) with
// orbital velocity and gentle Langmuir wind-streak convergence, and publishes
// linearly filterable coverage + flow velocity for water.gdshaderinc.

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) restrict buffer StateBuffer {
	vec4 state[]; // two halves: (residue, front, prev_comp, unused)
};

layout(rgba16f, set = 0, binding = 1) uniform restrict writeonly image2D whitecap_map;

layout(push_constant) restrict readonly uniform PushConstants {
	int origin_x;
	int origin_z;
	int previous_origin_x;
	int previous_origin_z;
	int shift_x;
	int shift_z;
	int read_half;
	uint cascade_count;
	float cell_size;
	float delta;
	float foam_offset_x;
	float foam_offset_z;
	float threshold;
	float generation;
	float lifetime;
	float wind_speed;
	float wind_dir_x;
	float wind_dir_z;
	float water_level;
	uint reset_history;
};

#define OCEAN_SAMPLING_SET 1
#define OCEAN_CASCADE_BUFFER_BINDING 0
#define OCEAN_DISPLACEMENT_A_BINDING 1
#define OCEAN_DISPLACEMENT_B_BINDING 2
#include "ocean_sampling.glslinc"

ivec2 window_cell(ivec2 texel, ivec2 origin, int size) {
	ivec2 local = (texel - origin) & (size - 1);
	return origin + local;
}

uint texel_index(ivec2 cell, int size) {
	ivec2 t = cell & (size - 1);
	return uint(t.y * size + t.x);
}

vec4 read_prev(ivec2 cell, int size) {
	ivec2 t = cell & (size - 1);
	if (reset_history != 0u || window_cell(t, ivec2(previous_origin_x, previous_origin_z), size) != cell) {
		return vec4(0.0);
	}
	return state[uint(read_half * size * size) + texel_index(cell, size)];
}

vec2 read_prev_bilinear(vec2 cell_pos, int size) {
	vec2 f = floor(cell_pos);
	vec2 w = cell_pos - f;
	ivec2 c00 = ivec2(f);
	vec2 v00 = read_prev(c00, size).xy;
	vec2 v10 = read_prev(c00 + ivec2(1, 0), size).xy;
	vec2 v01 = read_prev(c00 + ivec2(0, 1), size).xy;
	vec2 v11 = read_prev(c00 + ivec2(1, 1), size).xy;
	return mix(mix(v00, v10, w.x), mix(v01, v11, w.x), w.y);
}

void main() {
	int size = int(gl_NumWorkGroups.x * gl_WorkGroupSize.x);
	uint count = uint(size * size);
	ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
	ivec2 cell = window_cell(texel, ivec2(origin_x, origin_z), size);
	ivec2 src_cell = cell - ivec2(shift_x, shift_z);
	vec2 p = (vec2(cell) + 0.5) * cell_size + vec2(foam_offset_x, foam_offset_z);

	vec3 disp;
	vec3 vel;
	float comp;
	float long_comp;
	ocean_sample_breaking_state(p, cell_size * 0.5, disp, vel, comp, long_comp);

	// Residual velocity relative to mean wind drift: orbital leeward throw
	// plus subtle crosswind Langmuir convergence that gathers old foam into streaks.
	vec2 wind_dir = vec2(wind_dir_x, wind_dir_z);
	vec2 crosswind = vec2(-wind_dir.y, wind_dir.x);
	float streak_phase = dot(p, crosswind) * 0.24 + sin(dot(p, wind_dir) * 0.035) * 1.4;
	float langmuir_strength = smoothstep(4.0, 14.0, wind_speed) * 0.32;
	vec2 flow_vel = vel.xz * 0.24 - crosswind * (sin(streak_phase) * langmuir_strength);
	float speed = length(flow_vel);
	if (speed > 2.8) {
		flow_vel *= 2.8 / speed;
	}

	// Backtrack in cell units for smooth advection without blurring stationary foam.
	vec2 advected = read_prev_bilinear(vec2(src_cell) - flow_vel * (delta / cell_size), size);
	float prev_comp = read_prev(src_cell, size).z;

	float eff_comp;
	float inject = 0.0;
	if (reset_history == 0u && cascade_count > 0u) {
		inject = ocean_breaking_injection(comp, long_comp, disp.y, prev_comp,
			threshold, generation, wind_speed, delta, eff_comp);
	} else {
		eff_comp = comp * (1.0 + 0.55 * max(long_comp, 0.0));
	}

	// Stage A (active breaking tongue): bright, short-lived (~0.55 s).
	float front = max(advected.y * exp(-delta / 0.55), inject);
	// Stage B (residual foam): fed by collapsing Stage A front + direct injection.
	float decay = exp(-delta / max(lifetime, 0.1));
	float residue = advected.x * decay;
	float collapse = front * (1.0 - exp(-delta / 0.85));
	residue += max(0.88 - residue, 0.0) * (1.0 - exp(-1.35 * (collapse + 0.35 * inject)));

	uint idx = uint(texel.y * size + texel.x);
	uint dest = uint(1 - read_half) * count + idx;
	state[dest] = vec4(residue, front, eff_comp, 0.0);

	// Publish linearly filterable coverage + residual flow velocity for dual-phase lace.
	imageStore(whitecap_map, texel, vec4(min(1.0, max(residue, front)), min(1.0, front), flow_vel.x, flow_vel.y));
}
