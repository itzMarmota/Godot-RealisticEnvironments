#[compute]
#version 460
// Single natural whitecap history. All cascades contribute to the displaced
// corners before taking the determinant. The wake never writes this field.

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

// One sample per shared corner plus a one-cell halo. Use a half-cell
// footprint to suppress frequencies above the breaking grid's bandwidth.
shared vec3 corner[289];
shared vec2 orbital[289];
void sample_corner(int k, ivec2 first, vec2 offset) {
	vec2 p = vec2(first + ivec2(k % 17, k / 17)) * cell_size + offset;
	vec3 d = vec3(0.0);
	vec2 v = vec2(0.0);
	float size = float(textureSize(ocean_displacements_a, 0).x);
	for (uint i = 0u; i < min(cascade_count, OCEAN_MAX_CASCADES); i++) {
		OceanCascade band = ocean_cascades[i];
		vec2 uv = p * band.map_scales.xy;
		float lod = log2(max(0.5 * cell_size * size * band.map_scales.x, 1.0));
		vec3 a, b;
		ocean_sample_cascade_lod(band, uv, lod, a, b);
		d += mix(a, b, band.frame_blend.x) * band.map_scales.z;
		v += (b.xz - a.xz) * (band.frame_blend.y * band.map_scales.z);
	}
	corner[k] = d;
	orbital[k] = v;
}

void main() {
	int size = int(gl_NumWorkGroups.x * gl_WorkGroupSize.x);
	uint count = uint(size * size);
	ivec2 first = ivec2(origin_x, origin_z) + 16 * ivec2(gl_WorkGroupID.xy);
	ivec2 cell = first + ivec2(gl_LocalInvocationID.xy);
	ivec2 texel = cell & (size - 1);
	ivec2 src_cell = cell - ivec2(shift_x, shift_z);
	vec2 offset = vec2(foam_offset_x, foam_offset_z);
	vec2 p = (vec2(cell) + 0.5) * cell_size + offset;
	for (int k = int(gl_LocalInvocationIndex); k < 289; k += 256)
		sample_corner(k, first, offset);
	barrier();

	int i = int(gl_LocalInvocationID.y) * 17 + int(gl_LocalInvocationID.x);
	vec3 a = corner[i], b = corner[i + 1], c = corner[i + 17], d = corner[i + 18];
	vec2 dx = (b + d - a - c).xz * (0.5 / cell_size);
	vec2 dz = (c + d - a - b).xz * (0.5 / cell_size);
	float comp = 1.0 - determinant(mat2(vec2(1, 0) + dx, vec2(0, 1) + dz));
	float elevation = 0.25 * (a.y + b.y + c.y + d.y);
	vec2 vel = 0.25 * (orbital[i] + orbital[i+1] + orbital[i+17] + orbital[i+18]);

	// Residual velocity relative to mean wind drift: orbital leeward throw
	// plus subtle crosswind Langmuir convergence that gathers old foam into streaks.
	vec2 wind_dir = vec2(wind_dir_x, wind_dir_z);
	vec2 crosswind = vec2(-wind_dir.y, wind_dir.x);
	float streak_phase = dot(p, crosswind) * 0.24 + sin(dot(p, wind_dir) * 0.035) * 1.4;
	float langmuir_strength = smoothstep(4.0, 14.0, wind_speed) * 0.32;
	vec2 flow_vel = vel * 0.24 - crosswind * (sin(streak_phase) * langmuir_strength);
	float speed = length(flow_vel);
	if (speed > 2.8) {
		flow_vel *= 2.8 / speed;
	}

	// Backtrack in cell units for smooth advection without blurring stationary foam.
	vec2 advected = read_prev_bilinear(vec2(src_cell) - flow_vel * (delta / cell_size), size);
	// Incoming cells have no compression derivative yet. Do not interpret
	// missing data as a crest that just rose from flat water.
	bool known = reset_history == 0u && window_cell(src_cell & (size - 1),
		ivec2(previous_origin_x, previous_origin_z), size) == src_cell;
	float previous = known ? read_prev(src_cell, size).z : comp;
	float growth = max(comp - max(previous, threshold), 0.0);
	float excess = max(comp - threshold - 0.10, 0.0);
	float crest = smoothstep(-0.04, 0.26, elevation);
	float forcing = max(smoothstep(2.6, 10.5, wind_speed), smoothstep(0.32, 0.62, comp));
	float dose = known ? generation * crest * forcing * (0.48 * growth + 2.4 * excess * delta) : 0.0;

	// Integrate dA/dt = source * (1-A) - A/tau exactly for a constant
	// source over this step. The integrated front, not the endpoint,
	// feeds residue. Keep concentration and per-step dose distinct.
	float loss = delta / 0.55;
	float k = max(dose + loss, 1e-6);
	float equilibrium = dose / k;
	float change = 1.0 - exp(-k);
	float front = mix(advected.y, equilibrium, change);
	float mean_front = mix(equilibrium, advected.y, change / k);
	float collapse = max(0.0, mean_front) * loss;
	float residue = advected.x * exp(-delta / max(lifetime, 0.1));
	residue += max(0.88 - residue, 0.0) * (1.0 - exp(-0.72 * collapse));

	uint dest = uint(1 - read_half) * count + texel_index(texel, size);
	state[dest] = vec4(residue, front, comp, 0.0);

	// Publish linearly filterable coverage + residual flow velocity for dual-phase lace.
	imageStore(whitecap_map, texel, vec4(min(1.0, max(residue, front)), min(1.0, front), flow_vel.x, flow_vel.y));
}
