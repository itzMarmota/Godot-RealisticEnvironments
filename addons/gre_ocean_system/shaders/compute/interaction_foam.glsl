#[compute]
#version 460
// Visual white water in the camera's world-locked 128 m near window.
// Unifies ship hull wakes, 3D MPM landings, deck drainage AND combined-wave
// natural breaking into one surface Stage A (active front) / Stage B (residue)
// wet-foam state. Never writes to wave or buoyancy state.
#include "interaction_common.glslinc"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) restrict readonly buffer FFTBuffer {
	vec2 data[]; // input half, then output half (x: the simulated height h)
};

layout(std430, set = 0, binding = 1) restrict readonly buffer HullBuffer {
	InteractionHull hulls[];
};

layout(std430, set = 0, binding = 2) restrict buffer FoamBuffer {
	vec4 foam[]; // two halves: (residue, front, prev_comp, source)
};

// World horizontal slip (relative to orbital velocity and drift), material offset.
layout(std430, set = 0, binding = 3) restrict buffer MotionBuffer { vec4 motion[]; };
layout(std430, set = 0, binding = 5) restrict writeonly buffer SurfaceBuffer { vec4 surface[]; };

layout(std430, set = 0, binding = 4) restrict buffer FeedbackBuffer {
	int feedback[]; // [2*index] = air_x1024, [2*index + 1] = impulse_x1024
};

layout(push_constant) restrict readonly uniform PushConstants {
	int origin_x;          // the window's first cell
	int origin_z;
	int previous_origin_x; // ... at the last step
	int previous_origin_z;
	int shift_x;           // cells the foam drifts this step
	int shift_z;
	int read_half;         // the foam_buffer half holding the last step's foam
	uint hull_count;
	float cell_size;       // m
	float delta;           // s
	float decay;           // share of the foam left after the step
	float foam_reach;      // broad-phase bounds for the narrow waterline
	float crest_slope;     // slope past which interactive wake crests foam ...
	float crest_rate;      // ... growing coverage at this rate (1/s) per unit of slope ...
	float crest_max_coverage; // ... toward this
	float foam_offset_x;   // m: where the foam lies past its cell's centre
	float foam_offset_z;
	uint sources; // 1 entry, 2 separation, 4 wake crests, 8 landings/drainage, 16 natural whitecaps, 32 wet transport
	uint reset_history;
	uint cascade_count;
	float water_level;
	float whitecap_threshold;
	float whitecap_generation;
	float wind_speed;
};
#define OCEAN_SAMPLING_SET 1
#define OCEAN_CASCADE_BUFFER_BINDING 0
#define OCEAN_DISPLACEMENT_A_BINDING 1
#define OCEAN_DISPLACEMENT_B_BINDING 2
#include "ocean_sampling.glslinc"


uint texel_index(ivec2 texel, int map_size) {
	ivec2 t = texel & (map_size - 1);
	return uint(t.y * map_size + t.x);
}

vec4 previous(ivec2 cell, int size) {
	ivec2 t = cell & (size - 1);
	if (reset_history != 0u || interaction_cell(t, ivec2(previous_origin_x, previous_origin_z), size) != cell)
		return vec4(0.0);
	return foam[uint(read_half * size * size) + texel_index(t, size)];
}

// For hulls outside the MPM domain use the superellipse's outward normal
// and local velocity relative to water (including the motion of either end
// in a turn). Only a narrow band around the waterline can entrain foam.
float hull_flux(InteractionHull hull, vec2 p, inout vec2 momentum) {
	if (hull.foam.x <= 0.0 || interaction_outside_bounds(hull.pose, hull.shape, p, foam_reach)) return 0.0;
	float r = interaction_footprint_radius(hull.pose, hull.shape, p);
	if (r <= 0.72 || r >= foam_reach) return 0.0;
	mat2 axes = mat2(hull.pose.zw, vec2(-hull.pose.w, hull.pose.z));
	vec2 local = transpose(axes) * (p - hull.pose.xy);
	vec2 q = local / hull.shape.xy;
	vec2 gradient = sign(q) * pow(max(abs(q) / r, vec2(1e-5)), vec2(hull.shape.z - 1.0)) / hull.shape.xy;
	float width = max(0.24, 1.2 * cell_size);
	float contact = 1.0 - smoothstep(0.0, width, abs(r - 1.0) / max(length(gradient), 1e-5));
	vec2 old_axis = hull.previous_pose.zw;
	vec2 old_p = hull.previous_pose.xy + mat2(old_axis, vec2(-old_axis.y, old_axis.x)) * local;
	vec2 flow = transpose(axes) * (p - old_p) / max(delta, 1e-5);
	vec2 normal = gradient / max(length(gradient), 1e-5);
	float approach = dot(flow, normal);
	if ((sources & (approach > 0.0 ? 1u : 2u)) == 0u) return 0.0;
	float sweep = abs(dot(flow, vec2(-normal.y, normal.x)));
	float activation = smoothstep(1.2, 5.0, length(flow)) * smoothstep(0.25, 1.5, abs(approach));
	float shear = smoothstep(0.6, 3.5, sweep);
	float wet = smoothstep(0.0, 0.18 * hull.shape.y, hull.shape.w);
	float rate = approach > 0.0 ? 0.60 + 2.45 * shear : 0.18 + 2.8 * shear;
	float plunge = (hull.shape.w - hull.previous_shape.w) / max(delta, 1e-5);
	rate *= 1.0 + 0.5 * tanh(plunge / 1.15);
	float flux = hull.foam.x * contact * wet * activation * rate * (0.28 / width);
	vec2 course = flow / max(length(flow), 0.25);
	vec2 lateral = normal - course * dot(normal, course);
	float push = min(2.6, (0.31 * abs(approach) + 0.14 * sweep) * (1.0 + 0.5 * tanh(plunge)));
	float release = smoothstep(0.1, 0.75, -dot(normal, course));
	momentum += flux * (axes * (push * lateral * (1.0 - 1.42 * release) + flow * (approach > 0.0 ? 0.06 : 0.25)));
	return flux;
}

// Tangential impulse of a compact Gaussian vortex at the afterbody.
vec2 roll_up(InteractionHull hull, vec2 p) {
	if (hull.foam.y + hull.foam.z <= 0.0 || interaction_outside_bounds(hull.pose, hull.shape, p, 3.0)) return vec2(0.0);
	vec2 axis = hull.pose.zw * hull.foam.w;
	vec2 across = vec2(-axis.y, axis.x);
	vec2 aft = hull.pose.xy - axis * hull.shape.x;
	float radius = max(1.65 * cell_size, 0.66 * hull.shape.y);
	vec2 velocity = vec2(0.0);
	for (int i = 0; i < 2; ++i) {
		float side = i == 0 ? 1.0 : -1.0;
		float impulse = i == 0 ? hull.foam.y : hull.foam.z;
		vec2 r = (p - aft - side * across * (1.24 * hull.shape.y)) / radius;
		velocity += side * impulse * vec2(-r.y, r.x) * exp(0.5 * (1.0 - dot(r, r)));
	}
	return velocity;
}

void main() {
	int map_size = int(gl_NumWorkGroups.x * gl_WorkGroupSize.x);
	uint count = uint(map_size * map_size);
	ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
	ivec2 cell = interaction_cell(texel, ivec2(origin_x, origin_z), map_size);
	ivec2 src = cell - ivec2(shift_x, shift_z);
	vec4 history = previous(src, map_size);
	vec2 p = (vec2(cell) + 0.5) * cell_size + vec2(foam_offset_x, foam_offset_z);

	// Sample combined multi-cascade displacement, orbital velocity and compression.
	vec3 displacement;
	vec3 orbital_vel;
	float comp;
	float long_comp;
	ocean_sample_breaking_state(p, cell_size, displacement, orbital_vel, comp, long_comp);

	vec2 momentum = vec2(0.0);
	float flux = 0.0;
	vec2 shed = vec2(0.0);
	for (uint i = 0u; i < hull_count; ++i) {
		flux += hull_flux(hulls[i], p + displacement.xz, momentum);
		shed += roll_up(hulls[i], p + displacement.xz);
	}
	vec2 slope = vec2(
		data[count + texel_index(texel + ivec2(1, 0), map_size)].x - data[count + texel_index(texel - ivec2(1, 0), map_size)].x,
		data[count + texel_index(texel + ivec2(0, 1), map_size)].x - data[count + texel_index(texel - ivec2(0, 1), map_size)].x) / (2.0 * cell_size);
	float rate = crest_rate * max(length(slope) - crest_slope, 0.0);
	float wake_breaking = (sources & 4u) != 0u ? crest_max_coverage * (1.0 - exp(-rate * delta)) : 0.0;

	// Combined-wave natural breaking inside the 128 m near window (same physics as 1 km far ring).
	float eff_comp;
	float natural_inject = 0.0;
	if ((sources & 16u) != 0u && reset_history == 0u && cascade_count > 0u) {
		natural_inject = ocean_breaking_injection(comp, long_comp, displacement.y, history.z,
			whitecap_threshold, whitecap_generation, wind_speed, delta, eff_comp);
	} else {
		eff_comp = comp * (1.0 + 0.55 * max(long_comp, 0.0));
	}

	uint index = uint(texel.y * map_size + texel.x);
	int fixed_air = atomicExchange(feedback[index * 2u], 0);
	int fixed_front = atomicExchange(feedback[2u * count + index], 0);
	bool valid = interaction_cell(texel, ivec2(previous_origin_x, previous_origin_z), map_size) == cell;
	uint base_v = 3u * count + 2u * index;
	ivec2 impulse = ivec2(atomicExchange(feedback[base_v], 0), atomicExchange(feedback[base_v + 1u], 0));

	float wake_incoming = flux * delta + wake_breaking + (valid ? float(fixed_air) / 1024.0 : 0.0);
	float incoming = wake_incoming + natural_inject;
	float roller = valid ? 0.82 * (1.0 - exp(-float(fixed_front) / 1024.0)) : 0.0;

	// Direct surface Stage A (active front) -> Stage B (persistent wet residue).
	float charge = 1.0 - exp(-incoming);
	float front = max(max(roller, natural_inject), history.y * exp(-delta / 0.55));
	front += (1.0 - front) * (1.0 - exp(-2.0 * wake_incoming));

	float coverage = history.x * decay;
	float collapse = front * (1.0 - exp(-delta / 0.85));
	coverage += max(0.88 - coverage, 0.0) * (1.0 - exp(-1.35 * (collapse + 0.45 * charge)));

	uint dest = uint(1 - read_half) * count + index;
	foam[dest] = vec4(coverage, front, eff_comp, charge);

	vec4 prior = vec4(0.0);
	ivec2 t = src & (map_size - 1);
	if (reset_history == 0u && interaction_cell(t, ivec2(previous_origin_x, previous_origin_z), map_size) == src)
		prior = motion[uint(read_half) * count + texel_index(t, map_size)];
	// Natural breaking crests throw foam slightly forward with the wave's orbital velocity.
	vec2 natural_momentum = natural_inject * (orbital_vel.xz * 0.35);
	vec2 input_momentum = momentum * delta + (valid ? vec2(impulse) / 4096.0 : vec2(0.0)) + natural_momentum;
	float load = 0.13 + 0.48 * (history.x + 0.5 * history.y);
	float exchange = 1.0 - exp(-incoming / load);
	prior.xy = mix(prior.xy, input_momentum / max(incoming, 1e-6), exchange) + shed;
	motion[dest] = prior;

	// Output pass 0 holds the softened, hull-masked interaction height.
	displacement.y += data[index].x;
	surface[index] = vec4(displacement, charge);
}
