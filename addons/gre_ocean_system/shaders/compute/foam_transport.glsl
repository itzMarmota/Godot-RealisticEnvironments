#[compute]
#version 460
// Wet foam in the drifting rest grid. Phase 0 computes surface forces and
// tangent velocities. Phase 1 exchanges the same signed flux across each
// face from either side for Stage B residue (.x) and Stage A front (.y),
// preserving prev_comp (.z) and diagnostic source (.w).
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, set = 0, binding = 0) restrict buffer Foam { vec4 amount[]; };
layout(std430, set = 0, binding = 1) restrict buffer Motion { vec4 motion[]; };
layout(std430, set = 0, binding = 2) restrict readonly buffer Surface { vec4 surface[]; };
layout(std430, set = 0, binding = 3) restrict buffer Flow { vec4 flow[]; };
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D foam_map;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D flow_map;

layout(push_constant) uniform Params {
	int origin_x;
	int origin_z;
	float dx;
	float dt;
	uint src;
	uint phase;
	uint publish;
	uint dynamics;
};

const ivec2 X = ivec2(1, 0);
const ivec2 Z = ivec2(0, 1);
int size;
uint count;

bool inside(ivec2 p) {
	return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(size)));
}

uint index_of(ivec2 p) {
	ivec2 t = (p + ivec2(origin_x, origin_z)) & (size - 1);
	return uint(t.y * size + t.x);
}

vec2 mass(ivec2 p) {
	return inside(p) ? amount[src * count + index_of(p)].xy : vec2(0.0);
}

vec2 speed_at(ivec2 p) {
	return inside(p) ? motion[src * count + index_of(p)].xy : vec2(0.0);
}

float curl(ivec2 p) {
	return (speed_at(p + X).y - speed_at(p - X).y - speed_at(p + Z).x + speed_at(p - Z).x) * (0.5 / dx);
}

vec2 limit_length(vec2 v, float cap) {
	return v * min(1.0, cap * inversesqrt(max(dot(v, v), 1e-12)));
}

// Solve (J^T J + a I) du = J^T v for the extra slide on the displaced patch.
vec2 tangent_rate(ivec2 p, vec2 v) {
	vec3 tx = vec3(1, 0, 0) + (surface[index_of(p + X)].xyz - surface[index_of(p - X)].xyz) * (0.5 / dx);
	vec3 tz = vec3(0, 0, 1) + (surface[index_of(p + Z)].xyz - surface[index_of(p - Z)].xyz) * (0.5 / dx);
	float a = dot(tx, tx) + 0.06;
	float b = dot(tx, tz);
	float c = dot(tz, tz) + 0.06;
	vec2 rhs = vec2(dot(tx.xz, v), dot(tz.xz, v));
	return mat2(c, -b, -b, a) * rhs * (1.06 / max(a * c - b * b, 0.0036));
}

float density(ivec2 p) {
	vec2 q = mass(p);
	return min(q.x + 0.5 * q.y, 1.5);
}

float attraction(ivec2 p, ivec2 axis, ivec2 side) {
	return 0.5 * density(p + 2 * axis)
		+ 0.25 * (density(p + axis + side) + density(p + axis - side));
}

float pressure(float d) {
	float excess = max(d - 0.34, 0.0);
	return 0.11 * d + 2.6 * excess * excess;
}

vec4 accelerate(ivec2 p) {
	if (dynamics == 0u || !inside(p - X - Z) || !inside(p + X + Z)) return vec4(0.0);
	vec2 v = speed_at(p);
	float d = density(p);
	vec2 east = speed_at(p + X), west = speed_at(p - X);
	vec2 north = speed_at(p + Z), south = speed_at(p - Z);
	vec2 mean_v = 0.25 * (east + west + north + south);
	if (d < 1e-6 && dot(v, v) + dot(mean_v, mean_v) < 1e-9) return vec4(0.0);

	vec2 diagonal = speed_at(p + X + Z) + speed_at(p - X - Z) - speed_at(p + X - Z) - speed_at(p - X + Z);
	vec2 grad_div = vec2(east.x + west.x, north.y + south.y) - 2.0 * v + 0.25 * diagonal.yx;
	v += min(0.125, 0.22 * dt / (dx * dx)) * grad_div
		+ min(0.28, 4.0 * dt * (0.023 + 0.026 * d) / (dx * dx)) * (mean_v - v);
	vec2 grad_p = vec2(pressure(density(p + X)) - pressure(density(p - X)),
		pressure(density(p + Z)) - pressure(density(p - Z))) * (0.5 / dx);
	vec2 grad_c = vec2(attraction(p, X, Z) - attraction(p, -X, Z),
		attraction(p, Z, X) - attraction(p, -Z, X)) / (3.0 * dx);
	float wet = smoothstep(0.002, 0.09, d);
	vec2 force = wet * (0.68 * grad_c - grad_p);

	float centre = (east.y - west.y - north.x + south.x) * (0.5 / dx);
	vec4 ring = vec4(curl(p + X), curl(p - X), curl(p + Z), curl(p - Z));
	float omega = 0.5 * centre + 0.125 * dot(ring, vec4(1.0));
	vec4 strength = abs(0.5 * (ring + centre));
	vec2 n = strength.xz - strength.yw;
	n /= max(length(n), 0.18);
	float active_flow = smoothstep(0.055, 0.42, length(v));
	force += limit_length(vec2(n.y, -n.x) * (3.4 * dx * omega * wet * active_flow), 1.5);
	v = limit_length((v + dt * limit_length(force, 4.0)) * exp(-dt * (0.47 + 0.42 * (1.0 - wet))), 3.2);
	vec2 rate = limit_length(tangent_rate(p, v), min(3.6, 0.30 * dx / dt));
	return vec4(v, rate);
}

vec2 limited_slope(vec2 left, vec2 right) {
	return 0.5 * (sign(left) + sign(right)) * min(abs(left), abs(right));
}

vec2 flux(ivec2 p, ivec2 axis, inout vec4 carried, inout float weight) {
	ivec2 other = p + axis;
	if (!inside(other)) return vec2(0.0);
	vec4 local = flow[index_of(p)];
	vec4 neighbour = flow[index_of(other)];
	float c = dot(vec2(axis), local.zw + neighbour.zw) * (0.5 * dt / dx);
	if (c == 0.0) return vec2(0.0);
	ivec2 upstream = c > 0.0 ? p : other;
	ivec2 step_dir = c > 0.0 ? axis : -axis;
	vec2 q = mass(upstream);
	vec2 slope = limited_slope(q - mass(upstream - step_dir), mass(upstream + step_dir) - q);
	vec2 transfer = c * (q + 0.5 * (1.0 - abs(c)) * slope);
	float w = transfer.x + 0.5 * transfer.y + 0.08 * c;
	carried += w * vec4(c > 0.0 ? local.xy : neighbour.xy, motion[src * count + index_of(upstream)].zw);
	weight += w;
	return transfer;
}

void main() {
	size = int(gl_NumWorkGroups.x * gl_WorkGroupSize.x);
	count = uint(size * size);
	ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
	ivec2 p = (texel - ivec2(origin_x, origin_z)) & (size - 1);
	uint i = index_of(p);
	if (phase == 0u) {
		flow[i] = accelerate(p);
		return;
	}
	vec4 raw = amount[src * count + i];
	vec2 q = raw.xy;
	vec4 velocity = flow[i];
	float weight = q.x + 0.5 * q.y + 0.08;
	vec4 carried = vec4(velocity.xy, motion[src * count + i].zw) * weight;
	vec4 outgoing = vec4(0.0);
	float loss = 0.0;
	vec2 net = flux(p, X, outgoing, loss);
	net += flux(p, -X, outgoing, loss);
	net += flux(p, Z, outgoing, loss);
	net += flux(p, -Z, outgoing, loss);
	q = max(q - net, vec2(0.0));
	carried = (carried - outgoing) / max(weight - loss, 1e-5);
	carried.zw = limit_length((carried.zw + dt * velocity.zw) * exp(-1.35 * dt), 0.65);
	uint dest = (1u - src) * count + i;
	amount[dest] = vec4(q, raw.z, raw.w);
	motion[dest] = carried;
	if (publish != 0u) {
		imageStore(foam_map, texel, vec4(min(1.0, max(q.x, q.y)), min(1.0, q.y), 0.0, min(1.0, raw.w)));
		imageStore(flow_map, texel, carried);
	}
}
