#[compute]
#version 460
/*
 * Local Narrow-Band GPU MLS-MPM (Hu et al., SIGGRAPH 2018) 3D liquid solver coupled to
 * the multi-cascade FFT ocean surface (Chentanez & Muller 2015; Ferstl et al. 2016) and
 * a baked 3D solid hull Signed Distance Field (hull_sdf_3d).
 *
 * Pass modes (5 runs only on reset):
 *   0: Clear Eulerian grid + cache ocean surface column height & orbital velocity (104x104).
 *   1: P2G Pass 1 (Mass) — scatter particle mass to 3x3x3 quadratic B-spline nodes.
 *   2: P2G Pass 2 (Momentum + Tait Liquid Pressure) — Eulerian density-based pressure EOS
 *      (p >= 0, zero tensile stress so free surfaces curl into thin sheets and tear cleanly
 *      into multi-scale spray droplets) + APIC affine momentum transfer.
 *   3: Grid Update — gravity, narrow-band open-ocean boundary & sponge coupling, 3D hull
 *      SDF rigid-body free-slip collision, and narrow-band inflow particle seeding.
 *   4: G2P + Advect — APIC velocity & affine gradient update, hull anti-penetration,
 *      out-of-domain recycling, and (on final substep) Yu & Turk anisotropic surface kernel
 *      + spray scale emission into FluidRenderBuffer.
 *   5: Initialize the recycled particle stack and fine spray pool.
 *   6: Advance windborne mist and fine droplets once per physics tick.
 */

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const int NX = 104;
const int NY = 38;
const int NZ = 104;
const uint GRID_CELLS = uint(NX * NY * NZ); // 411,008 (exact multiple of 64)
const uint MAX_PARTICLES = 131072u;         // 128K active narrow-band + splash particles
const float FIXED_SCALE = 16384.0;
const float INV_FIXED_SCALE = 1.0 / FIXED_SCALE;

struct MpmParticle {
	vec4 pos_state; // xyz = world pos, w = state (>= 0 active age, < 0 inactive)
	vec4 vel_info;  // xyz = world vel, w = disturbance / splash energy [0..1]
	vec4 c0;        // APIC C column 0 (xyz), w = detached spray flight time (s)
	vec4 c1;        // APIC C column 1 (xyz), w = entrained air fraction
	vec4 c2;        // APIC C column 2 (xyz), w = unused
};

struct FluidRenderElem {
	vec4 pos_radius;  // xyz = world pos, w = base radius (> 0 renderable, <= 0 skip)
	vec4 axis1_thick; // xyz = world major tangent axis (scaled), w = optical thickness weight
	vec4 axis2_spray; // xyz = world minor tangent axis (scaled), w = spray/energy [0..1]
};

// Primary coupled ship rigid body + 3D SDF bounds (updated every physics tick).
layout(std430, set = 0, binding = 0) restrict readonly buffer MpmShipBuffer {
	mat4 world_to_local;
	mat4 local_to_world;
	vec4 sdf_min_valid; // xyz = sdf3d_min (body space), w = 1.0 when valid
	vec4 sdf_span;      // xyz = sdf3d_span (body space), w = hull_length
	vec4 lin_vel_layer;    // xyz = ship world linear velocity, w = hull layer or -1
	vec4 ang_vel_pad;      // xyz = ship world angular velocity
	vec4 ship_origin;      // xyz = ship world origin, w = intensity_scale
	vec4 interaction_win;  // xy = window centre xz, z = half size (m), w = 1/size (0 = disabled)
	vec4 hull_bounds;      // local xz min, reciprocal size
};

layout(std430, set = 0, binding = 1) coherent restrict buffer MpmParticleBuffer {
	MpmParticle particles[];
};

// Free particle pool stack: header[0] = free_count (top of stack), header[1] = active_seeded_this_tick.
layout(std430, set = 0, binding = 2) coherent restrict buffer MpmFreeListBuffer {
	int free_count;
	int seeded_count;
	uint burst_cursor;
	uint bursts_this_tick;
	uint free_stack[];
};

// Fixed-point atomic Eulerian grid: [px, py, pz, mass] * FIXED_SCALE per node.
layout(std430, set = 0, binding = 3) coherent restrict buffer MpmGridAtomicBuffer {
	int grid_atomic[];
};

// Float Eulerian grid velocity + mass: (vx, vy, vz, mass) per node.
layout(std430, set = 0, binding = 4) coherent restrict buffer MpmGridVelBuffer {
	vec4 grid_vel[];
};

// Cached ocean column surface per (ix, iz):
//   [2*c]   = (fft_height_y, orbital_vx, orbital_vy, orbital_vz)
//   [2*c+1] = (drawn_interaction_height, rest_x, rest_z, 0) sampled at the exact inverted rest XZ.
layout(std430, set = 0, binding = 5) coherent restrict buffer MpmOceanColumnBuffer {
	vec4 ocean_cols[];
};

// Compact anisotropic render elements consumed by fluid_splat.glsl.
layout(std430, set = 0, binding = 6) restrict writeonly buffer FluidRenderBuffer {
	FluidRenderElem render_elems[];
};

// 3D solid hull SDF texture (R16F, meters, body space).
layout(set = 0, binding = 7) uniform sampler3D hull_sdf_3d;
layout(set = 0, binding = 8) uniform sampler2DArray hull_topography;

// Secondary tracers never transfer mass, impulses or foam back to the primary
// simulation. One full-resolution instance reads two adjacent output texels.
struct FineSpray {
	vec4 pos_age;    // age < 0 for inactive slots
	vec4 vel_energy; // launch energy in [0,1]
};
layout(std430, set = 0, binding = 9) restrict buffer FineSprayBuffer {
	FineSpray traces[];
};
layout(rgba32f, set = 0, binding = 10) uniform restrict writeonly image2D spray_output;
const uint BURST_SIZE = 16u;

// Ocean wave displacement & velocity sampling + interactive wave height map (set 1).
#define OCEAN_SAMPLING_SET 1
#define OCEAN_CASCADE_BUFFER_BINDING 0
#define OCEAN_DISPLACEMENT_A_BINDING 1
#define OCEAN_DISPLACEMENT_B_BINDING 2

layout(set = 1, binding = 3) uniform sampler2D interaction_map;
layout(std430, set = 1, binding = 4) restrict buffer FeedbackBuffer {
	int feedback[]; // Same foam/impulse pairs as deck_swe.glsl. Spray writes only foam.
};

layout(push_constant) restrict readonly uniform PushConstants {
	uint pass_mode;
	float dt;
	float dx;
	float inv_dx;
	float origin_x;
	float origin_y;
	float origin_z;
	uint cascade_count;
	float water_level;
	float wind_x;
	float wind_z;
	uint step_flags; // bit 0 = is_last_substep, bit 1 = is_warmup, bit 2 = is_first_substep
	float drift_x;
	float drift_z;
	float gravity_y;
	uint seed_budget;
	uint frame_index;
	float tick_dt;
	uint spray_capacity;
};

#include "res://addons/gre_ocean_system/shaders/compute/ocean_sampling.glslinc"

uint hash_u32(uint x) {
	x ^= x >> 16u;
	x *= 0x7feb352du;
	x ^= x >> 15u;
	x *= 0x846ca68bu;
	x ^= x >> 16u;
	return x;
}

float rand01(uint seed) {
	return float(hash_u32(seed) & 0x00ffffffu) / 16777216.0;
}

uint grid_index(int ix, int iy, int iz) {
	return uint((iz * NY + iy) * NX + ix);
}

// Samples the 3D hull SDF in world space (returns positive distance outside, negative inside).
// Outside the baked SDF box, seamlessly continues from the boundary SDF value via triangle
// inequality (d_boundary + dist_to_box) so there is zero distance discontinuity at the box faces.
float sample_hull_sdf_world(vec3 world_pos) {
	if (sdf_min_valid.w < 0.5) {
		return 100.0;
	}
	vec3 local_p = (world_to_local * vec4(world_pos, 1.0)).xyz;
	vec3 uvw = (local_p - sdf_min_valid.xyz) / max(sdf_span.xyz, vec3(0.1));
	if (any(lessThan(uvw, vec3(0.02))) || any(greaterThan(uvw, vec3(0.98)))) {
		vec3 clamped_uvw = clamp(uvw, vec3(0.02), vec3(0.98));
		vec3 clamped_p = sdf_min_valid.xyz + clamped_uvw * sdf_span.xyz;
		float d_edge = max(textureLod(hull_sdf_3d, clamped_uvw, 0.0).r, 0.0);
		return d_edge + length(local_p - clamped_p);
	}
	return textureLod(hull_sdf_3d, uvw, 0.0).r;
}

// Samples the 3D hull SDF value and outward unit world-space normal via central differences.
float sample_hull_sdf_and_normal(vec3 world_pos, out vec3 world_normal) {
	world_normal = vec3(0.0, 1.0, 0.0);
	if (sdf_min_valid.w < 0.5) {
		return 100.0;
	}
	vec3 local_p = (world_to_local * vec4(world_pos, 1.0)).xyz;
	vec3 inv_span = 1.0 / max(sdf_span.xyz, vec3(0.1));
	vec3 uvw = (local_p - sdf_min_valid.xyz) * inv_span;
	if (any(lessThan(uvw, vec3(0.02))) || any(greaterThan(uvw, vec3(0.98)))) {
		vec3 clamped_uvw = clamp(uvw, vec3(0.02), vec3(0.98));
		vec3 clamped_p = sdf_min_valid.xyz + clamped_uvw * sdf_span.xyz;
		vec3 diff = local_p - clamped_p;
		float dist = length(diff);
		if (dist > 1e-4) {
			world_normal = normalize((local_to_world * vec4(diff / dist, 0.0)).xyz);
		}
		float d_edge = max(textureLod(hull_sdf_3d, clamped_uvw, 0.0).r, 0.0);
		return d_edge + dist;
	}
	float d = textureLod(hull_sdf_3d, uvw, 0.0).r;
	if (d >= 1.55) return d; // No collision or windward impact outside this band.
	vec3 eps = vec3(1.0 / 40.0, 1.0 / 28.0, 1.0 / 80.0);
	float gx = (textureLod(hull_sdf_3d, uvw + vec3(eps.x, 0.0, 0.0), 0.0).r - textureLod(hull_sdf_3d, uvw - vec3(eps.x, 0.0, 0.0), 0.0).r) / (2.0 * eps.x * sdf_span.x);
	float gy = (textureLod(hull_sdf_3d, uvw + vec3(0.0, eps.y, 0.0), 0.0).r - textureLod(hull_sdf_3d, uvw - vec3(0.0, eps.y, 0.0), 0.0).r) / (2.0 * eps.y * sdf_span.y);
	float gz = (textureLod(hull_sdf_3d, uvw + vec3(0.0, 0.0, eps.z), 0.0).r - textureLod(hull_sdf_3d, uvw - vec3(0.0, 0.0, eps.z), 0.0).r) / (2.0 * eps.z * sdf_span.z);
	vec3 local_n = vec3(gx, gy, gz);
	float nlen = length(local_n);
	if (nlen > 1e-4) {
		local_n /= nlen;
		world_normal = normalize((local_to_world * vec4(local_n, 0.0)).xyz);
	}
	return d;
}

// The 3D SDF leaves air above the deck. Never replenish the open ocean there.
// Once overtopping water settles on the bed, the deck SWE owns its rendering.
bool over_deck(vec3 pos, bool seeding) {
	if (lin_vel_layer.w < 0.0) return false;
	vec3 p = (world_to_local * vec4(pos, 1.0)).xyz;
	vec2 uv = (p.xz - hull_bounds.xy) * hull_bounds.zw;
	if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return false;
	vec4 topo = textureLod(hull_topography, vec3(uv, lin_vel_layer.w), 0.0);
	return topo.g > 0.66 && p.y > topo.b + 0.06 && (seeding || p.y < topo.r + 0.6 * dx);
}

vec3 ship_velocity_at(vec3 world_pos) {
	vec3 r = world_pos - ship_origin.xyz;
	return lin_vel_layer.xyz + cross(ang_vel_pad.xyz, r);
}

// Samples GREOceanInteraction's rendered height offset (matching water.gdshaderinc) so 3D
// SSFR avoids re-drawing smooth Kelvin wake crests that the main ocean mesh already renders.
float sample_interaction_height(vec2 world_xz) {
	if (interaction_win.w <= 0.0 || interaction_win.z <= 0.0) {
		return 0.0;
	}
	vec2 off = abs(world_xz - interaction_win.xy) / interaction_win.z;
	float fade = 1.0 - smoothstep(0.8, 1.0, max(off.x, off.y));
	if (fade <= 0.001) {
		return 0.0;
	}
	return textureLod(interaction_map, world_xz * interaction_win.w, 0.0).r * fade;
}

// A returning spray parcel leaves a small patch of foam, once, in the
// displaced surface's rest coordinates. The interaction pass consumes it.
void deposit_spray(vec2 rest_xz, float entry_speed) {
	if (interaction_win.w <= 0.0 || entry_speed < 0.3) return;
	vec2 offset = abs(rest_xz - interaction_win.xy);
	if (max(offset.x, offset.y) >= 0.8 * interaction_win.z) return;
	int size = textureSize(interaction_map, 0).x;
	float inv_cell = float(size) * interaction_win.w;
	ivec2 cell = ivec2(floor(rest_xz * inv_cell)) & (size - 1);
	int idx = 2 * (cell.y * size + cell.x);
	float area = dx * inv_cell;
	float coverage = min(0.12, 0.028 * area * area * entry_speed * ship_origin.w);
	atomicAdd(feedback[idx], int(round(1024.0 * coverage)));
}

// Quadratic B-spline weights for relative coordinate fx in [0.5, 1.5].
void bspline_weights(vec3 fx, out vec3 w0, out vec3 w1, out vec3 w2) {
	vec3 d0 = 1.5 - fx;
	vec3 d1 = fx - 1.0;
	vec3 d2 = fx - 0.5;
	w0 = 0.5 * d0 * d0;
	w1 = 0.75 - d1 * d1;
	w2 = 0.5 * d2 * d2;
}

bool pop_free_particle(out uint pid) {
	int prev = atomicAdd(free_count, -1);
	if (prev <= 0) {
		atomicAdd(free_count, 1);
		pid = 0u;
		return false;
	}
	pid = free_stack[uint(prev - 1)];
	return pid < MAX_PARTICLES;
}

void push_free_particle(uint pid) {
	int slot = atomicAdd(free_count, 1);
	if (slot >= 0 && uint(slot) < MAX_PARTICLES) {
		free_stack[uint(slot)] = pid;
	} else {
		atomicAdd(free_count, -1);
	}
}

// A ring of bursts bounds the cost in rough seas. Each accepted burst owns
// distinct slots until the next barrier, even when the cursor wraps.
void shed_spray(vec3 p, vec3 v, float energy, uint seed) {
	uint capacity = spray_capacity / BURST_SIZE;
	if (atomicAdd(bursts_this_tick, 1u) >= capacity) return;
	uint base = (atomicAdd(burst_cursor, 1u) % capacity) * BURST_SIZE;
	for (uint i = 0u; i < BURST_SIZE; ++i) {
		uint h = hash_u32(seed + i);
		vec3 jitter = vec3(rand01(h), rand01(h + 1u), rand01(h + 2u)) - 0.5;
		vec3 launch = v * (0.8 + 0.35 * rand01(h + 3u));
		launch += (jitter + vec3(0.0, 0.36, 0.0)) * (1.2 + 3.6 * energy);
		traces[base + i].pos_age = vec4(p + jitter * dx * 0.65, 0.0);
		traces[base + i].vel_energy = vec4(launch, energy);
	}
}

float column_height(ivec2 cell) {
	int k = 2 * (cell.x + NX * cell.y);
	return ocean_cols[k].x + ocean_cols[k + 1].x;
}

// Three expanding mist parcels and thirteen individual flecks per torn liquid tip.
// Integrate linear drag analytically, with a slower near-surface wind.
void step_fine_spray(uint id, vec3 grid_origin) {
	if (id >= spray_capacity) return;
	int width = imageSize(spray_output).x;
	ivec2 uv = ivec2((2 * int(id)) % width, (2 * int(id)) / width);
	vec4 state = traces[id].pos_age;
	if (state.w < 0.0) {
		imageStore(spray_output, uv, vec4(0.0));
		return;
	}
	bool mist = (id % BURST_SIZE) < 3u;
	float size = rand01(id);
	float life = mist ? mix(0.72, 1.52, size) : mix(0.42, 1.08, size);
	float age = state.w + tick_dt;
	vec4 motion = traces[id].vel_energy;
	float drag = mist ? mix(3.4, 7.8, size) : mix(2.2, 0.72, size);
	float wind_share = mix(0.24, 0.64, smoothstep(0.0, 0.65, age));
	vec3 terminal = vec3(wind_x * wind_share, -gravity_y / drag, wind_z * wind_share);
	float decay = exp(-drag * tick_dt);
	vec3 v = mix(terminal, motion.xyz, decay);
	vec3 p = state.xyz + terminal * tick_dt + (motion.xyz - v) / drag;
	vec2 cell = (p.xz - grid_origin.xz) * inv_dx;
	ivec2 c = ivec2(clamp(floor(cell), vec2(0.0), vec2(NX - 2, NZ - 2)));
	vec2 f = fract(cell);
	float surface = mix(mix(column_height(c), column_height(c + ivec2(1, 0)), f.x),
		mix(column_height(c + ivec2(0, 1)), column_height(c + ivec2(1)), f.x), f.y);
	float edge = min(min(cell.x, cell.y), min(float(NX - 1) - cell.x, float(NZ - 1) - cell.y));
	if (age >= life || edge <= 0.0 || p.y < surface || sample_hull_sdf_world(p) < 0.01) {
		traces[id].pos_age.w = -1.0;
		imageStore(spray_output, uv, vec4(0.0));
		return;
	}
	traces[id].pos_age = vec4(p, age);
	traces[id].vel_energy.xyz = v;
	float t = age / life;
	float fade = smoothstep(0.0, 4.0, edge) * smoothstep(0.0, mist ? 0.14 : 0.04, p.y - surface);
	float strength = motion.w * fade * smoothstep(0.0, mist ? 0.10 : 0.025, age)
		* (1.0 - smoothstep(0.38, 1.0, t));
	// Signed radius distinguishes soft mist from elongated flecks.
	float radius = mist ? -(0.12 + 0.48 * t) * (0.85 + 0.4 * size) : 0.0016 + 0.0045 * size * size;
	if (mist) strength /= 1.0 + 5.0 * t;
	imageStore(spray_output, uv, vec4(p, radius));
	imageStore(spray_output, uv + ivec2(1, 0), vec4(v, strength));
}

void main() {
	uint gid = gl_GlobalInvocationID.x;
	vec3 grid_origin = vec3(origin_x, origin_y, origin_z);

	// -------------------------------------------------------------------------
	// No other particle fields are read until seeding initializes them.
	if (pass_mode == 5u) {
		if (gid >= MAX_PARTICLES) return;
		if (gid == 0u) {
			free_count = int(MAX_PARTICLES);
			burst_cursor = 0u;
		}
		if (gid < spray_capacity) traces[gid].pos_age.w = -1.0;
		free_stack[gid] = gid;
		particles[gid].pos_state = vec4(0.0, 0.0, 0.0, -1.0);
		return;
	}

	if (pass_mode == 6u) {
		step_fine_spray(gid, grid_origin);
		return;
	}

	// PASS 0: Clear Eulerian grid + cache ocean column height/velocity (substep 0 only)
	// -------------------------------------------------------------------------
	if (pass_mode == 0u) {
		if (gid < GRID_CELLS) {
			uint b = gid * 4u;
			grid_atomic[b] = 0;
			grid_atomic[b + 1u] = 0;
			grid_atomic[b + 2u] = 0;
			grid_atomic[b + 3u] = 0;
		}
		if ((step_flags & 4u) != 0u && gid < uint(NX * NZ)) {
			if (gid == 0u) {
				seeded_count = 0;
				bursts_this_tick = 0u;
			}
			int iz = int(gid / uint(NX));
			int ix = int(gid % uint(NX));
			vec2 world_xz = vec2(origin_x + float(ix) * dx, origin_z + float(iz) * dx);
			vec2 src_xz = ocean_invert_horizontal_displacement(world_xz);
			vec3 disp;
			vec3 ovel;
			ocean_sample_displacement_and_velocity(src_xz, disp, ovel);
			float inter_h = sample_interaction_height(src_xz);
			ocean_cols[gid * 2u] = vec4(water_level + disp.y, ovel.x + drift_x, ovel.y, ovel.z + drift_z);
			ocean_cols[gid * 2u + 1u] = vec4(inter_h, src_xz, 0.0);
		}
		return;
	}

	// -------------------------------------------------------------------------
	// PASS 1: P2G Mass (quadratic B-spline mass scatter for exact Eulerian density)
	// -------------------------------------------------------------------------
	if (pass_mode == 1u) {
		if (gid >= MAX_PARTICLES) {
			return;
		}
		vec4 ps = particles[gid].pos_state;
		if (ps.w < 0.0 || particles[gid].c0.w > 0.0) {
			return;
		}
		vec3 gp = (ps.xyz - grid_origin) * inv_dx;
		ivec3 base = ivec3(floor(gp - 0.5));
		if (base.x < 1 || base.y < 1 || base.z < 1 || base.x >= NX - 3 || base.y >= NY - 3 || base.z >= NZ - 3) {
			return;
		}
		vec3 fx = gp - vec3(base);
		vec3 wx[3];
		bspline_weights(fx, wx[0], wx[1], wx[2]);

		const float p_mass = 1.0;
		for (int kz = 0; kz < 3; ++kz) {
			float wz = wx[kz].z;
			for (int ky = 0; ky < 3; ++ky) {
				float wyz = wx[ky].y * wz;
				for (int kx = 0; kx < 3; ++kx) {
					float w = wx[kx].x * wyz;
					int m_fix = int(round(w * p_mass * FIXED_SCALE));
					if (m_fix > 0) {
						uint idx = grid_index(base.x + kx, base.y + ky, base.z + kz);
						atomicAdd(grid_atomic[idx * 4u + 3u], m_fix);
					}
				}
			}
		}
		return;
	}

	// -------------------------------------------------------------------------
	// PASS 2: P2G Momentum + Weakly Compressible Liquid Pressure (Tait EOS)
	// -------------------------------------------------------------------------
	if (pass_mode == 2u) {
		if (gid >= MAX_PARTICLES) {
			return;
		}
		vec4 ps = particles[gid].pos_state;
		if (ps.w < 0.0 || particles[gid].c0.w > 0.0) {
			return;
		}
		vec3 gp = (ps.xyz - grid_origin) * inv_dx;
		ivec3 base = ivec3(floor(gp - 0.5));
		if (base.x < 1 || base.y < 1 || base.z < 1 || base.x >= NX - 3 || base.y >= NY - 3 || base.z >= NZ - 3) {
			return;
		}
		vec3 fx = gp - vec3(base);
		vec3 wx[3];
		bspline_weights(fx, wx[0], wx[1], wx[2]);

		// Gather current local Eulerian mass density at the particle (immune to J-drift).
		float local_mass = 0.0;
		for (int kz = 0; kz < 3; ++kz) {
			float wz = wx[kz].z;
			for (int ky = 0; ky < 3; ++ky) {
				float wyz = wx[ky].y * wz;
				for (int kx = 0; kx < 3; ++kx) {
					float w = wx[kx].x * wyz;
					uint idx = grid_index(base.x + kx, base.y + ky, base.z + kz);
					local_mass += w * (float(grid_atomic[idx * 4u + 3u]) * INV_FIXED_SCALE);
				}
			}
		}

		// Target rest mass per cell ~ 2.35 so undisturbed narrow-band ocean stays calm (zero boiling),
		// while hull displacement compresses cells above rest_density and fires strong incompressible
		// pressure gradients that launch thin overturning bow sheets along the 3D hull flare.
		const float rest_density = 2.35;
		const float stiffness = 32.0;
		float rho_ratio = clamp(local_mass / rest_density, 0.0, 2.8);
		// Non-negative liquid pressure (Tait EOS, gamma = 3): zero tensile stress so
		// water sheets stretch thin and break cleanly into droplets instead of clumping.
		float pressure = rho_ratio > 1.0 ? stiffness * (rho_ratio * rho_ratio * rho_ratio - 1.0) : 0.0;
		pressure = min(pressure, 85.0);

		vec3 vel = particles[gid].vel_info.xyz;
		mat3 C = mat3(
			particles[gid].c0.xyz,
			particles[gid].c1.xyz,
			particles[gid].c2.xyz
		);
		// Mild symmetric Newtonian viscosity inside dense cores for smooth liquid coherence.
		mat3 strain = 0.5 * (C + transpose(C));
		const float dyn_visc = 0.06;
		// MLS-MPM affine force-momentum matrix: M = m * C - dt * 4 * inv_dx^2 * V0 * (-p*I + mu*strain)
		// Using V0 = 1/rest_density in normalized cell units (dx cancels cleanly with dpos = (node-p)*dx).
		float coeff = -dt * 4.0 * inv_dx * inv_dx * (1.0 / rest_density);
		mat3 stress = mat3(
			vec3(-pressure, 0.0, 0.0),
			vec3(0.0, -pressure, 0.0),
			vec3(0.0, 0.0, -pressure)
		) + dyn_visc * strain;
		mat3 affine = C + (coeff * stress);

		for (int kz = 0; kz < 3; ++kz) {
			float wz = wx[kz].z;
			for (int ky = 0; ky < 3; ++ky) {
				float wyz = wx[ky].y * wz;
				for (int kx = 0; kx < 3; ++kx) {
					float w = wx[kx].x * wyz;
					vec3 dpos = (vec3(float(kx), float(ky), float(kz)) - fx) * dx;
					vec3 mom = w * (vel + affine * dpos);
					ivec3 m_fix = ivec3(round(mom * FIXED_SCALE));
					uint b = grid_index(base.x + kx, base.y + ky, base.z + kz) * 4u;
					if (m_fix.x != 0) atomicAdd(grid_atomic[b], m_fix.x);
					if (m_fix.y != 0) atomicAdd(grid_atomic[b + 1u], m_fix.y);
					if (m_fix.z != 0) atomicAdd(grid_atomic[b + 2u], m_fix.z);
				}
			}
		}
		return;
	}

	// -------------------------------------------------------------------------
	// PASS 3: Grid Update + Open-Ocean Coupling + 3D Hull SDF + Narrow-Band Seeding
	// -------------------------------------------------------------------------
	if (pass_mode == 3u) {
		if (gid >= GRID_CELLS) {
			return;
		}
		int iz = int(gid / uint(NX * NY));
		int rem = int(gid % uint(NX * NY));
		int iy = rem / NX;
		int ix = rem % NX;

		vec3 node_pos = grid_origin + vec3(float(ix), float(iy), float(iz)) * dx;
		vec4 ocol = ocean_cols[uint(iz * NX + ix) * 2u];
		float ocean_y = ocol.x;
		vec3 ocean_v = ocol.yzw;

		uint b = gid * 4u;
		float mass = float(grid_atomic[b + 3u]) * INV_FIXED_SCALE;

		if (mass > 1e-4) {
			vec3 vel = vec3(
				float(grid_atomic[b]),
				float(grid_atomic[b + 1u]),
				float(grid_atomic[b + 2u])
			) * (INV_FIXED_SCALE / mass);

			// Gravity
			vel.y -= gravity_y * dt;

			// Support submerged particles up to the free surface. Relax only
			// slowly near the hull so the pressure-driven run-up can escape.
			float below_surf = ocean_y - node_pos.y;
			float d_hull_pre = sample_hull_sdf_world(node_pos);
			float submerged = smoothstep(-0.20 * dx, 0.65 * dx, below_surf);
			float open_water = smoothstep(0.5 * dx, 5.0 * dx, d_hull_pre);
			float deep = smoothstep(1.2 * dx, 4.2 * dx, below_surf);
			float grav_canceled = submerged * mix(0.85, 1.0, max(deep, open_water));
			vel.y += gravity_y * dt * grav_canceled;
			float relax = submerged * mix(1.5, 21.0, max(deep, open_water));
			vel = mix(vel, ocean_v, min(dt * relax, 0.88));

			// Smooth perimeter sponge layer (outer 10 cells of the horizontal domain) gently
			// matches open-ocean orbital velocity with zero abrupt cutoff cliff so incoming
			// wave fronts and newly seeded boundary rows never form a straight shock line.
			int edge_dist = min(min(ix, NX - 1 - ix), min(iz, NZ - 1 - iz));
			if (edge_dist < 10) {
				float sp = 1.0 - smoothstep(1.5, 10.0, float(edge_dist));
				sp *= sp;
				if (below_surf > -0.35 * dx) {
					float extra_grav = max(sp * 0.65 - grav_canceled, 0.0);
					vel.y += gravity_y * dt * extra_grav;
					vel = mix(vel, ocean_v, clamp(sp * 0.55, 0.0, 0.72));
				} else {
					// Gently damp any stray boundary-edge overshoot toward ocean velocity.
					vel = mix(vel, ocean_v, sp * 0.25);
				}
			}
			// Open horizontal outflow boundaries on X/Z so diverging bow/shoulder waves leave
			// the sliding domain cleanly and recycle into the free pool instead of reflecting
			// off artificial side walls. Keep only vertical domain floor/ceiling clamps.
			if (iy < 2 && vel.y < 0.0) vel.y = 0.0;
			if (iy > NY - 3 && vel.y > 0.0) vel.y = 0.0;

			// 3D Hull SDF Rigid-Body Free-Slip Coupling:
			// Water colliding with the flared bow, hull sides, deck or cannons is redirected
			// tangentially along the exact 3D hull surface normal, naturally forming thin
			// overturning bow wave sheets and deck overtopping flows.
			if (d_hull_pre < 2.0 * dx) {
				vec3 hull_n;
				float phi = sample_hull_sdf_and_normal(node_pos, hull_n);
				vec3 v_ship = ship_velocity_at(node_pos);
				// A narrow band lacks the deeper water that redirects a bow impact
				// back upwards. Recover part of its stagnation head at the waterline,
				// directed out of the hull. A target speed bounds repeated impulses.
				float impact = max(dot(v_ship - ocean_v, hull_n), 0.0);
				float side = length(hull_n.xz);
				float surface = 1.0 - smoothstep(0.5 * dx, 2.2 * dx, abs(below_surf));
				float push = (1.0 - smoothstep(0.45 * dx, 2.0 * dx, phi)) * surface;
				if (impact > 0.3 && side > 0.3 && push > 0.0) {
					vec2 outward = hull_n.xz / side;
					float speed = min(impact, 7.5) * smoothstep(0.3, 0.75, side);
					vec3 jet = vec3(outward.x, 0.68, outward.y);
					float deficit = max(speed - dot(vel - ocean_v, jet) / dot(jet, jet), 0.0);
					vel += jet * deficit * push * min(1.0, dt * 125.0);
				}
				vec3 v_rel = vel - v_ship;
				float vn = dot(v_rel, hull_n);
				if (phi < 0.55 * dx && vn < 0.0) {
					// Free-slip normal projection + tiny hull friction (0.04) preserves energetic sheet run-up.
					vec3 v_tan = v_rel - hull_n * vn;
					v_rel = v_tan * 0.96;
				}
				if (phi < 0.0) {
					// Gentle depenetration outward along hull normal so hull interior stays dry.
					v_rel += hull_n * min(-phi / max(dt, 1e-4) * 0.42, 7.5);
				}
				vel = v_ship + v_rel;
			}

			// CFL speed cap keeps MLS-MPM unconditionally stable.
			float max_speed = 0.44 * dx / max(dt, 1e-4);
			float spd = length(vel);
			if (spd > max_speed) {
				vel *= (max_speed / spd);
			}

			grid_vel[gid] = vec4(vel, mass);
		} else {
			grid_vel[gid] = vec4(0.0);
		}

		// Narrow-band inflow particle seeding on final substep:
		// Keep full narrow-band seeding ahead of and beside the hull so bow impacts always
		// meet full-density seawater, while masking out the trailing wake shadow directly
		// behind the moving hull so the stern cavity closes purely by real displaced fluid
		// instead of colliding with newly spawned stationary particles.
		bool is_last = (step_flags & 1u) != 0u;
		bool is_warmup = (step_flags & 2u) != 0u;
		if (is_last && sdf_min_valid.w > 0.5) {
			if (ix >= 2 && ix < NX - 2 && iz >= 2 && iz < NZ - 2 && iy >= 2 && iy < NY - 3) {
				float depth_below = ocean_y - node_pos.y;
				float seed_mass_cap = is_warmup ? 0.85 : 0.55;
				// Seed within 3.6 cells below the instantaneous ocean surface.
				if (depth_below >= -0.15 * dx && depth_below <= 3.6 * dx && mass < seed_mass_cap) {
					bool in_wake_shadow = false;
					if (!is_warmup) {
						vec2 through_water = lin_vel_layer.xz - ocean_v.xz;
						float ship_spd = length(through_water);
						if (ship_spd > 0.35) {
							vec2 fwd_xz = through_water / ship_spd;
							vec2 right_xz = vec2(-fwd_xz.y, fwd_xz.x);
							vec2 rel_xz = node_pos.xz - ship_origin.xz;
							float behind = -dot(rel_xz, fwd_xz);
							float side = abs(dot(rel_xz, right_xz));
							float half_beam = 0.5 * min(sdf_span.x, sdf_span.z);
							float half_len = 0.5 * max(sdf_span.x, sdf_span.z);
							if (behind > 0.05 * half_len && behind < 2.25 * half_len && side < half_beam + 1.5) {
								in_wake_shadow = true;
							}
						}
					}
					if (!in_wake_shadow) {
						float phi_seed = sample_hull_sdf_world(node_pos);
						if (phi_seed > 0.65 * dx && !over_deck(node_pos, true)) {
							int want = (is_warmup ? (mass < 0.25) : (mass < 0.15)) ? 2 : 1;
							for (int s = 0; s < want; ++s) {
								int cur_seeded = atomicAdd(seeded_count, 1);
								if (uint(cur_seeded) >= seed_budget) {
									break;
								}
								uint pid;
								if (!pop_free_particle(pid)) {
									break;
								}
								uint h = hash_u32(gid * 37u + frame_index * 1013u + uint(s) * 7919u);
								vec3 jitter = vec3(
									rand01(h + 1u) - 0.5,
									rand01(h + 2u) - 0.5,
									rand01(h + 3u) - 0.5
								) * (0.75 * dx);
								vec3 spawn_p = node_pos + jitter;
								spawn_p.y = min(spawn_p.y, ocean_y - 0.14 * dx);
								particles[pid].pos_state = vec4(spawn_p, 0.0);
								particles[pid].vel_info = vec4(ocean_v, 0.0);
								particles[pid].c0 = vec4(0.0);
								particles[pid].c1 = vec4(0.0);
								particles[pid].c2 = vec4(0.0);
							}
						}
					}
				}
			}
		}
		return;
	}

	// -------------------------------------------------------------------------
	// PASS 4: G2P + Advect + Hull Pushout + Recycle + Anisotropic Render Output
	// -------------------------------------------------------------------------
	if (pass_mode == 4u) {
		if (gid >= MAX_PARTICLES) {
			return;
		}
		bool is_last = (step_flags & 1u) != 0u;
		vec4 ps = particles[gid].pos_state;
		if (ps.w < 0.0) {
			if (is_last) {
				render_elems[gid].pos_radius = vec4(0.0);
			}
			return;
		}

		// Seeds arrive after P2G. The current grid has no contribution from
		// them yet, so preserve their orbital velocity for the next substep.
		if (ps.w == 0.0) {
			particles[gid].pos_state.w = dt;
			render_elems[gid].pos_radius = vec4(0.0);
			return;
		}
		vec3 pos = ps.xyz;
		vec3 gp = (pos - grid_origin) * inv_dx;
		ivec3 base = ivec3(floor(gp - 0.5));
		if (base.x < 1 || base.y < 1 || base.z < 1 || base.x >= NX - 3 || base.y >= NY - 3 || base.z >= NZ - 3) {
			particles[gid].pos_state = vec4(0.0, 0.0, 0.0, -1.0);
			push_free_particle(gid);
			if (is_last) {
				render_elems[gid].pos_radius = vec4(0.0);
			}
			return;
		}

		vec3 fx = gp - vec3(base);
		vec3 wx[3];
		bspline_weights(fx, wx[0], wx[1], wx[2]);

		vec3 new_v = vec3(0.0);
		mat3 new_C = mat3(0.0);
		float local_mass = 0.0;
		vec3 mass_grad = vec3(0.0);

		float flight = particles[gid].c0.w;
		if (flight > 0.0) {
			// Detached droplets carry no grid stress. Smaller drops follow the wind faster.
			new_v = particles[gid].vel_info.xyz;
			new_v.y -= gravity_y * dt;
			float drag = mix(1.4, 0.35, rand01(gid));
			new_v += (vec3(wind_x, 0.0, wind_z) - new_v) * (1.0 - exp(-drag * dt));
			flight += dt;
		} else {
			for (int kz = 0; kz < 3; ++kz) {
				float wz = wx[kz].z;
				for (int ky = 0; ky < 3; ++ky) {
					float wyz = wx[ky].y * wz;
					for (int kx = 0; kx < 3; ++kx) {
						float w = wx[kx].x * wyz;
						uint idx = grid_index(base.x + kx, base.y + ky, base.z + kz);
						vec4 gv = grid_vel[idx];
						vec3 dpos = (vec3(float(kx), float(ky), float(kz)) - fx) * dx;
						new_v += w * gv.xyz;
						new_C += outerProduct(w * gv.xyz, dpos) * (4.0 * inv_dx * inv_dx);
						if (is_last) {
							local_mass += w * gv.w;
							mass_grad += w * gv.w * dpos * (4.0 * inv_dx * inv_dx);
						}
					}
				}
			}

			// Clamp APIC affine matrix norm gently for unconditional long-run stability.
			new_C *= 0.985;
			float c_norm = sqrt(dot(new_C[0], new_C[0]) + dot(new_C[1], new_C[1]) + dot(new_C[2], new_C[2]));
			if (c_norm > 45.0) {
				new_C *= (45.0 / c_norm);
			}
		}

		// Advect particle
		pos += new_v * dt;

		// Particle-level 3D hull SDF anti-penetration guard.
		vec3 hull_n;
		float phi = sample_hull_sdf_and_normal(pos, hull_n);
		if (phi < 0.02) {
			vec3 v_ship = ship_velocity_at(pos);
			pos += hull_n * (0.025 - phi);
			vec3 v_rel = new_v - v_ship;
			float vn = dot(v_rel, hull_n);
			if (vn < 0.0) {
				new_v = v_ship + (v_rel - hull_n * vn) * 0.96;
			}
			phi = 0.025;
		}

		// Check updated grid bounds and ocean narrow-band depth for recycling.
		// Bilinearly interpolate cached ocean_cols so height_excess is continuous across
		// steep wave slopes with zero column-step quantization.
		vec3 gp_new = (pos - grid_origin) * inv_dx;
		vec2 cg = clamp(gp_new.xz, vec2(0.0), vec2(float(NX - 1), float(NZ - 1)));
		ivec2 c0 = ivec2(floor(cg));
		ivec2 c1 = min(c0 + ivec2(1), ivec2(NX - 1, NZ - 1));
		vec2 cf = cg - vec2(c0);
		uint i00 = uint(c0.y * NX + c0.x) * 2u;
		uint i10 = uint(c0.y * NX + c1.x) * 2u;
		uint i01 = uint(c1.y * NX + c0.x) * 2u;
		uint i11 = uint(c1.y * NX + c1.x) * 2u;
		vec4 ocol = mix(
			mix(ocean_cols[i00], ocean_cols[i10], cf.x),
			mix(ocean_cols[i01], ocean_cols[i11], cf.x),
			cf.y
		);
		float ocean_y = ocol.x;
		vec3 ocean_v = ocol.yzw;
		vec3 interaction = mix(
			mix(ocean_cols[i00 + 1u].xyz, ocean_cols[i10 + 1u].xyz, cf.x),
			mix(ocean_cols[i01 + 1u].xyz, ocean_cols[i11 + 1u].xyz, cf.x),
			cf.y
		);
		float inter_h = interaction.x;

		bool out_box = (
			gp_new.x < 1.5 || gp_new.x > float(NX) - 2.5
			|| gp_new.y < 1.5 || gp_new.y > float(NY) - 2.5
			|| gp_new.z < 1.5 || gp_new.z > float(NZ) - 2.5
		);
		// Recycle particles that sink below the narrow-band floor outside the hull.
		bool too_deep = (pos.y < ocean_y - 4.6 * dx) && (phi > 0.35);
		bool reentry = flight > 0.0 && pos.y <= ocean_y + inter_h;
		if (reentry && !out_box && phi > 0.04 && !over_deck(pos, true)) {
			deposit_spray(interaction.yz, ocean_v.y - new_v.y);
		}
		bool landed = reentry || (flight > 0.0 && (phi < 0.04 || flight > 1.8));
		if (out_box || too_deep || landed || (phi < dx && over_deck(pos, false))) {
			particles[gid].pos_state = vec4(0.0, 0.0, 0.0, -1.0);
			push_free_particle(gid);
			if (is_last) {
				render_elems[gid].pos_radius = vec4(0.0);
			}
			return;
		}

		// Track true 3D ship-impact disturbance:
		// Near the hull (phi < 1.8 m), compare directly against ocean_y so the full bow wave
		// sheet and slamming run-up render without being subtracted by GREOceanInteraction's
		// own bow crest. Farther out (phi > 1.8..3.8 m), include inter_h so smooth diverging
		// Kelvin wake crests stay owned by the main ocean mesh.
		float far_wake_t = smoothstep(1.8, 3.8, phi);
		float drawn_ocean_y = ocean_y + max(inter_h, 0.0) * far_wake_t;
		float height_excess = pos.y - drawn_ocean_y;
		float vel_excess = length(new_v - ocean_v);
		vec3 v_ship_here = ship_velocity_at(pos);
		// Use hull motion relative to ambient ocean_v (not post-projection tangential new_v)
		// so the entire windward bow, forward shoulders and downward-slamming flare receive
		// full excitation while the leeward stern transom stays quiet.
		float windward_vn = max(dot(v_ship_here - ocean_v, hull_n), 0.0);
		float impact_weight = smoothstep(0.15, 1.6, windward_vn) + smoothstep(0.12, 0.42, height_excess) * 0.85;
		float prev_disturb = particles[gid].vel_info.w;
		float hull_hit = (1.0 - smoothstep(0.25, 1.55, phi)) * clamp(impact_weight, 0.0, 1.0) * smoothstep(-0.22, 0.05, height_excess);
		float breaking_crest = smoothstep(0.20, 0.52, height_excess) * smoothstep(0.9, 2.8, vel_excess);
		float airborne_jet = smoothstep(0.36, 0.80, height_excess);
		float inst_disturb = clamp(hull_hit + breaking_crest + airborne_jet, 0.0, 1.0);
		// Retain disturbance across ballistic arcs and decay smoothly once settled.
		float decay_rate = height_excess > 0.14 ? 0.45 : (phi > 3.0 ? 3.2 : 2.0);
		float disturb = max(inst_disturb, prev_disturb * exp(-dt * decay_rate));

		// Air entrainment follows compressive impacts and breaking tips. Carry it
		// along with the particle so the froth persists briefly past the impact.
		float churn = smoothstep(0.8, 4.5, vel_excess) * max(hull_hit, breaking_crest);
		float air = max(churn, particles[gid].c1.w * exp(-dt * 2.4));

		// Peel a fraction of the fast, exposed sheet into ballistic drops. The
		// launch follows the outgoing liquid, with lateral scatter at the crest.
		if (is_last && flight == 0.0 && height_excess > 0.22 * dx && new_v.y > 0.35 && phi > 0.04) {
			float exposed = 1.0 - smoothstep(0.55, 2.35, local_mass);
			uint seed = hash_u32(gid + frame_index * 7919u);
			if (rand01(seed) < exposed * churn * min(1.0, 3.0 * dt * 12.0)) {
				vec3 scatter = vec3(rand01(seed + 1u) - 0.5, rand01(seed + 2u), rand01(seed + 3u) - 0.5);
				new_v += scatter * min(vel_excess * 0.55, 3.0);
				flight = dt;
				float energy = smoothstep(1.1, 5.5, vel_excess);
				if (energy > 0.02) shed_spray(pos, new_v, energy, seed);
			}
		}
		particles[gid].pos_state = vec4(pos, ps.w + dt);
		particles[gid].vel_info = vec4(new_v, disturb);
		particles[gid].c0 = vec4(new_C[0], flight);
		particles[gid].c1 = vec4(new_C[1], air);
		particles[gid].c2 = vec4(new_C[2], 0.0);

		// Output compact anisotropic render element on the final substep.
		if (is_last) {
			// Seamless ocean-to-3D transition:
			// - Near the hull (phi < 1.8 m): render full bow wave sheets & run-up right off the sea.
			// - Farther out (phi > 3.5 m): fade smoothly into airborne/breaking spray above the
			//   drawn Kelvin wave surface so smooth wake crests merge back into the ocean.
			float edge_m = min(
				min(gp_new.x - 1.5, float(NX) - 2.5 - gp_new.x),
				min(gp_new.z - 1.5, float(NZ) - 2.5 - gp_new.z)
			);
			float border_fade = smoothstep(1.5, 9.0, edge_m);
			float near_hull_t = 1.0 - smoothstep(1.8, 4.2, phi);
			float min_elev = mix(0.18, -0.08, near_hull_t);
			float max_elev = mix(0.45, 0.14, near_hull_t);
			float elev_vis = smoothstep(min_elev, max_elev, height_excess);
			float far_energy = mix(
				clamp(smoothstep(1.2, 3.2, vel_excess) + smoothstep(0.32, 0.72, height_excess), 0.0, 1.0),
				1.0,
				near_hull_t
			);
			if (flight > 0.0) {
				elev_vis = smoothstep(0.0, 0.12, height_excess) * (1.0 - smoothstep(1.35, 1.8, flight));
				far_energy = 1.0;
			}
			float vis = clamp(elev_vis * far_energy * smoothstep(0.18, 0.46, disturb) * border_fade * ship_origin.w, 0.0, 1.0);

			if (vis < 0.02) {
				render_elems[gid].pos_radius = vec4(0.0);
				return;
			}

			// Yu & Turk (2013) + Ihmsen (2012) multi-scale anisotropic kernel:
			// - Dense coherent surface sheet (local_mass >= 1.1): flatten along surface normal
			//   n = -normalize(mass_grad), stretch broadly along the 2D sheet tangent plane.
			// - High-energy / sparse crest tips (low local_mass or high relative speed): tear
			//   into crisp multi-scale ballistic spray droplets (never uniform balls!).
			float sparse_t = 1.0 - smoothstep(0.28, 1.25, local_mass);
			float weber_t = smoothstep(2.2, 6.2, vel_excess) * smoothstep(0.15, 0.65, height_excess);
			float spray_t = flight > 0.0 ? 1.0 : max(sparse_t, weber_t * 0.72);
			uint h = hash_u32(gid * 2654435761u);
			float size_var = mix(0.62, 1.32, rand01(h));

			vec3 surf_n = length(mass_grad) > 1e-3 ? normalize(-mass_grad) : vec3(0.0, 1.0, 0.0);
			vec3 v_rel_ocean = new_v - ocean_v;
			vec3 v_tan = v_rel_ocean - surf_n * dot(v_rel_ocean, surf_n);
			vec3 t1;
			if (length(v_tan) > 0.18) {
				t1 = normalize(v_tan);
			} else {
				vec3 ref = abs(surf_n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
				t1 = normalize(cross(surf_n, ref));
			}
			vec3 t2 = normalize(cross(surf_n, t1));

			// Sheet particles: thin normal radius, broad elliptical tangent footprint.
			// Breakup keeps dense sheets broad. Detached drops are finer and streak along velocity.
			float sheet_r = dx * 0.56 * vis;
			float spray_r = min(dx, 0.19) * mix(0.035, 0.105, rand01(gid)) * vis;
			float base_r = mix(sheet_r, spray_r, spray_t) * size_var;

			float v_spd = length(v_rel_ocean);
			float stretch1 = mix(clamp(1.30 + v_spd * 0.15, 1.30, 2.50), clamp(1.0 + v_spd * 0.26, 1.0, 3.0), spray_t);
			float stretch2 = mix(1.40, 0.80, spray_t);

			vec3 major_dir = spray_t > 0.45 && v_spd > 0.4 ? normalize(v_rel_ocean) : t1;
			vec3 minor_dir = spray_t > 0.45 ? normalize(cross(major_dir, abs(major_dir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0))) : t2;

			render_elems[gid].pos_radius = vec4(pos, base_r);
			render_elems[gid].axis1_thick = vec4(major_dir * (base_r * stretch1), vis * mix(1.0, 0.42, spray_t));
			render_elems[gid].axis2_spray = vec4(minor_dir * (base_r * stretch2), max(spray_t, 0.48 * air));
		}
		return;
	}
}
