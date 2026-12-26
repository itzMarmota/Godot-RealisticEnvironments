#[compute]
#version 460
/*
 * Local Narrow-Band GPU MLS-MPM (Hu et al., SIGGRAPH 2018) 3D liquid solver coupled to
 * the multi-cascade FFT ocean surface (Chentanez & Muller 2015; Ferstl et al. 2016) and
 * a baked 3D solid hull Signed Distance Field (hull_sdf_3d).
 *
 * Pass modes:
 *   0: Clear Eulerian grid + cache ocean surface column height & orbital velocity (104x104).
 *   1: P2G Pass 1 (Mass) — scatter particle mass to 3x3x3 quadratic B-spline nodes.
 *   2: P2G Pass 2 (Momentum + Tait Liquid Pressure) — Eulerian density-based pressure EOS
 *      (p >= 0, zero tensile stress so free surfaces curl into thin sheets and tear cleanly
 *      into multi-scale spray droplets) + APIC affine momentum transfer.
 *   3: Grid Update — gravity, narrow-band open-ocean boundary & sponge coupling, 3D hull
 *      SDF rigid-body free-slip collision, and narrow-band inflow particle seeding.
 *   4: G2P + Advect — APIC velocity & affine gradient update, hull anti-penetration,
 *      out-of-domain recycling, and (on final substep) Yu & Turk anisotropic surface kernel
 *      + Ihmsen spray scale emission into FluidRenderBuffer.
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
	vec4 c0;        // APIC C row 0 (xyz), w = unused
	vec4 c1;        // APIC C row 1 (xyz), w = unused
	vec4 c2;        // APIC C row 2 (xyz), w = unused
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
	vec4 lin_vel_pad;      // xyz = ship world linear velocity
	vec4 ang_vel_pad;      // xyz = ship world angular velocity
	vec4 ship_origin;      // xyz = ship world origin, w = intensity_scale
	vec4 interaction_win;  // xy = window centre xz, z = half size (m), w = 1/size (0 = disabled)
};

layout(std430, set = 0, binding = 1) coherent restrict buffer MpmParticleBuffer {
	MpmParticle particles[];
};

// Free particle pool stack: header[0] = free_count (top of stack), header[1] = active_seeded_this_tick.
layout(std430, set = 0, binding = 2) coherent restrict buffer MpmFreeListBuffer {
	int free_count;
	int seeded_count;
	int _pad0;
	int _pad1;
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
//   [2*c+1] = (drawn_interaction_height, 0, 0, 0) sampled at the exact inverted rest XZ.
layout(std430, set = 0, binding = 5) coherent restrict buffer MpmOceanColumnBuffer {
	vec4 ocean_cols[];
};

// Compact anisotropic render elements consumed by fluid_splat.glsl.
layout(std430, set = 0, binding = 6) restrict writeonly buffer FluidRenderBuffer {
	FluidRenderElem render_elems[];
};

// 3D solid hull SDF texture (R16F, meters, body space).
layout(set = 0, binding = 7) uniform sampler3D hull_sdf_3d;

// Ocean wave displacement & velocity sampling + interactive wave height map (set 1).
#define OCEAN_SAMPLING_SET 1
#define OCEAN_CASCADE_BUFFER_BINDING 0
#define OCEAN_DISPLACEMENT_A_BINDING 1
#define OCEAN_DISPLACEMENT_B_BINDING 2

layout(set = 1, binding = 3) uniform sampler2D interaction_map;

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
	float sim_time;
	float gravity_y;
	uint seed_budget;
	uint frame_index;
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

vec3 ship_velocity_at(vec3 world_pos) {
	vec3 r = world_pos - ship_origin.xyz;
	return lin_vel_pad.xyz + cross(ang_vel_pad.xyz, r);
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

void main() {
	uint gid = gl_GlobalInvocationID.x;
	vec3 grid_origin = vec3(origin_x, origin_y, origin_z);

	// -------------------------------------------------------------------------
	// PASS 0: Clear Eulerian grid + cache ocean column height/velocity (substep 0 only)
	// -------------------------------------------------------------------------
	if (pass_mode == 0u) {
		if (gid < GRID_CELLS) {
			uint b = gid * 4u;
			grid_atomic[b] = 0;
			grid_atomic[b + 1u] = 0;
			grid_atomic[b + 2u] = 0;
			grid_atomic[b + 3u] = 0;
			grid_vel[gid] = vec4(0.0);
		}
		if ((step_flags & 4u) != 0u && gid < uint(NX * NZ)) {
			int iz = int(gid / uint(NX));
			int ix = int(gid % uint(NX));
			vec2 world_xz = vec2(origin_x + float(ix) * dx, origin_z + float(iz) * dx);
			vec2 src_xz = ocean_invert_horizontal_displacement(world_xz);
			vec3 disp;
			vec3 ovel;
			ocean_sample_displacement_and_velocity(src_xz, disp, ovel);
			float inter_h = sample_interaction_height(src_xz);
			ocean_cols[gid * 2u] = vec4(water_level + disp.y, ovel.x, ovel.y, ovel.z);
			ocean_cols[gid * 2u + 1u] = vec4(inter_h, 0.0, 0.0, 0.0);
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
		if (ps.w < 0.0) {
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
		if (ps.w < 0.0) {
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

			// Open-ocean narrow-band bottom floor & hydrostatic support (Ferstl et al. 2016):
			// Away from the hull, support submerged cells all the way up to the instantaneous
			// FFT surface so calm/storm waves ride smoothly at ocean_v without free-falling
			// into the floor and triggering spurious density-bounce shock lines. Near the hull,
			// relax support near the free surface so bow-impacted water behaves as full 3D
			// free-surface MLS-MPM liquid; airborne sheets (below_surf < 0) always fly freely.
			float band_depth = 4.2 * dx;
			float below_surf = ocean_y - node_pos.y;
			float d_hull_pre = sample_hull_sdf_world(node_pos);
			float grav_canceled = 0.0;
			if (below_surf > -0.10 * dx && d_hull_pre > 0.45 * dx) {
				float open_t = smoothstep(2.4, 5.0, d_hull_pre);
				float sub_deep = smoothstep(0.4 * dx, band_depth, below_surf);
				float sub_open = smoothstep(-0.10 * dx, 1.2 * dx, below_surf);
				float sub_t = mix(sub_deep, max(sub_deep, sub_open), open_t);
				if (sub_t > 0.0) {
					// Cancel gravity on supported ocean water and relax smoothly toward ocean_v.
					vel.y += gravity_y * dt * sub_t;
					grav_canceled = sub_t;
					float relax = clamp(dt * (5.0 + 16.0 * sub_t), 0.0, 0.88);
					vel = mix(vel, ocean_v, relax * sub_t);
				}
			}

			// Smooth perimeter sponge layer (outer 10 cells of the horizontal domain) gently
			// matches open-ocean orbital velocity with zero abrupt cutoff cliff so incoming
			// wave fronts and newly seeded boundary rows never form a straight shock line.
			int edge_dist = min(min(ix, NX - 1 - ix), min(iz, NZ - 1 - iz));
			if (edge_dist < 10) {
				float sp = smoothstep(10.0, 1.5, float(edge_dist));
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
			vec3 hull_n;
			float phi = sample_hull_sdf_and_normal(node_pos, hull_n);
			if (phi < 0.55 * dx) {
				vec3 v_ship = ship_velocity_at(node_pos);
				vec3 v_rel = vel - v_ship;
				float vn = dot(v_rel, hull_n);
				if (vn < 0.0) {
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
						float ship_spd = length(lin_vel_pad.xz);
						if (ship_spd > 0.35) {
							vec2 fwd_xz = lin_vel_pad.xz / ship_spd;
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
						if (phi_seed > 0.65 * dx) {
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
					local_mass += w * gv.w;
					mass_grad += w * gv.w * dpos * (4.0 * inv_dx * inv_dx);
				}
			}
		}

		// Clamp APIC affine matrix norm gently for unconditional long-run stability.
		new_C *= 0.985;
		float c_norm = sqrt(dot(new_C[0], new_C[0]) + dot(new_C[1], new_C[1]) + dot(new_C[2], new_C[2]));
		if (c_norm > 45.0) {
			new_C *= (45.0 / c_norm);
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
		float inter_h = mix(
			mix(ocean_cols[i00 + 1u].x, ocean_cols[i10 + 1u].x, cf.x),
			mix(ocean_cols[i01 + 1u].x, ocean_cols[i11 + 1u].x, cf.x),
			cf.y
		);

		bool out_box = (
			gp_new.x < 1.5 || gp_new.x > float(NX) - 2.5
			|| gp_new.y < 1.5 || gp_new.y > float(NY) - 2.5
			|| gp_new.z < 1.5 || gp_new.z > float(NZ) - 2.5
		);
		// Recycle particles that sink below the narrow-band floor outside the hull.
		bool too_deep = (pos.y < ocean_y - 4.6 * dx) && (phi > 0.35);
		if (out_box || too_deep) {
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
		float hull_hit = smoothstep(1.55, 0.25, phi) * clamp(impact_weight, 0.0, 1.0) * smoothstep(-0.22, 0.05, height_excess);
		float breaking_crest = smoothstep(0.20, 0.52, height_excess) * smoothstep(0.9, 2.8, vel_excess);
		float airborne_jet = smoothstep(0.36, 0.80, height_excess);
		float inst_disturb = clamp(hull_hit + breaking_crest + airborne_jet, 0.0, 1.0);
		// Retain disturbance across ballistic arcs and decay smoothly once settled.
		float decay_rate = height_excess > 0.14 ? 0.45 : (phi > 3.0 ? 3.2 : 2.0);
		float disturb = max(inst_disturb, prev_disturb * exp(-dt * decay_rate));

		particles[gid].pos_state = vec4(pos, ps.w + dt);
		particles[gid].vel_info = vec4(new_v, disturb);
		particles[gid].c0 = vec4(new_C[0], 0.0);
		particles[gid].c1 = vec4(new_C[1], 0.0);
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
			float sparse_t = 1.0 - smoothstep(0.35, 1.45, local_mass);
			float weber_t = smoothstep(2.2, 6.2, vel_excess) * smoothstep(0.15, 0.65, height_excess);
			float spray_t = clamp(max(sparse_t, weber_t * 0.85), 0.0, 1.0);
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
			// Spray droplets: small base radius (3.5..9 cm), velocity-streaked.
			float sheet_r = dx * 0.56 * vis;
			float spray_r = dx * mix(0.13, 0.30, rand01(h + 7u)) * vis;
			float base_r = mix(sheet_r, spray_r, spray_t) * size_var;

			float v_spd = length(v_rel_ocean);
			float stretch1 = mix(clamp(1.30 + v_spd * 0.15, 1.30, 2.50), clamp(1.0 + v_spd * 0.12, 1.0, 2.20), spray_t);
			float stretch2 = mix(1.40, 0.80, spray_t);

			vec3 major_dir = spray_t > 0.45 && v_spd > 0.4 ? normalize(v_rel_ocean) : t1;
			vec3 minor_dir = spray_t > 0.45 ? normalize(cross(major_dir, abs(major_dir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0))) : t2;

			render_elems[gid].pos_radius = vec4(pos, base_r);
			render_elems[gid].axis1_thick = vec4(major_dir * (base_r * stretch1), vis * mix(1.0, 0.42, spray_t));
			render_elems[gid].axis2_spray = vec4(minor_dir * (base_r * stretch2), spray_t);
		}
		return;
	}
}
