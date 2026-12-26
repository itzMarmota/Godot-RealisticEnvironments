#[compute]
#version 460
/*
 * Parallel reduction of each active ship's deck water volume and volume-weighted local
 * centre of mass (GREOceanDeckWater -> GREBuoyantBody two-way load feedback).
 *
 * Dispatched with [1, 1, active_ship_count] workgroups of 256 threads: each workgroup
 * reduces all 128 x 256 cells of one ship layer into loads[layer] =
 * vec4(volume_m3, com_local_x, com_local_y, com_local_z).
 */

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct DeckShip {
	mat4 local_to_world;
	mat4 world_to_local;
	vec4 grid_params;
	vec4 hull_params;
	vec4 body_linear_vel;
	vec4 body_angular_local;
	vec4 body_accel_local;
	vec4 body_ang_accel_local;
	vec4 water_vel_world;
};

layout(std430, set = 0, binding = 0) restrict readonly buffer DeckShipBuffer {
	DeckShip ships[];
};

layout(rgba32f, set = 0, binding = 1) restrict readonly uniform image2DArray topo_img;
layout(rgba32f, set = 0, binding = 2) restrict readonly uniform image2DArray state_img;

layout(std430, set = 0, binding = 3) restrict writeonly buffer DeckLoadBuffer {
	vec4 loads[];
};

shared vec4 shared_sums[256];

void main() {
	uint tid = gl_LocalInvocationID.x;
	int layer = int(gl_WorkGroupID.z);
	DeckShip ship = ships[layer];
	ivec3 dim = imageSize(topo_img);
	uint total_cells = uint(dim.x * dim.y);
	float dx = ship.grid_params.z;
	float dz = ship.grid_params.w;
	float cell_area = dx * dz;

	vec4 acc = vec4(0.0); // [vol, vol * x, vol * y, vol * z]
	for (uint idx = tid; idx < total_cells; idx += 256u) {
		int iz = int(idx / uint(dim.x));
		int ix = int(idx - uint(iz * dim.x));
		vec4 topo = imageLoad(topo_img, ivec3(ix, iz, layer));
		if (topo.g < 0.5) {
			continue;
		}
		float h = imageLoad(state_img, ivec3(ix, iz, layer)).r;
		if (h > 0.002) {
			float vol = h * cell_area;
			vec2 lxz = ship.grid_params.xy + (vec2(float(ix), float(iz)) + 0.5) * vec2(dx, dz);
			float ly = topo.r + 0.5 * h;
			acc += vec4(vol, vol * lxz.x, vol * ly, vol * lxz.y);
		}
	}

	shared_sums[tid] = acc;
	barrier();

	for (uint stride = 128u; stride > 0u; stride >>= 1u) {
		if (tid < stride) {
			shared_sums[tid] += shared_sums[tid + stride];
		}
		barrier();
	}

	if (tid == 0u) {
		vec4 total = shared_sums[0];
		if (total.x > 1e-4) {
			loads[layer] = vec4(total.x, total.yzw / total.x);
		} else {
			loads[layer] = vec4(0.0);
		}
	}
}
