#[compute]
#version 460
/*
 * True 3D Anisotropic Ellipsoid Splatting (Yu & Turk, SIGGRAPH 2013) for the local
 * Narrow-Band MLS-MPM 3D fluid solver (GREOceanFluid3D).
 *
 * Projects each particle's 3D world-space tangent axes (axis1, axis2) and thin normal
 * radius through the perspective Jacobian into an exact 2D screen-space inverse covariance
 * matrix (conic) so coherent wave sheets flatten into razor-thin continuous liquid curtains
 * while high-curvature airborne spray breaks into crisp multi-scale droplets.
 */

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct FluidRenderElem {
	vec4 pos_radius;  // xyz = world pos, w = base radius (> 0 renderable, <= 0 skip)
	vec4 axis1_thick; // xyz = world major tangent axis (scaled), w = optical thickness weight
	vec4 axis2_spray; // xyz = world minor tangent axis (scaled), w = spray factor [0..1]
};

const uint MAX_PARTICLES = 131072u;

layout(std430, set = 0, binding = 0) restrict readonly buffer FluidRenderBuffer {
	FluidRenderElem render_elems[];
};

layout(std430, set = 0, binding = 1) coherent restrict buffer FluidDepthAtomic {
	uint depth_bits[];
};

layout(std430, set = 0, binding = 2) coherent restrict buffer FluidAccumAtomic {
	uint accum_fixed[];
};

layout(std430, set = 0, binding = 3) restrict readonly buffer FluidCameraBuffer {
	mat4 world_to_view;
	mat4 projection;
	vec4 screen_params; // x = width, y = height, z = near_clip, w = focal_px_y
};

void main() {
	uint pid = gl_GlobalInvocationID.x;
	if (pid >= MAX_PARTICLES) {
		return;
	}
	vec4 pr = render_elems[pid].pos_radius;
	float base_r = pr.w;
	if (base_r <= 0.005) {
		return;
	}

	vec3 pos = pr.xyz;
	vec4 a1t = render_elems[pid].axis1_thick;
	vec4 a2s = render_elems[pid].axis2_spray;
	float thick_w = a1t.w;
	float spray_t = a2s.w;

	vec3 p_view = (world_to_view * vec4(pos, 1.0)).xyz;
	float z_lin = -p_view.z;
	float near_z = max(screen_params.z, 0.05);
	if (z_lin <= near_z + 0.12 || z_lin > 140.0) {
		return;
	}

	vec4 clip = projection * vec4(p_view, 1.0);
	if (clip.w <= 1e-4) {
		return;
	}
	vec2 ndc = clip.xy / clip.w;
	if (abs(ndc.x) > 1.18 || abs(ndc.y) > 1.18) {
		return;
	}

	vec2 res = screen_params.xy;
	// Camera3D.get_camera_projection() has +Y upward; SCREEN_UV has +Y downward.
	vec2 center_px = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * res;

	float focal_y = screen_params.w;
	float focal_x = focal_y * (projection[0][0] / max(abs(projection[1][1]), 1e-5));
	float inv_z = 1.0 / z_lin;

	// Transform 3D tangent axes into view space and project via perspective Jacobian:
	// d(px) = (fx / z) * (dx_v + (x_v / z) * dz_v), d(py) = -(fy / z) * (dy_v + (y_v / z) * dz_v).
	mat3 w2v_rot = mat3(world_to_view);
	vec3 a1_v = w2v_rot * a1t.xyz;
	vec3 a2_v = w2v_rot * a2s.xyz;
	// Thin normal thickness axis (sheet particles are 3x thinner along their normal than tangent!).
	vec3 n_v = cross(a1_v, a2_v);
	float n_len = length(n_v);
	float normal_r = base_r * mix(0.36, 0.85, spray_t);
	vec3 a3_v = (n_len > 1e-6 ? (n_v / n_len) : vec3(0.0, 0.0, 1.0)) * normal_r;

	vec2 p_over_z = p_view.xy * inv_z;
	vec2 s1 = vec2(focal_x * inv_z * (a1_v.x + a1_v.z * p_over_z.x), -focal_y * inv_z * (a1_v.y + a1_v.z * p_over_z.y));
	vec2 s2 = vec2(focal_x * inv_z * (a2_v.x + a2_v.z * p_over_z.x), -focal_y * inv_z * (a2_v.y + a2_v.z * p_over_z.y));
	vec2 s3 = vec2(focal_x * inv_z * (a3_v.x + a3_v.z * p_over_z.x), -focal_y * inv_z * (a3_v.y + a3_v.z * p_over_z.y));

	// 2D screen-space covariance matrix Sigma = s1*s1^T + s2*s2^T + s3*s3^T + eps*I.
	float min_px = 0.55;
	float cov_xx = s1.x * s1.x + s2.x * s2.x + s3.x * s3.x + min_px * min_px;
	float cov_xy = s1.x * s1.y + s2.x * s2.y + s3.x * s3.y;
	float cov_yy = s1.y * s1.y + s2.y * s2.y + s3.y * s3.y + min_px * min_px;

	// Cap maximum screen radius to bound per-thread fill cost at extreme close-ups.
	float trace = cov_xx + cov_yy;
	float det_raw = max(cov_xx * cov_yy - cov_xy * cov_xy, 1e-4);
	float disc = sqrt(max(0.25 * (cov_xx - cov_yy) * (cov_xx - cov_yy) + cov_xy * cov_xy, 0.0));
	float max_eig = 0.5 * trace + disc;
	float max_r_px = sqrt(max_eig);
	if (max_r_px < 0.45) {
		return;
	}
	const float CAP_PX = 14.0;
	if (max_r_px > CAP_PX) {
		float sc = (CAP_PX * CAP_PX) / max_eig;
		cov_xx *= sc;
		cov_xy *= sc;
		cov_yy *= sc;
		det_raw *= sc * sc;
	}

	float inv_det = 1.0 / max(det_raw, 1e-4);
	float inv_xx = cov_yy * inv_det;
	float inv_xy = -cov_xy * inv_det;
	float inv_yy = cov_xx * inv_det;

	float ext_x = min(ceil(sqrt(cov_xx)), CAP_PX);
	float ext_y = min(ceil(sqrt(cov_yy)), CAP_PX);

	int sw = int(res.x);
	int sh = int(res.y);
	int x0 = max(int(floor(center_px.x - ext_x)), 0);
	int x1 = min(int(ceil(center_px.x + ext_x)), sw - 1);
	int y0 = max(int(floor(center_px.y - ext_y)), 0);
	int y1 = min(int(ceil(center_px.y + ext_y)), sh - 1);
	if (x0 > x1 || y0 > y1) {
		return;
	}

	float depth_thick_scale = max(normal_r, base_r * 0.45);
	float optical_thick = base_r * 1.45 * thick_w;

	for (int py = y0; py <= y1; ++py) {
		for (int px = x0; px <= x1; ++px) {
			vec2 dp = vec2(float(px) + 0.5, float(py) + 0.5) - center_px;
			float d2 = dp.x * dp.x * inv_xx + 2.0 * dp.x * dp.y * inv_xy + dp.y * dp.y * inv_yy;
			if (d2 >= 1.0) {
				continue;
			}
			float profile = sqrt(1.0 - d2);
			float smooth_w = (1.0 - d2) * (1.0 - d2);
			float z_front = max(z_lin - depth_thick_scale * profile, near_z);

			int pidx = py * sw + px;
			atomicMin(depth_bits[pidx], floatBitsToUint(z_front));

			uint add_t = uint(clamp(optical_thick * smooth_w, 0.0, 1.5) * 1024.0);
			uint add_s = uint(clamp(optical_thick * smooth_w * spray_t, 0.0, 1.5) * 1024.0);
			if (add_t > 0u) {
				atomicAdd(accum_fixed[pidx * 2], add_t);
			}
			if (add_s > 0u) {
				atomicAdd(accum_fixed[pidx * 2 + 1], add_s);
			}
		}
	}
}
