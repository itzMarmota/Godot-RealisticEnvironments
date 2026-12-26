#[compute]
#version 460
/*
 * Screen-Space Fluid Rendering (SSFR) Narrow-Range Filter (Truong & Yuksel, i3D 2018)
 * for GREOceanFluid3D.
 *
 * Unlike wide Gaussian/bilateral filters that blur splashes into blobby gel, the
 * Narrow-Range Filter maintains a tight depth acceptance window [z_lo, z_hi] around each
 * pixel's surface depth: distant background sheets are strictly rejected (zero bleeding
 * behind airborne droplets), while coherent liquid sheets smooth into crisp continuous
 * surfaces with sharp silhouette edges.
 *
 * Modes:
 *   0: Clears atomic depth (+INF float bits 0x7f7fffff) and thickness/spray accumulators.
 *   1: Unpacks atomic buffers, bridges 1-texel sheet pinholes, and runs Horizontal
 *      Narrow-Range Filter -> dst_img.
 *   2: Runs Vertical Narrow-Range Filter from src_img -> dst_img (final premultiplied
 *      RGBA16F: z * cov, thickness, spray * cov, coverage).
 *   3: Debug raw unsmoothed splat direct unpack -> dst_img.
 */

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) coherent restrict buffer FluidDepthAtomic {
	uint depth_bits[];
};

layout(std430, set = 0, binding = 1) coherent restrict buffer FluidAccumAtomic {
	uint accum_fixed[];
};

layout(rgba16f, set = 0, binding = 2) restrict readonly uniform image2D src_img;
layout(rgba16f, set = 0, binding = 3) restrict writeonly uniform image2D dst_img;

layout(push_constant) restrict readonly uniform PushConstants {
	uint pass_mode;
	int width;
	int height;
	float focal_px_y;
};

const uint INF_DEPTH_BITS = 0x7f7fffffu;
const int MAX_FILTER_RADIUS = 5;

vec4 unpack_raw_pixel(int px, int py) {
	int idx = clamp(py, 0, height - 1) * width + clamp(px, 0, width - 1);
	uint db = depth_bits[idx];
	if (db >= INF_DEPTH_BITS) {
		return vec4(0.0);
	}
	float z = uintBitsToFloat(db);
	float thick = float(accum_fixed[idx * 2]) / 1024.0;
	float spray_t = float(accum_fixed[idx * 2 + 1]) / 1024.0;
	float spray = thick > 1e-4 ? clamp(spray_t / thick, 0.0, 1.0) : 0.0;
	float cov = smoothstep(0.003, 0.038, thick);
	return vec4(z, min(thick, 3.5), spray, cov);
}

void main() {
	ivec2 pix = ivec2(gl_GlobalInvocationID.xy);
	if (pix.x >= width || pix.y >= height) {
		return;
	}
	int idx = pix.y * width + pix.x;

	if (pass_mode == 0u) {
		depth_bits[idx] = INF_DEPTH_BITS;
		accum_fixed[idx * 2] = 0u;
		accum_fixed[idx * 2 + 1] = 0u;
		imageStore(dst_img, pix, vec4(0.0));
		return;
	}

	if (pass_mode == 3u) {
		vec4 raw = unpack_raw_pixel(pix.x, pix.y);
		if (raw.w <= 0.001 || raw.x <= 0.0) {
			imageStore(dst_img, pix, vec4(0.0));
		} else {
			imageStore(dst_img, pix, vec4(raw.x * raw.w, raw.y, raw.z * raw.w, raw.w));
		}
		return;
	}

	if (pass_mode == 1u) {
		vec4 center = unpack_raw_pixel(pix.x, pix.y);
		// Bridge 1-texel pinholes inside coherent liquid sheets only (never bridge sparse spray).
		if (center.w <= 0.001) {
			vec4 l = unpack_raw_pixel(pix.x - 1, pix.y);
			vec4 r = unpack_raw_pixel(pix.x + 1, pix.y);
			vec4 u = unpack_raw_pixel(pix.x, pix.y - 1);
			vec4 d = unpack_raw_pixel(pix.x, pix.y + 1);
			if (l.w > 0.15 && r.w > 0.15 && abs(l.x - r.x) < 0.28 && (l.z + r.z) < 1.2) {
				center = 0.5 * (l + r);
			} else if (u.w > 0.15 && d.w > 0.15 && abs(u.x - d.x) < 0.28 && (u.z + d.z) < 1.2) {
				center = 0.5 * (u + d);
			}
		}
		if (center.w <= 0.001) {
			imageStore(dst_img, pix, vec4(0.0));
			return;
		}

		float z_c = center.x;
		float spray_c = center.z;
		// Truong & Yuksel (2018) narrow depth threshold scaled by world distance.
		// Airborne spray droplets use a tighter filter radius to stay crisp and distinct.
		int radius = spray_c > 0.55 ? 2 : MAX_FILTER_RADIUS;
		float sigma_x = spray_c > 0.55 ? 1.25 : 2.6;
		float inv_2s2 = 1.0 / (2.0 * sigma_x * sigma_x);
		float thresh = clamp(0.11 + 0.014 * z_c, 0.11, 0.45);
		float z_lo = z_c - thresh;
		float z_hi = z_c + thresh;

		float sum_z = 0.0;
		float sum_wz = 0.0;
		float sum_thick = 0.0;
		float sum_spray = 0.0;
		float sum_cov = 0.0;
		float sum_ws = 0.0;

		for (int dx = -radius; dx <= radius; ++dx) {
			float ws = exp(-float(dx * dx) * inv_2s2);
			vec4 tap = dx == 0 ? center : unpack_raw_pixel(pix.x + dx, pix.y);
			sum_ws += ws;
			if (tap.w > 0.001 && tap.x > 0.0) {
				// Reject background discontinuities strictly (Narrow-Range rule).
				if (tap.x > z_hi) {
					continue;
				}
				float z_sample = max(tap.x, z_lo);
				// Update dynamic lower/upper envelope softly for sloped sheets.
				if (tap.x >= z_lo) {
					z_lo = min(z_lo, tap.x - thresh);
					z_hi = max(z_hi, tap.x + thresh * 0.5);
				}
				sum_z += z_sample * ws;
				sum_wz += ws;
				sum_thick += tap.y * ws;
				sum_spray += tap.z * tap.y * ws;
				sum_cov += tap.w * ws;
			}
		}
		float out_z = sum_wz > 1e-5 ? (sum_z / sum_wz) : z_c;
		float out_thick = sum_thick / max(sum_ws, 1e-4);
		float out_spray = sum_thick > 1e-4 ? clamp(sum_spray / sum_thick, 0.0, 1.0) : spray_c;
		float out_cov = clamp(sum_cov / max(sum_ws * 0.78, 1e-4), 0.0, 1.0);
		imageStore(dst_img, pix, vec4(out_z, out_thick, out_spray, out_cov));
		return;
	}

	// Mode 2: Vertical Narrow-Range Filter from src_img -> dst_img.
	// Stores premultiplied (z * cov, thick, spray * cov, cov) for halo-free bilinear sampling.
	vec4 center = imageLoad(src_img, pix);
	if (center.w <= 0.001 || center.x <= 0.0) {
		imageStore(dst_img, pix, vec4(0.0));
		return;
	}

	float z_c = center.x;
	float spray_c = center.z;
	int radius = spray_c > 0.55 ? 2 : MAX_FILTER_RADIUS;
	float sigma_y = spray_c > 0.55 ? 1.25 : 2.6;
	float inv_2s2 = 1.0 / (2.0 * sigma_y * sigma_y);
	float thresh = clamp(0.11 + 0.014 * z_c, 0.11, 0.45);
	float z_lo = z_c - thresh;
	float z_hi = z_c + thresh;

	float sum_z = 0.0;
	float sum_wz = 0.0;
	float sum_thick = 0.0;
	float sum_spray = 0.0;
	float sum_cov = 0.0;
	float sum_ws = 0.0;

	for (int dy = -radius; dy <= radius; ++dy) {
		int ty = clamp(pix.y + dy, 0, height - 1);
		float ws = exp(-float(dy * dy) * inv_2s2);
		vec4 tap = dy == 0 ? center : imageLoad(src_img, ivec2(pix.x, ty));
		sum_ws += ws;
		if (tap.w > 0.001 && tap.x > 0.0) {
			if (tap.x > z_hi) {
				continue;
			}
			float z_sample = max(tap.x, z_lo);
			if (tap.x >= z_lo) {
				z_lo = min(z_lo, tap.x - thresh);
				z_hi = max(z_hi, tap.x + thresh * 0.5);
			}
			sum_z += z_sample * ws;
			sum_wz += ws;
			sum_thick += tap.y * ws;
			sum_spray += tap.z * tap.y * ws;
			sum_cov += tap.w * ws;
		}
	}
	float out_z = sum_wz > 1e-5 ? (sum_z / sum_wz) : z_c;
	float out_thick = sum_thick / max(sum_ws, 1e-4);
	float out_spray = sum_thick > 1e-4 ? clamp(sum_spray / sum_thick, 0.0, 1.0) : spray_c;
	float out_cov = clamp(sum_cov / max(sum_ws * 0.80, 1e-4), 0.0, 1.0);
	if (out_cov < 0.005) {
		imageStore(dst_img, pix, vec4(0.0));
	} else {
		imageStore(dst_img, pix, vec4(out_z * out_cov, out_thick, out_spray * out_cov, out_cov));
	}
}
