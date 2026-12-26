#[compute]
#version 460
/*
 * Two-layer screen-space fluid resolve. Each atlas column is a depth layer.
 * The upper row holds (z * coverage, thickness, spray * coverage, coverage).
 * The lower row holds a fitted depth slope and a silhouette gradient in pixels.
 * Resolve the two layers independently, following depth across layer changes
 * where a droplet occludes part of a continuous sheet.
 */

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) restrict buffer FluidDepthAtomic {
	uint depth_bits[];
};
layout(std430, set = 0, binding = 1) restrict buffer FluidAccumAtomic {
	uint accum_fixed[];
};
layout(rgba16f, set = 0, binding = 2) restrict writeonly uniform image2D surface;

layout(push_constant) restrict readonly uniform Resolve {
	uint pass_mode; // 0 clear, 1 filter, 2 raw
	int width;
	int height;
	float sheet_gap;
};

const uint EMPTY = 0x7f7fffffu;

vec4 sample_at(int i) {
	if (depth_bits[i] == EMPTY) return vec4(0.0);
	float z = uintBitsToFloat(depth_bits[i]);
	float thick = float(accum_fixed[i * 2]) / 1024.0;
	float spray = float(accum_fixed[i * 2 + 1]) / max(1024.0 * thick, 1.0);
	// Optical coverage rises gradually with the thickness of overlapping
	// kernels. A lone crest particle must not look like a solid white oval.
	float falloff = mix(0.15 * sheet_gap, 0.010, smoothstep(0.62, 1.0, spray));
	float cov = 1.0 - exp(-thick / falloff);
	return vec4(z, min(thick, 3.5), spray, cov);
}

// The same piece of water may be the first or second hit in an adjacent ray.
vec4 nearest_tap(ivec2 p, float z, float range) {
	p = clamp(p, ivec2(0), ivec2(width - 1, height - 1));
	int i = p.y * width + p.x;
	float front = uintBitsToFloat(depth_bits[i]);
	if (abs(front - z) < range) return sample_at(i);
	if (front < z) {
		i += width * height;
		if (abs(uintBitsToFloat(depth_bits[i]) - z) < range) return sample_at(i);
	}
	return vec4(0.0);
}

void main() {
	ivec2 pix = ivec2(gl_GlobalInvocationID.xy);
	if (pix.x >= width || pix.y >= height) return;
	int layer = int(gl_GlobalInvocationID.z);
	int idx = (layer * height + pix.y) * width + pix.x;
	if (pass_mode == 0u) {
		depth_bits[idx] = EMPTY;
		accum_fixed[idx * 2] = 0u;
		accum_fixed[idx * 2 + 1] = 0u;
		return;
	}

	ivec2 uv = pix + ivec2(layer * width, 0);
	ivec2 gradient_uv = uv + ivec2(0, height);
	vec4 center = sample_at(idx);
	if (center.w <= 0.0) {
		imageStore(surface, uv, vec4(0.0));
		return;
	}
	if (pass_mode == 2u) {
		imageStore(surface, uv, center * vec4(center.w, 1.0, center.w, 1.0));
		imageStore(surface, gradient_uv, vec4(0.0));
		return;
	}

	// Fit a local plane to depth differences in full precision before packing
	// half floats. A derivative of quantized depth amplified single-pixel steps
	// into bright specular outlines, especially at a grazing angle.
	float breakup = smoothstep(0.38, 0.90, center.z);
	int radius = 4 - int(round(3.0 * breakup));
	float sigma = mix(2.05, 0.74, breakup);
	float range = sheet_gap * mix(0.48, 0.20, breakup);
	vec3 moment = vec3(0.0); // weighted x, y, dz
	vec3 quadratic = vec3(0.0); // weighted xx, xy, yy
	vec2 cross_z = vec2(0.0);
	float mass = 0.0;
	float kernel = 0.0;
	vec3 optics = vec3(0.0);
	for (int y = -radius; y <= radius; y++) {
		for (int x = -radius; x <= radius; x++) {
			vec2 d = vec2(x, y);
			float r2 = dot(d, d);
			if (r2 > float(radius * radius)) continue;
			float w = exp(-0.5 * r2 / (sigma * sigma));
			kernel += w;
			vec4 tap = r2 == 0.0 ? center : nearest_tap(pix + ivec2(x, y), center.x, range);
			if (tap.w <= 0.0) continue;
			float dz = tap.x - center.x;
			w *= 1.0 - smoothstep(0.45 * range, range, abs(dz));
			optics += w * vec3(tap.y, tap.y * tap.z, tap.w);
			w *= tap.w;
			mass += w;
			moment += w * vec3(d, dz);
			quadratic += w * vec3(d.x * d.x, d.x * d.y, d.y * d.y);
			cross_z += w * d * dz;
		}
	}
	vec3 mean = moment / max(mass, 1e-6);
	vec3 cov = quadratic / max(mass, 1e-6) - mean.xxy * mean.xyy;
	cov.xz += vec2(0.14);
	vec2 rhs = cross_z / max(mass, 1e-6) - mean.xy * mean.z;
	vec2 slope = mat2(cov.z, -cov.y, -cov.y, cov.x) * rhs / max(cov.x * cov.z - cov.y * cov.y, 1e-5);
	float z = center.x + clamp(mean.z - dot(slope, mean.xy), -0.28 * range, 0.28 * range);
	float spray = optics.y / max(optics.x, 1e-6);
	float thickness = mix(optics.x / kernel, center.y, 0.25);
	float coverage = mix(optics.z / kernel, center.w, 0.32);
	imageStore(surface, uv, vec4(z * coverage, thickness, spray * coverage, coverage));
	imageStore(surface, gradient_uv, vec4(slope, mean.xy / sigma));
}
