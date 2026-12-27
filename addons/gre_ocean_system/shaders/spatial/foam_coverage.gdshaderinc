// Common rest-space lace for the sea and the foot of a returning sheet.
// The caller supplies foam_detail (uniform ranks), tile size and intensity.
// Unit world (x,z) direction the wind blows toward.
uniform vec2 wind_direction = vec2(0.0, 1.0);
// Mean drift in tile units, with a separate phase along the wind.
uniform vec3 foam_phase = vec3(0.0);
uniform float whitecap_intensity = 1.0;
uniform float wake_foam_intensity = 1.0;
uniform bool show_whitecaps = true;
uniform bool whitecap_enabled = false;
uniform sampler2D whitecap_map : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec4 whitecap_window = vec4(0.0, 0.0, 1.0, 1.0);
uniform vec2 whitecap_foam_offset = vec2(0.0);
uniform float foam_flow_time = 0.0;

// The interaction window gates wake deposits only. Its position must never
// change the natural baseline, even with no interactive waves allocated.
vec4 natural_whitecaps(vec2 rest, vec2 dx, vec2 dz, float horizon) {
	if (!show_whitecaps) return vec4(0.0);
	vec4 fallback = vec4(horizon, 0.0, 0.0, 0.0);
	if (!whitecap_enabled) return fallback;
	vec2 off = abs(rest - whitecap_window.xy) / whitecap_window.z;
	// A broad radial handoff hides the outer toroidal seam on high flyovers.
	float edge = smoothstep(0.68, 0.98, length(off));
	float s = whitecap_window.w;
	vec4 field = textureGrad(whitecap_map, (rest - whitecap_foam_offset) * s, dx * s, dz * s);
	return mix(field, fallback, edge);
}

// Independent patches cover only the area left open by the other patches.
float foam_union(float a, float b) {
	return a + (1.0 - a) * b;
}

// RG = total and active coverage. BA = flow for the lace. A wake
// entrains the existing natural detail only where it actually has mass.
vec4 surface_foam(vec4 sea, vec2 wake, vec2 velocity) {
	vec2 natural_area = clamp(sea.rg * whitecap_intensity, vec2(0.0), vec2(1.0));
	vec2 wake_area = clamp(wake * wake_foam_intensity, vec2(0.0), vec2(1.0));
	float total = foam_union(natural_area.x, wake_area.x);
	float front = foam_union(natural_area.y, wake_area.y);
	float share = wake_area.x / max(total, 0.001);
	return vec4(total, min(front, total), mix(sea.ba, velocity, share));
}

// Inverse of the coverage test: restore uniform ranks after mixing and
// trilinear filtering. The cubic logit fits the empirical CDF of the three
// weighted samples. Sigma falls as the fine cells become unresolved.
// Recheck this fit with demo/foam_coverage_test.gd after changing the pattern.
float foam_rank(float noise, float lod) {
	float sigma = 0.172 - 0.0043 * lod - 0.004 * max(lod - 2.0, 0.0)
		- 0.005 * max(lod - 3.0, 0.0) - 0.006 * max(lod - 4.0, 0.0);
	float x = (noise - 0.5) / max(sigma, 0.10);
	return 1.0 / (1.0 + exp(-x * (1.49 + 0.105 * x * x)));
}

// Area, independent of opacity. A symmetric edge preserves the mean of a
// uniform rank. Keep the transition inside [0,1] even in very sparse foam.
float foam_detail_rank(vec2 rest, float lod) {
	vec2 p = rest / max(foam_detail_tile_size, 0.01);
	vec2 crosswind = vec2(-wind_direction.y, wind_direction.x);
	vec2 streak = vec2(dot(p, wind_direction), dot(p, crosswind)) * vec2(0.08, 0.19);
	p -= foam_phase.xy;
	streak.x -= foam_phase.z;
	float fine = textureLod(foam_detail, p, lod).r;
	float mid = textureLod(foam_detail, p * 0.27 + vec2(0.37, 0.71), max(lod - 2.0, 0.0)).r;
	float coarse = textureLod(foam_detail, streak, max(lod - 2.4, 0.0)).r;
	return foam_rank(dot(vec3(fine, mid, coarse), vec3(0.46, 0.35, 0.19)), lod);
}

// Use the same rank for both thresholds. The front stays inside the total
// mask through filtering and temporal interpolation, including at the endpoints.
float foam_area(float rank, float lod, float amount) {
	if (amount <= 0.0 || amount >= 1.0) return amount;
	// Reflect the filter at both endpoints. Without these two corrections
	// the edge either adds a haze at zero or aliases as the amount shrinks.
	float edge = 0.115 + 0.055 * lod;
	vec3 ramps = smoothstep(vec3(-edge), vec3(edge),
		vec3(rank + amount - 1.0, rank - amount - 1.0, amount - rank - 1.0));
	float resolved = ramps.x - ramps.y + ramps.z;
	// Only the contrast of unresolved detail vanishes. The area remains.
	return mix(resolved, amount, smoothstep(1.2, 6.0, lod));
}

// Dual-phase flow advection of the surface lace so foam patterns continuously
// stretch and shear along eddies and breaking crests without snapping back.
vec2 foam_pattern(vec2 rest, float lod, vec2 amount) {
	float rank = foam_detail_rank(rest, lod);
	return vec2(foam_area(rank, lod, amount.x), foam_area(rank, lod, amount.y));
}

vec2 foam_area_flow(vec2 rest, float lod, vec2 amount, vec2 flow_vel) {
	if (amount.x <= 0.0 || lod >= 6.0 || textureSize(foam_detail, 0).x <= 1) return amount;
	if (dot(flow_vel, flow_vel) < 1e-4) return foam_pattern(rest, lod, amount);
	const float FLOW_PERIOD = 2.4;
	float p0 = fract(foam_flow_time / FLOW_PERIOD);
	float p1 = fract(p0 + 0.5);
	float w = abs(2.0 * p0 - 1.0);
	vec2 travel = flow_vel * (0.55 * FLOW_PERIOD);
	vec2 a0 = foam_pattern(rest - travel * p0, lod, amount);
	vec2 a1 = foam_pattern(rest - travel * p1, lod, amount);
	return mix(a0, a1, w);
}

// High-frequency surface relief for thick Stage A breaking crests and foam edges.
// Fades cleanly with LOD so distant water never sparkles.
vec2 foam_micro_normal(vec2 rest, float lod, float strength) {
	float fade = strength * (1.0 - smoothstep(0.5, 3.5, lod));
	if (fade <= 0.002 || textureSize(foam_detail, 0).x <= 1) {
		return vec2(0.0);
	}
	float tile = max(foam_detail_tile_size, 0.01);
	vec2 p = rest / tile - foam_phase.xy;
	float eps = max(0.008, exp2(lod) / float(textureSize(foam_detail, 0).x));
	float h0 = textureLod(foam_detail, p, lod).r;
	float hx = textureLod(foam_detail, p + vec2(eps, 0.0), lod).r;
	float hz = textureLod(foam_detail, p + vec2(0.0, eps), lod).r;
	return vec2(h0 - hx, h0 - hz) * (fade * 2.2);
}

// Thin films transmit more light than a dense break. Apply this after
// filtering so zooming out cannot change the mean weight at fixed density.
float foam_opacity(float amount, float fresh) {
	return mix(0.38, 1.0, smoothstep(0.0, 0.80, max(amount, fresh * 1.45)));
}
