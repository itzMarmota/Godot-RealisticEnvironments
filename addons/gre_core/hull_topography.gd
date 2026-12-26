class_name GREHullTopography
extends RefCounted
## Ship-local 2.5D hull and deck topography baked automatically from a buoyant body's
## visual MeshInstance3D hierarchy (with fallback to CollisionShape3D geometry).
##
## Used by the water simulation both to keep open-ocean waves from clipping inside the
## hull shell and to solve shallow-water green-water overtopping and sloshing across
## multi-level decks, gunwales, thwarts, masts and deck obstacles.

const GRID_WIDTH := 128
const GRID_HEIGHT := 256
const SDF3D_SIZE := Vector3i(40, 28, 80)
const IGNORE_GROUP := &"buoyancy_ignore"
const _GHOST_PADDING_CELLS := 4
const _MIN_BASIN_SHARE := 0.12
const _MIN_BASIN_DEPTH := 0.08

static var _next_id := 1

## Unique immutable identifier for GPU texture layer caching.
var topography_id := 0
## Ship-local (x, z) origin of texel (0, 0)'s corner, and total (x, z) grid span (m).
var bounds_min := Vector2.ZERO
var bounds_size := Vector2.ONE
## Grid cell spacing (m) along local X and Z.
var cell_size := Vector2.ONE
## Lowest and highest solid structural Y (m, body space) included in the hull envelope.
var hull_bottom_min := 0.0
var hull_top_max := 0.0
## True when the hull encloses a floodable deck or open bilge basin.
var has_deck := false
## True when the main floodable surface sits above the calm waterline (self-bailing deck
## with scupper drainage, as on a decked ship; false for an open rowboat bilge).
var self_bailing := false
## Packed RGBA32F texels (GRID_WIDTH * GRID_HEIGHT * 4 floats, row-major iz * GRID_WIDTH + ix):
##   R = solid surface elevation B(x, z) (m, body space)
##   G = smooth 2D SDF inside coverage [0..1] (0.5 = exact hull perimeter, >0.5 inside, <0.5 outside)
##   B = outer hull bottom elevation (m, body space)
##   A = local gunwale / bulwark rim elevation (m, body space)
var texels := PackedFloat32Array()
## 3D hull solid occupancy volume (SDF3D_SIZE, R8 0/255, z-major: (iz*SY + iy)*SX + ix)
## preserving 3D bow flare, overhangs, bulwark walls, deck floor and obstacles for 3D fluid coupling.
var sdf3d_min := Vector3.ZERO
var sdf3d_span := Vector3.ONE
var sdf3d_occupancy := PackedByteArray()


class _MeshEntry:
	var vertices := PackedVector3Array()
	var bmin := Vector3.ZERO
	var bmax := Vector3.ZERO
	var thin_overhead_candidate := false
	var clamp_y := INF


## Builds the ship-local topography for body within its buoyant physics hull bounds
## [hull_low..hull_high] and [hull_bottom..hull_top]. Returns null if the body is too
## small or has no usable geometry.
static func build(
	body : Node3D,
	hull_low : Vector2,
	hull_high : Vector2,
	hull_bottom : float,
	hull_top : float,
	draft : float
) -> GREHullTopography:
	var raw_span := hull_high - hull_low
	if raw_span.x < 0.25 or raw_span.y < 0.25 or hull_bottom >= hull_top:
		return null

	var max_struct_y := hull_top + maxf(0.6, 0.35 * draft)
	var hull_bounds := _expand_to_visual_hull_shell(body, hull_low, hull_high, hull_bottom, draft, raw_span)
	var eff_low : Vector2 = hull_bounds[0]
	var eff_high : Vector2 = hull_bounds[1]
	var eff_span := eff_high - eff_low

	var dx := eff_span.x / float(GRID_WIDTH - 2 * _GHOST_PADDING_CELLS)
	var dz := eff_span.y / float(GRID_HEIGHT - 2 * _GHOST_PADDING_CELLS)
	var bmin_xz := eff_low - Vector2(float(_GHOST_PADDING_CELLS) * dx, float(_GHOST_PADDING_CELLS) * dz)
	var bsize_xz := Vector2(float(GRID_WIDTH) * dx, float(GRID_HEIGHT) * dz)

	var margin_x := maxf(0.25, 0.08 * eff_span.x)
	var margin_z := maxf(0.35, 0.08 * eff_span.y)
	var allowed_low := eff_low - Vector2(margin_x, margin_z)
	var allowed_high := eff_high + Vector2(margin_x, margin_z)

	var entries : Array[_MeshEntry] = _gather_visual_meshes(
		body, allowed_low, allowed_high, hull_bottom, hull_top, max_struct_y, eff_span
	)
	if entries.is_empty():
		entries = _gather_collision_meshes(body)
	if entries.is_empty():
		return null

	var count := GRID_WIDTH * GRID_HEIGHT
	var min_y := PackedFloat32Array()
	var max_y := PackedFloat32Array()
	var base_y := PackedFloat32Array()
	var mask := PackedByteArray()
	min_y.resize(count)
	max_y.resize(count)
	base_y.resize(count)
	mask.resize(count)
	min_y.fill(INF)
	max_y.fill(-INF)
	base_y.fill(-INF)
	mask.fill(0)

	# Pass 1: primary structural hull, decks and grounded props.
	for entry in entries:
		if entry.thin_overhead_candidate:
			continue
		_rasterize_entry(entry, bmin_xz, dx, dz, min_y, base_y, mask)

	for i in count:
		max_y[i] = base_y[i]

	# Pass 2: thin cross-beams/planks only if they actually rest on the Pass 1 deck
	# (rejects suspended horizontal rigging lines and pulleys floating above the deck).
	var temp_min := PackedFloat32Array()
	temp_min.resize(count)
	for entry in entries:
		if not entry.thin_overhead_candidate:
			continue
		# Check minimum vertical clearance above the underlying Pass 1 surface.
		var ix0 := clampi(int(floor((entry.bmin.x - bmin_xz.x) / dx)), 0, GRID_WIDTH - 1)
		var ix1 := clampi(int(floor((entry.bmax.x - bmin_xz.x) / dx)), 0, GRID_WIDTH - 1)
		var iz0 := clampi(int(floor((entry.bmin.z - bmin_xz.y) / dz)), 0, GRID_HEIGHT - 1)
		var iz1 := clampi(int(floor((entry.bmax.z - bmin_xz.y) / dz)), 0, GRID_HEIGHT - 1)
		var grounded := false
		for iz in range(iz0, iz1 + 1):
			var row := iz * GRID_WIDTH
			for ix in range(ix0, ix1 + 1):
				var idx := row + ix
				if mask[idx] != 0 and entry.bmin.y <= base_y[idx] + 0.14:
					grounded = true
					break
			if grounded:
				break
		if grounded:
			temp_min.fill(INF)
			_rasterize_entry(entry, bmin_xz, dx, dz, temp_min, max_y, mask)

	# Seal 1-texel seam cracks inside the hull interior and remove isolated 1-cell spikes.
	_seal_pinholes(mask, min_y, max_y)

	# Build smooth 2D Euclidean Signed Distance Field from the hull footprint so diagonal
	# hull contours interpolate as crisp sub-texel curves instead of staircase steps.
	var smooth_mask := _compute_smooth_sdf_mask(mask, dx, dz)

	# Compute transverse and longitudinal gunwale/bulwark rim height per interior cell.
	var rim_y := _compute_rim_heights(mask, max_y, hull_top)

	# Evaluate recessed floodable deck/bilge basin area and self-bailing freeboard height.
	var interior_cells := 0
	var basin_cells := 0
	var deck_heights := PackedFloat32Array()
	var global_bottom := INF
	for iz in range(1, GRID_HEIGHT - 1):
		var row := iz * GRID_WIDTH
		for ix in range(1, GRID_WIDTH - 1):
			var idx := row + ix
			if mask[idx] == 0:
				continue
			interior_cells += 1
			global_bottom = minf(global_bottom, min_y[idx])
			var on_edge := (
				mask[idx - 1] == 0 or mask[idx + 1] == 0
				or mask[idx - GRID_WIDTH] == 0 or mask[idx + GRID_WIDTH] == 0
			)
			if on_edge:
				continue
			var b_here := max_y[idx]
			var slope_x := absf(max_y[idx + 1] - max_y[idx - 1]) / (2.0 * dx) if mask[idx - 1] != 0 and mask[idx + 1] != 0 else 0.0
			var slope_z := absf(max_y[idx + GRID_WIDTH] - max_y[idx - GRID_WIDTH]) / (2.0 * dz) if mask[idx - GRID_WIDTH] != 0 and mask[idx + GRID_WIDTH] != 0 else 0.0
			if rim_y[idx] - b_here >= _MIN_BASIN_DEPTH and maxf(slope_x, slope_z) < 1.1:
				basin_cells += 1
				deck_heights.push_back(b_here)

	if interior_cells < 32:
		return null

	var topo := GREHullTopography.new()
	topo.topography_id = _next_id
	_next_id += 1
	topo.bounds_min = bmin_xz
	topo.bounds_size = bsize_xz
	topo.cell_size = Vector2(dx, dz)
	topo.hull_bottom_min = global_bottom if is_finite(global_bottom) else hull_bottom
	topo.hull_top_max = max_struct_y
	topo.has_deck = float(basin_cells) >= maxf(64.0, float(interior_cells) * _MIN_BASIN_SHARE)
	if not deck_heights.is_empty():
		deck_heights.sort()
		@warning_ignore("integer_division")
		var low_deck_y := deck_heights[deck_heights.size() / 5]
		topo.self_bailing = (low_deck_y - topo.hull_bottom_min) > (draft + 0.10)

	# Pack RGBA32F texels; outside cells store their nearest perimeter rim height in R & A
	# so boundary overtopping and normal reconstruction see a clean sill elevation.
	var out := PackedFloat32Array()
	out.resize(count * 4)
	for i in count:
		var base := i * 4
		if mask[i] != 0:
			out[base] = max_y[i]
			out[base + 1] = smooth_mask[i]
			out[base + 2] = min_y[i]
			out[base + 3] = rim_y[i]
		else:
			out[base] = rim_y[i]
			out[base + 1] = smooth_mask[i]
			out[base + 2] = topo.hull_bottom_min
			out[base + 3] = rim_y[i]
	topo.texels = out

	# Bake 3D solid hull occupancy volume for 3D fluid-rigid coupling (preserves bow flare,
	# curved hull sides, bulwark walls, open decks and obstacles).
	_bake_3d_occupancy(topo, entries, bmin_xz, bsize_xz, min_y, max_y, mask, dx, dz)
	return topo


static func _local_to_ancestor(node : Node3D, ancestor : Node3D) -> Transform3D:
	var xf := Transform3D.IDENTITY
	var cur : Node = node
	while cur != null and cur != ancestor:
		if cur is Node3D:
			xf = (cur as Node3D).transform * xf
		cur = cur.get_parent()
	return xf


static func _is_ignored(node : Node, ancestor : Node) -> bool:
	var cur : Node = node
	while cur != null and cur != ancestor:
		if cur.is_in_group(IGNORE_GROUP):
			return true
		if cur is Node3D and not (cur as Node3D).visible:
			return true
		cur = cur.get_parent()
	return false


static func _transform_aabb(xf : Transform3D, aabb : AABB) -> AABB:
	return xf * aabb


## Expands the physics hull XZ box to encompass the visual hull shell (meshes that reach
## into the submerged waterline zone and span the core hull body, ignoring thin oars/spars).
static func _expand_to_visual_hull_shell(
	body : Node3D,
	hull_low : Vector2,
	hull_high : Vector2,
	hull_bottom : float,
	draft : float,
	raw_span : Vector2
) -> Array[Vector2]:
	var low := hull_low
	var high := hull_high
	var center := 0.5 * (hull_low + hull_high)
	var waterline_y := hull_bottom + draft + 0.25
	for child in body.find_children("*", "MeshInstance3D", true, false):
		var mi : MeshInstance3D = child
		if mi.mesh == null or mi is GREWaterMask or mi.mesh is ImmediateMesh or _is_ignored(mi, body):
			continue
		var box := _transform_aabb(_local_to_ancestor(mi, body), mi.get_aabb())
		var bmin := box.position
		var bmax := box.position + box.size
		if bmin.y > waterline_y:
			continue
		# Must span the main hull core in both X and Z (excludes oars, rudders and thin poles).
		if box.size.x < 0.45 * raw_span.x or box.size.z < 0.45 * raw_span.y:
			continue
		if center.x < bmin.x or center.x > bmax.x or center.y < bmin.z or center.y > bmax.z:
			continue
		low = low.min(Vector2(bmin.x, bmin.z))
		high = high.max(Vector2(bmax.x, bmax.z))
	return [low, high]


static func _gather_visual_meshes(
	body : Node3D,
	allowed_low : Vector2,
	allowed_high : Vector2,
	hull_bottom : float,
	hull_top : float,
	max_struct_y : float,
	raw_span : Vector2
) -> Array[_MeshEntry]:
	var result : Array[_MeshEntry] = []
	var max_mast_width := maxf(0.85, 0.22 * raw_span.x)
	for child in body.find_children("*", "MeshInstance3D", true, false):
		var mi : MeshInstance3D = child
		if mi.mesh == null or mi is GREWaterMask or mi.mesh is ImmediateMesh:
			continue
		if _is_ignored(mi, body):
			continue
		var xf := _local_to_ancestor(mi, body)
		# Fast AABB rejection before extracting and transforming vertex arrays.
		var approx := _transform_aabb(xf, mi.get_aabb())
		var amin := approx.position
		var amax := approx.position + approx.size
		if amin.y > max_struct_y:
			continue
		if amin.x < allowed_low.x - 0.15 or amax.x > allowed_high.x + 0.15 or amin.z < allowed_low.y - 0.15 or amax.z > allowed_high.y + 0.15:
			continue
		if amax.y > max_struct_y + 1.0 and maxf(approx.size.x, approx.size.z) > max_mast_width + 0.2:
			continue
		var tris := _extract_mesh_triangles(mi.mesh, xf)
		if tris.is_empty():
			continue
		var bmin := Vector3(INF, INF, INF)
		var bmax := Vector3(-INF, -INF, -INF)
		for v in tris:
			bmin = bmin.min(v)
			bmax = bmax.max(v)
		# 1. Above the hull and deck structure (upper sails, pulleys, crow's nests).
		if bmin.y > max_struct_y:
			continue
		# 2. Overhanging spars, yardarms, sails, bowsprit or oars extending past the hull.
		if bmin.x < allowed_low.x or bmax.x > allowed_high.x or bmin.z < allowed_low.y or bmax.z > allowed_high.y:
			continue
		var span_x := bmax.x - bmin.x
		var span_y := bmax.y - bmin.y
		var span_z := bmax.z - bmin.z
		var clamp_y := max_struct_y
		# 3. Tall meshes shooting high into the rigging: keep narrow vertical masts
		#    (clamped to hull_top), reject wide diagonal shroud/rope webs.
		if bmax.y > max_struct_y + 1.0:
			if maxf(span_x, span_z) > max_mast_width:
				continue
			clamp_y = hull_top
		# 4. Flag long thin horizontal rods/ropes above the bilge for Pass 2 grounded test.
		var horiz_long := maxf(span_x, span_z)
		var horiz_thin := minf(span_x, span_z)
		var thin_candidate := (
			horiz_long > 1.5
			and horiz_thin < 0.38
			and span_y < 0.38
			and bmin.y > hull_bottom + 0.35
		)
		var entry := _MeshEntry.new()
		entry.vertices = tris
		entry.bmin = bmin
		entry.bmax = bmax
		entry.thin_overhead_candidate = thin_candidate
		entry.clamp_y = clamp_y
		result.push_back(entry)
	return result


static func _gather_collision_meshes(body : Node3D) -> Array[_MeshEntry]:
	var result : Array[_MeshEntry] = []
	for child in body.get_children():
		if not child is CollisionShape3D:
			continue
		var sn : CollisionShape3D = child
		if sn.disabled or sn.shape == null or sn.is_in_group(IGNORE_GROUP):
			continue
		var tris := PackedVector3Array()
		if sn.shape is ConcavePolygonShape3D:
			var faces := (sn.shape as ConcavePolygonShape3D).get_faces()
			tris.resize(faces.size())
			for i in faces.size():
				tris[i] = sn.transform * faces[i]
		else:
			var dbg := sn.shape.get_debug_mesh()
			if dbg != null:
				tris = _extract_mesh_triangles(dbg, sn.transform)
		if tris.is_empty():
			continue
		var bmin := Vector3(INF, INF, INF)
		var bmax := Vector3(-INF, -INF, -INF)
		for v in tris:
			bmin = bmin.min(v)
			bmax = bmax.max(v)
		var entry := _MeshEntry.new()
		entry.vertices = tris
		entry.bmin = bmin
		entry.bmax = bmax
		result.push_back(entry)
	return result


static func _extract_mesh_triangles(mesh : Mesh, xf : Transform3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	if mesh is ArrayMesh:
		var am : ArrayMesh = mesh
		for s in am.get_surface_count():
			if am.surface_get_primitive_type(s) != Mesh.PRIMITIVE_TRIANGLES:
				continue
			_append_surface_arrays(am.surface_get_arrays(s), xf, out)
	elif mesh is PrimitiveMesh:
		_append_surface_arrays((mesh as PrimitiveMesh).get_mesh_arrays(), xf, out)
	return out


static func _append_surface_arrays(arr : Array, xf : Transform3D, out : PackedVector3Array) -> void:
	if arr.is_empty() or arr[Mesh.ARRAY_VERTEX] == null:
		return
	var verts : PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	if verts.is_empty():
		return
	var has_idx : bool = arr[Mesh.ARRAY_INDEX] != null and (arr[Mesh.ARRAY_INDEX] as PackedInt32Array).size() >= 3
	if has_idx:
		var idx : PackedInt32Array = arr[Mesh.ARRAY_INDEX]
		@warning_ignore("integer_division")
		var tri_count := idx.size() / 3
		var start := out.size()
		out.resize(start + tri_count * 3)
		for t in tri_count:
			var b := t * 3
			out[start + b] = xf * verts[idx[b]]
			out[start + b + 1] = xf * verts[idx[b + 1]]
			out[start + b + 2] = xf * verts[idx[b + 2]]
	else:
		@warning_ignore("integer_division")
		var tri_count := verts.size() / 3
		var start := out.size()
		out.resize(start + tri_count * 3)
		for t in tri_count:
			var b := t * 3
			out[start + b] = xf * verts[b]
			out[start + b + 1] = xf * verts[b + 1]
			out[start + b + 2] = xf * verts[b + 2]


static func _rasterize_entry(
	entry : _MeshEntry,
	bmin_xz : Vector2,
	dx : float,
	dz : float,
	min_y : PackedFloat32Array,
	max_y : PackedFloat32Array,
	mask : PackedByteArray
) -> void:
	var verts := entry.vertices
	var clamp_y := entry.clamp_y
	@warning_ignore("integer_division")
	var tri_count := verts.size() / 3
	for t in tri_count:
		var base := t * 3
		var a := verts[base]
		var b := verts[base + 1]
		var c := verts[base + 2]
		if a.y > clamp_y and b.y > clamp_y and c.y > clamp_y:
			continue
		var ay := minf(a.y, clamp_y)
		var by := minf(b.y, clamp_y)
		var cy := minf(c.y, clamp_y)
		var tmin_x := minf(a.x, minf(b.x, c.x))
		var tmax_x := maxf(a.x, maxf(b.x, c.x))
		var tmin_z := minf(a.z, minf(b.z, c.z))
		var tmax_z := maxf(a.z, maxf(b.z, c.z))
		var ix0 := clampi(int((tmin_x - bmin_xz.x) / dx), 2, GRID_WIDTH - 3)
		var ix1 := clampi(int((tmax_x - bmin_xz.x) / dx), 2, GRID_WIDTH - 3)
		var iz0 := clampi(int((tmin_z - bmin_xz.y) / dz), 2, GRID_HEIGHT - 3)
		var iz1 := clampi(int((tmax_z - bmin_xz.y) / dz), 2, GRID_HEIGHT - 3)
		if ix0 > ix1 or iz0 > iz1:
			continue
		var v0x := c.x - a.x
		var v0z := c.z - a.z
		var v1x := b.x - a.x
		var v1z := b.z - a.z
		var denom := v0x * v1z - v1x * v0z
		if absf(denom) < 1e-8:
			continue
		var inv_denom := 1.0 / denom
		for iz in range(iz0, iz1 + 1):
			var pz := bmin_xz.y + (float(iz) + 0.5) * dz
			var v2z := pz - a.z
			var row := iz * GRID_WIDTH
			for ix in range(ix0, ix1 + 1):
				var px := bmin_xz.x + (float(ix) + 0.5) * dx
				var v2x := px - a.x
				var u := (v2x * v1z - v1x * v2z) * inv_denom
				var v := (v0x * v2z - v2x * v0z) * inv_denom
				if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0002:
					var y := ay + u * (cy - ay) + v * (by - ay)
					var idx := row + ix
					mask[idx] = 1
					if y < min_y[idx]:
						min_y[idx] = y
					if y > max_y[idx]:
						max_y[idx] = y


static func _seal_pinholes(mask : PackedByteArray, min_y : PackedFloat32Array, max_y : PackedFloat32Array) -> void:
	for _pass in 2:
		var filled := PackedInt32Array()
		var fill_min := PackedFloat32Array()
		var fill_max := PackedFloat32Array()
		for iz in range(1, GRID_HEIGHT - 1):
			var row := iz * GRID_WIDTH
			for ix in range(1, GRID_WIDTH - 1):
				var idx := row + ix
				if mask[idx] != 0:
					continue
				var nb := 0
				var sum_min := 0.0
				var sum_max := 0.0
				for dz_i in range(-1, 2):
					for dx_i in range(-1, 2):
						if dx_i == 0 and dz_i == 0:
							continue
						var nidx := idx + dz_i * GRID_WIDTH + dx_i
						if mask[nidx] != 0:
							nb += 1
							sum_min += min_y[nidx]
							sum_max += max_y[nidx]
				if nb >= 5:
					filled.push_back(idx)
					fill_min.push_back(sum_min / float(nb))
					fill_max.push_back(sum_max / float(nb))
		if filled.is_empty():
			break
		for k in filled.size():
			var idx := filled[k]
			mask[idx] = 1
			min_y[idx] = fill_min[k]
			max_y[idx] = fill_max[k]


static func _compute_rim_heights(mask : PackedByteArray, max_y : PackedFloat32Array, fallback_y : float) -> PackedFloat32Array:
	var count := GRID_WIDTH * GRID_HEIGHT
	var rim := PackedFloat32Array()
	rim.resize(count)
	rim.fill(fallback_y)

	var row_has := PackedByteArray()
	var row_port := PackedFloat32Array()
	var row_stbd := PackedFloat32Array()
	var row_left := PackedInt32Array()
	var row_right := PackedInt32Array()
	row_has.resize(GRID_HEIGHT)
	row_port.resize(GRID_HEIGHT)
	row_stbd.resize(GRID_HEIGHT)
	row_left.resize(GRID_HEIGHT)
	row_right.resize(GRID_HEIGHT)
	row_has.fill(0)

	for iz in GRID_HEIGHT:
		var row := iz * GRID_WIDTH
		var first_x := -1
		var last_x := -1
		for ix in GRID_WIDTH:
			if mask[row + ix] != 0:
				if first_x < 0:
					first_x = ix
				last_x = ix
		if first_x < 0:
			continue
		row_has[iz] = 1
		row_left[iz] = first_x
		row_right[iz] = last_x
		@warning_ignore("integer_division")
		var band := mini(3, maxi(1, (last_x - first_x + 1) / 4))
		var port_peak := -INF
		var stbd_peak := -INF
		for k in band:
			var lx := mini(first_x + k, last_x)
			var rx := maxi(last_x - k, first_x)
			if mask[row + lx] != 0:
				port_peak = maxf(port_peak, max_y[row + lx])
			if mask[row + rx] != 0:
				stbd_peak = maxf(stbd_peak, max_y[row + rx])
		row_port[iz] = port_peak
		row_stbd[iz] = stbd_peak

	# Fill rows with hull data and extrapolate nearest bow/stern rim to empty ghost rows.
	var first_z := -1
	var last_z := -1
	for iz in GRID_HEIGHT:
		if row_has[iz] != 0:
			if first_z < 0:
				first_z = iz
			last_z = iz
	if first_z < 0:
		return rim

	for iz in GRID_HEIGHT:
		var src_z := clampi(iz, first_z, last_z)
		if row_has[src_z] == 0:
			# Search nearest valid row if there is an internal gap.
			for d in range(1, GRID_HEIGHT):
				if src_z - d >= first_z and row_has[src_z - d] != 0:
					src_z = src_z - d
					break
				if src_z + d <= last_z and row_has[src_z + d] != 0:
					src_z = src_z + d
					break
		var lx := row_left[src_z]
		var rx := row_right[src_z]
		var py := row_port[src_z]
		var sy := row_stbd[src_z]
		var span := maxf(float(rx - lx), 1.0)
		var row := iz * GRID_WIDTH
		for ix in GRID_WIDTH:
			var t := clampf(float(ix - lx) / span, 0.0, 1.0)
			var base_rim := lerpf(py, sy, t)
			if mask[row + ix] != 0:
				base_rim = maxf(base_rim, max_y[row + ix]) if (ix <= lx + 2 or ix >= rx - 2) else base_rim
			rim[row + ix] = base_rim
	return rim


## Computes a smooth 2D signed distance coverage in [0..1] (0.5 on the hull contour)
## using two-pass Chamfer Euclidean distance propagation + 1-pass corner relaxation.
static func _compute_smooth_sdf_mask(mask : PackedByteArray, dx : float, dz : float) -> PackedFloat32Array:
	var count := GRID_WIDTH * GRID_HEIGHT
	var d_in := PackedFloat32Array()
	var d_out := PackedFloat32Array()
	d_in.resize(count)
	d_out.resize(count)
	var big := 1e4
	for i in count:
		if mask[i] != 0:
			d_in[i] = big
			d_out[i] = 0.0
		else:
			d_in[i] = 0.0
			d_out[i] = big

	var diag := sqrt(dx * dx + dz * dz)
	# Forward pass
	for iz in GRID_HEIGHT:
		var row := iz * GRID_WIDTH
		for ix in GRID_WIDTH:
			var idx := row + ix
			var vi := d_in[idx]
			var vo := d_out[idx]
			if ix > 0:
				vi = minf(vi, d_in[idx - 1] + dx)
				vo = minf(vo, d_out[idx - 1] + dx)
			if iz > 0:
				var up := idx - GRID_WIDTH
				vi = minf(vi, d_in[up] + dz)
				vo = minf(vo, d_out[up] + dz)
				if ix > 0:
					vi = minf(vi, d_in[up - 1] + diag)
					vo = minf(vo, d_out[up - 1] + diag)
				if ix + 1 < GRID_WIDTH:
					vi = minf(vi, d_in[up + 1] + diag)
					vo = minf(vo, d_out[up + 1] + diag)
			d_in[idx] = vi
			d_out[idx] = vo

	# Backward pass
	for iz in range(GRID_HEIGHT - 1, -1, -1):
		var row := iz * GRID_WIDTH
		for ix in range(GRID_WIDTH - 1, -1, -1):
			var idx := row + ix
			var vi := d_in[idx]
			var vo := d_out[idx]
			if ix + 1 < GRID_WIDTH:
				vi = minf(vi, d_in[idx + 1] + dx)
				vo = minf(vo, d_out[idx + 1] + dx)
			if iz + 1 < GRID_HEIGHT:
				var dn := idx + GRID_WIDTH
				vi = minf(vi, d_in[dn] + dz)
				vo = minf(vo, d_out[dn] + dz)
				if ix > 0:
					vi = minf(vi, d_in[dn - 1] + diag)
					vo = minf(vo, d_out[dn - 1] + diag)
				if ix + 1 < GRID_WIDTH:
					vi = minf(vi, d_in[dn + 1] + diag)
					vo = minf(vo, d_out[dn + 1] + diag)
			d_in[idx] = vi
			d_out[idx] = vo

	# Signed distance (meters, positive inside, shifted by -0.5 cell to sit cleanly on the edge).
	var half_cell := 0.5 * minf(dx, dz)
	var sdf := PackedFloat32Array()
	sdf.resize(count)
	for i in count:
		sdf[i] = (d_in[i] - half_cell) if mask[i] != 0 else -(d_out[i] - half_cell)

	# 1-pass separable Gaussian blur (radius 1) eliminates diagonal staircase facets while
	# preserving hull symmetry and curvature.
	var tmp := PackedFloat32Array()
	tmp.resize(count)
	for iz in GRID_HEIGHT:
		var row := iz * GRID_WIDTH
		tmp[row] = sdf[row]
		tmp[row + GRID_WIDTH - 1] = sdf[row + GRID_WIDTH - 1]
		for ix in range(1, GRID_WIDTH - 1):
			var idx := row + ix
			tmp[idx] = 0.25 * sdf[idx - 1] + 0.5 * sdf[idx] + 0.25 * sdf[idx + 1]

	var band := maxf(3.0 * maxf(dx, dz), 0.18)
	var out := PackedFloat32Array()
	out.resize(count)
	for iz in GRID_HEIGHT:
		var row := iz * GRID_WIDTH
		for ix in GRID_WIDTH:
			var idx := row + ix
			var s : float
			if iz == 0 or iz == GRID_HEIGHT - 1:
				s = tmp[idx]
			else:
				s = 0.25 * tmp[idx - GRID_WIDTH] + 0.5 * tmp[idx] + 0.25 * tmp[idx + GRID_WIDTH]
			out[idx] = clampf(0.5 + 0.5 * (s / band), 0.0, 1.0)
	return out


## Bakes a 3D solid hull occupancy volume (SDF3D_SIZE) from the gathered visual/collision
## meshes plus closed under-deck hull interior fill, keeping open decks air-filled above B(x,z).
static func _bake_3d_occupancy(
	topo : GREHullTopography,
	entries : Array[_MeshEntry],
	bmin_xz : Vector2,
	bsize_xz : Vector2,
	min_y_2d : PackedFloat32Array,
	max_y_2d : PackedFloat32Array,
	mask_2d : PackedByteArray,
	dx_2d : float,
	dz_2d : float
) -> void:
	var sx := SDF3D_SIZE.x
	var sy := SDF3D_SIZE.y
	var sz := SDF3D_SIZE.z
	var pad_x := maxf(0.35, 0.06 * bsize_xz.x)
	var pad_z := maxf(0.45, 0.06 * bsize_xz.y)
	var pad_y_lo := 0.35
	var pad_y_hi := 0.65
	var vmin := Vector3(bmin_xz.x - pad_x, topo.hull_bottom_min - pad_y_lo, bmin_xz.y - pad_z)
	var vmax := Vector3(bmin_xz.x + bsize_xz.x + pad_x, topo.hull_top_max + pad_y_hi, bmin_xz.y + bsize_xz.y + pad_z)
	var vspan := (vmax - vmin).max(Vector3(0.5, 0.5, 0.5))
	topo.sdf3d_min = vmin
	topo.sdf3d_span = vspan

	var occ := PackedByteArray()
	occ.resize(sx * sy * sz)
	occ.fill(0)

	var inv_dx := float(sx) / vspan.x
	var inv_dy := float(sy) / vspan.y
	var inv_dz := float(sz) / vspan.z
	var cell_step := minf(vspan.x / float(sx), minf(vspan.y / float(sy), vspan.z / float(sz))) * 0.75

	# 1. Surface voxelization of all structural hull/bulwark/deck/obstacle triangles.
	for entry in entries:
		var verts := entry.vertices
		var clamp_y := entry.clamp_y
		@warning_ignore("integer_division")
		var tri_count := verts.size() / 3
		for t in tri_count:
			var b := t * 3
			var a := verts[b]
			var p1 := verts[b + 1]
			var p2 := verts[b + 2]
			if a.y > clamp_y and p1.y > clamp_y and p2.y > clamp_y:
				continue
			var e1 := p1 - a
			var e2 := p2 - a
			var max_edge := maxf(e1.length(), maxf(e2.length(), (p2 - p1).length()))
			var steps := clampi(int(ceil(max_edge / maxf(cell_step, 0.05))), 1, 10)
			var inv_s := 1.0 / float(steps)
			for iu in range(steps + 1):
				var fu := float(iu) * inv_s
				for iv in range(steps - iu + 1):
					var fv := float(iv) * inv_s
					var pt := a + e1 * fu + e2 * fv
					if pt.y > clamp_y:
						continue
					var ix := int((pt.x - vmin.x) * inv_dx)
					var iy := int((pt.y - vmin.y) * inv_dy)
					var iz := int((pt.z - vmin.z) * inv_dz)
					if ix >= 1 and ix < sx - 1 and iy >= 1 and iy < sy - 1 and iz >= 1 and iz < sz - 1:
						occ[(iz * sy + iy) * sx + ix] = 255

	# 2. Fill solid under-deck bilge volume between outer hull bottom and deck floor B(x,z)
	#    while keeping the open deck air cavity empty (water can flood over rails onto deck).
	for iz in range(1, sz - 1):
		var wz := vmin.z + (float(iz) + 0.5) * (vspan.z / float(sz))
		var g2_z := clampi(int((wz - bmin_xz.y) / dz_2d), 0, GRID_HEIGHT - 1)
		for ix in range(1, sx - 1):
			var wx := vmin.x + (float(ix) + 0.5) * (vspan.x / float(sx))
			var g2_x := clampi(int((wx - bmin_xz.x) / dx_2d), 0, GRID_WIDTH - 1)
			var idx2 := g2_z * GRID_WIDTH + g2_x
			if mask_2d[idx2] == 0:
				continue
			var y_lo := min_y_2d[idx2]
			var y_hi := max_y_2d[idx2]
			var iy0 := clampi(int((y_lo - vmin.y) * inv_dy), 1, sy - 2)
			var iy1 := clampi(int((y_hi - vmin.y) * inv_dy), 1, sy - 2)
			# Only fill up to the lower surface of each column (below bulwarks/obstacles,
			# leaving any vertical air overhang beneath flared bow rails intact).
			var top_solid := iy1
			if y_hi - y_lo > 0.25:
				# Find the lowest voxel in the upper half that is already marked solid (deck floor),
				# or fill solid up to the deck floor elevation y_hi.
				top_solid = iy1
			for iy in range(iy0, top_solid + 1):
				var wy := vmin.y + (float(iy) + 0.5) * (vspan.y / float(sy))
				if wy <= y_hi + 0.04:
					# Check if this column is inside the hull at this Y (for flared bows, wait until
					# we are above the local outer hull skin y_lo).
					if wy >= y_lo - 0.04:
						occ[(iz * sy + iy) * sx + ix] = 255

	topo.sdf3d_occupancy = occ
