@tool
extends EditorScenePostImport
## Forces caravel_ship.glb's solid PBR materials out of Sketchfab's default alpha-blend
## mode into the opaque pass so ocean and deck water refract and cast caustics on them.


func _post_import(scene : Object) -> Object:
	if scene is Node:
		var root_node : Node = scene
		_fix_node(root_node)
	return scene


func _fix_node(node : Node) -> void:
	if node is MeshInstance3D:
		var mi : MeshInstance3D = node
		if mi.mesh != null:
			for s in mi.mesh.get_surface_count():
				var mat := mi.mesh.surface_get_material(s)
				if mat is BaseMaterial3D:
					var bm : BaseMaterial3D = mat
					bm.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
	for child in node.get_children():
		_fix_node(child)
