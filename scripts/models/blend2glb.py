"""A NASA .blend file -> .glb for nasa.mjs, for the two rovers NASA offers only as Blender files.

    python3 scripts/models/blend2glb.py <in.blend> <out.glb> [frame]

Needs bpy (requirements-dev.txt says how). Scripts inside the .blend are not run. Lights, cameras and parts hidden in the file are
left out; modifiers and the pose at `frame` are applied.
"""
import sys
import bpy

src, out = sys.argv[1:3]
bpy.ops.wm.open_mainfile(filepath=src, use_scripts=False, load_ui=False)
if len(sys.argv) > 3:
    bpy.context.scene.frame_set(int(sys.argv[3]))
shown = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.visible_get()]
print(len(shown), "parts,", sum(len(o.data.polygons) for o in shown), "faces, frame", bpy.context.scene.frame_current)
# a copy of each part as it stands at that frame, without its bones and keys
now, copies = bpy.context.evaluated_depsgraph_get(), []
for o in shown:
    at = o.evaluated_get(now)
    m = bpy.data.meshes.new_from_object(at, preserve_all_data_layers=True, depsgraph=now)
    m.transform(at.matrix_world)
    if at.matrix_world.determinant() < 0:
        m.flip_normals()
    copies.append(bpy.data.objects.new(o.name + "_still", m))
bpy.ops.object.select_all(action="DESELECT")
for c in copies:
    bpy.context.scene.collection.objects.link(c)
    c.select_set(True)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_apply=True, export_animations=False, export_yup=True)
