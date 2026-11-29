import argparse, sys, os, math, io
from typing import *
import bpy
import bmesh
from mathutils import Vector, Matrix
import numpy as np
from PIL import Image
import pickle


"""=============== BLENDER ==============="""

IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.import_scene.obj if bpy.app.version[0] < 4 else bpy.ops.wm.obj_import,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.import_scene.usd,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl if bpy.app.version[0] < 4 else bpy.ops.wm.stl_import,
    "usda": bpy.ops.import_scene.usda,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.import_mesh.ply if bpy.app.version[0] < 4 else bpy.ops.wm.ply_import,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}


def init_scene() -> None:
    """Resets the scene to a clean state.

    Returns:
        None
    """
    # delete everything
    for obj in bpy.data.objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)

    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)

    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # install usdz io package
        dirname = os.path.dirname(os.path.realpath(__file__))
        usdz_package = os.path.join(dirname, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_package)
        # enable it
        addon_name = "io_scene_usdz"
        bpy.ops.preferences.addon_enable(module=addon_name)
        # import the usdz
        from io_scene_usdz.import_usdz import import_usdz

        import_usdz(context, filepath=object_path, materials=True, animations=True)
        return None

    # load from existing import functions
    import_function = IMPORT_FUNCTIONS[file_extension]

    print(f"Loading object from {object_path}")
    if file_extension == "blend":
        import_function(directory=object_path, link=False)
    elif file_extension in {"glb", "gltf"}:
        import_function(filepath=object_path, merge_vertices=True, import_shading='NORMALS', bone_heuristic='TEMPERANCE')
    else:
        import_function(filepath=object_path)
        
        
def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene.

    Returns:
        None
    """
    to_remove = []
    for obj in bpy.context.scene.objects:
        if obj.hide_viewport or obj.hide_render:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.hide_select = False
            to_remove.append(obj)
    for obj in to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    # Delete invisible collections
    invisible_collections = [col for col in bpy.data.collections if col.hide_viewport]
    for col in invisible_collections:
        bpy.data.collections.remove(col)
      

def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)

    Returns:
        Tuple[Vector, Vector]: The minimum and maximum coordinates of the bounding box.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> Tuple[float, Vector]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin.

    Mostly taken from the Point-E / Shap-E rendering script
    (https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112),
    but fix for multiple root objects: (see bug report here:
    https://github.com/openai/shap-e/pull/60).

    Returns:
        Tuple[float, Vector]: The scale factor and the offset applied to the scene.
    """
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        # create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]

    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    scene.scale = scene.scale * scale

    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    
    return scale, offset


# =============== NODE TREE PARSING ===============

def extract_image(tex_node, channels):
        image = tex_node.image
        pixels = np.array(image.pixels[:])
        data = pixels.reshape(image.size[1], image.size[0], -1)
        data = data[..., channels]

        if data.dtype != np.uint8:
            data = np.clip(data, 0.0, 1.0)
            data = (data * 255).astype(np.uint8)

        if len(data.shape) == 2:  # Single channel
            pil_image = Image.fromarray(data, mode='L')
        elif data.shape[2] == 3:
            pil_image = Image.fromarray(data, mode='RGB')
        elif data.shape[2] == 4:
            pil_image = Image.fromarray(data, mode='RGBA')
        else:
            raise ValueError("Unsupported channel shape for image")

        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        png_bytes = buffer.getvalue()

        return {
            'image': png_bytes,
            'interpolation': tex_node.interpolation,
            'extension': tex_node.extension,
        }


def try_extract_image(link, expected_channel='RGB'):
    """
    Tries to extract an image from a texture node link.
    Supported sub tree modes:
      - RGB:
        TEX_IMAGE ->
      - R, G, B:
        TEX_IMAGE -> SEPARATE_COLOR ->
      - A:
        TEX_IMAGE ->
    """
    assert expected_channel in ['RGB', 'R', 'G', 'B', 'A'], "Unsupported channel"

    if expected_channel == 'RGB':
        assert link.from_node.type == 'TEX_IMAGE', "Material is not supported"
        assert link.from_socket.name == 'Color', "Material is not supported"
        tex_node = link.from_node
        return extract_image(tex_node, [0, 1, 2])

    if expected_channel in ['R', 'G', 'B']:
        socket_names = {
            'R': {'Red', 'R'},
            'G': {'Green', 'G'},
            'B': {'Blue', 'B'},
        }[expected_channel]
        node_type = link.from_node.type
        node_mode = getattr(link.from_node, 'mode', 'RGB')
        assert node_type in ('SEPARATE_COLOR', 'SEPARATE_RGB', 'SEPRGB') and node_mode == 'RGB', \
            f"Material is not supported, {node_type}, {node_mode}"
        assert link.from_socket.name in socket_names, \
            f"Material is not supported, socket={link.from_socket.name}, expected={sorted(socket_names)}"
        sep_node = link.from_node
        assert sep_node.inputs[0].is_linked and sep_node.inputs[0].links[0].from_node.type == 'TEX_IMAGE', \
            "Material is not supported"
        assert sep_node.inputs[0].links[0].from_socket.name == 'Color', "Material is not supported"
        tex_node = sep_node.inputs[0].links[0].from_node
        channel_index = {
            'R': 0,
            'G': 1,
            'B': 2,
        }[expected_channel]
        return extract_image(tex_node, channel_index)

    if expected_channel == 'A':
        assert link.from_node.type == 'TEX_IMAGE', "Material is not supported"
        assert link.from_socket.name == 'Alpha', "Material is not supported"
        tex_node = link.from_node
        return extract_image(tex_node, 3)


def try_extract_factor(link, mode='color'):
    """
    Tries to extract a factor from a math node link.
    Supported sub tree modes:
      - color:
       ANY -> MIX(MULTIPLY) ->
      - scalar:
       ANY -> MATH(MULTIPLY) ->
    """
    assert mode in ['color','scalar'], "Unsupported mode"

    if mode == 'color':
        # Blender 3.x uses MIX_RGB, Blender 4.0+ uses MIX
        if link.from_node.type in ('MIX', 'MIX_RGB'):
            mix_node = link.from_node
            if hasattr(mix_node, 'data_type'):
                # Blender 4.0+ API
                assert mix_node.data_type == 'RGBA' and mix_node.blend_type == 'MULTIPLY', \
                    f"Material is not supported, {mix_node.data_type}, {mix_node.blend_type}"
                assert not mix_node.inputs['Factor'].is_linked and mix_node.inputs['Factor'].default_value == 1.0, \
                    "Material is not supported"
                if mix_node.inputs['A'].is_linked:
                    assert not mix_node.inputs['B'].is_linked, "Material is not supported"
                    return (list(mix_node.inputs['B'].default_value)[:3], mix_node.inputs['A'].links[0])
                else:
                    assert not mix_node.inputs['A'].is_linked, "Material is not supported"
                    assert mix_node.inputs['B'].is_linked, "Material is not supported"
                    return (list(mix_node.inputs['A'].default_value)[:3], mix_node.inputs['B'].links[0])
            else:
                # Blender 3.x API (MixRGB)
                assert mix_node.blend_type == 'MULTIPLY', f"Material is not supported, blend_type={mix_node.blend_type}"
                # inputs: Fac(0), Color1(1), Color2(2)
                assert not mix_node.inputs[0].is_linked and mix_node.inputs[0].default_value == 1.0, \
                    "Material is not supported"
                if mix_node.inputs[1].is_linked:
                    assert not mix_node.inputs[2].is_linked, "Material is not supported"
                    return (list(mix_node.inputs[2].default_value)[:3], mix_node.inputs[1].links[0])
                else:
                    assert not mix_node.inputs[1].is_linked, "Material is not supported"
                    assert mix_node.inputs[2].is_linked, "Material is not supported"
                    return (list(mix_node.inputs[1].default_value)[:3], mix_node.inputs[2].links[0])
        return ([1.0, 1.0, 1.0], link)

    if mode =='scalar':
        if link.from_node.type == 'MATH':
            math_node = link.from_node
            assert math_node.operation == 'MULTIPLY', "Material is not supported"
            assert math_node.inputs[0].is_linked, "Material is not supported"
            assert not math_node.inputs[1].is_linked, "Material is not supported"
            return (math_node.inputs[1].default_value, math_node.inputs[0].links[0])
        return (1.0, link)


def try_extract_image_with_factor(link, expected_channel='RGB'):
    """
    Tries to extract an image and a factor from a texture node link.
    """
    factor, link = try_extract_factor(link, 'color' if expected_channel in ['RGB'] else 'scalar')
    image = try_extract_image(link, expected_channel)
    return (factor, image)


# =============== VERTEX COLOR x TEXTURE BAKING ===============

def _find_vertex_color_mix(mat):
    """Detect base colors that depend on Color Attribute (glTF COLOR_0) nodes.

    Any Base Color subtree containing a vertex-color node (single mix, nested
    multiply mixes, direct link, ...) cannot be represented by the
    factor/image extraction below, so it gets baked into a plain texture.
    Emission-only materials (glTF alpha-blend imports) are handled the same
    way via their Color input.
    Returns (target_node, socket_name, first_tex_node_or_None) or None.
    """
    if not mat.use_nodes:
        return None
    principled = mat.node_tree.nodes.get('Principled BSDF')
    target = None
    if principled is not None and principled.inputs['Base Color'].is_linked:
        target = (principled, 'Base Color')
    else:
        emission = next((n for n in mat.node_tree.nodes if n.type == 'EMISSION'), None)
        if emission is not None and emission.inputs['Color'].is_linked:
            target = (emission, 'Color')
    if target is None:
        return None
    seen = set()
    first_tex = None
    has_vc = False
    stack = [target[0].inputs[target[1]].links[0].from_node]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type == 'VERTEX_COLOR':
            has_vc = True
        elif node.type == 'TEX_IMAGE':
            if first_tex is None and node.image is not None:
                first_tex = node
        for sock in node.inputs:
            if sock.is_linked:
                stack.append(sock.links[0].from_node)
    if not has_vc:
        return None
    return target[0], target[1], first_tex


def _srgb_encode(x):
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055)


def _eval_base_color_subtree(node, uv, vc):
    """Evaluate a base-color subtree at UV samples (scene-linear RGB).

    Supports TEX_IMAGE (REPEAT wrap), VERTEX_COLOR (interpolated per-loop
    colors passed in) and MULTIPLY mixes of those, which covers the glTF
    COLOR_0 import patterns.
    """
    if node.type == 'TEX_IMAGE':
        img = node.image
        px = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], -1)[..., :3]
        iw, ih = img.size[0], img.size[1]
        xi = np.floor((uv[:, 0] % 1.0) * iw).astype(np.int64) % iw
        yi = np.floor((uv[:, 1] % 1.0) * ih).astype(np.int64) % ih
        return px[yi, xi]
    if node.type == 'VERTEX_COLOR':
        return vc
    if node.type in ('MIX', 'MIX_RGB') and node.blend_type == 'MULTIPLY':
        if hasattr(node, 'data_type'):
            a_sock, b_sock, f_sock = node.inputs['A'], node.inputs['B'], node.inputs['Factor']
        else:
            a_sock, b_sock, f_sock = node.inputs[1], node.inputs[2], node.inputs[0]
        fac = float(f_sock.default_value)
        a = _eval_base_color_subtree(a_sock.links[0].from_node, uv, vc) if a_sock.is_linked \
            else np.broadcast_to(np.array(a_sock.default_value[:3], dtype=np.float32), uv.shape)
        b = _eval_base_color_subtree(b_sock.links[0].from_node, uv, vc) if b_sock.is_linked \
            else np.broadcast_to(np.array(b_sock.default_value[:3], dtype=np.float32), uv.shape)
        return a * (1.0 - fac) + (a * b) * fac
    raise ValueError(f'Unsupported node in base color subtree: {node.type}')


def _software_bake_base_color(obj, mat, slot_index, target_node, sock_name, w, h):
    """Rasterize UV triangles with numpy and evaluate the base-color subtree.

    Fallback for meshes where the Cycles bake silently produces an all-black
    image. Only faces assigned to this material slot are covered, matching
    the per-material bake semantics.
    """
    me = obj.data
    uv_all = np.array([tuple(d.uv) for d in me.uv_layers.active.data], dtype=np.float32)
    ca = None
    for n in mat.node_tree.nodes:
        if n.type == 'VERTEX_COLOR':
            ca = me.color_attributes.get(n.layer_name) if n.layer_name else None
            if ca is None:
                ca = me.color_attributes.active_color
            break
    vc_all = np.array([tuple(d.color) for d in ca.data], dtype=np.float32)[:, :3] if ca is not None \
        else np.ones((len(me.loops), 3), dtype=np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    root = target_node.inputs[sock_name].links[0].from_node
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    for poly in me.polygons:
        if poly.material_index != slot_index:
            continue
        li = list(poly.loop_indices)
        if len(li) < 3:
            continue
        for k in range(1, len(li) - 1):
            idx = [li[0], li[k], li[k + 1]]
            # REPEAT extension: wrap out-of-[0,1] UVs (some glTF assets ship
            # V in [1,2]); triangles crossing the seam get slightly distorted.
            uvs = uv_all[idx] % 1.0
            umin, vmin = uvs.min(axis=0)
            umax, vmax = uvs.max(axis=0)
            x0, x1 = max(0, int(np.floor(umin * w))), min(w - 1, int(np.ceil(umax * w)))
            y0, y1 = max(0, int(np.floor(vmin * h))), min(h - 1, int(np.ceil(vmax * h)))
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(xs[x0:x1 + 1], ys[y0:y1 + 1])
            p = np.stack([gx.ravel(), gy.ravel()], axis=-1)
            a, b, c = uvs
            v0, v1 = b - a, c - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            dp = p - a
            u = (dp[:, 0] * v1[1] - dp[:, 1] * v1[0]) / den
            v = (v0[0] * dp[:, 1] - v0[1] * dp[:, 0]) / den
            inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            if not inside.any():
                continue
            pi = p[inside]
            ui, vi = u[inside], v[inside]
            vc = vc_all[idx[0]] * (1 - ui - vi)[:, None] + vc_all[idx[1]] * ui[:, None] + vc_all[idx[2]] * vi[:, None]
            col = _eval_base_color_subtree(root, pi, vc)
            px_x = np.clip((pi[:, 0] * w).astype(np.int64), 0, w - 1)
            px_y = np.clip((pi[:, 1] * h).astype(np.int64), 0, h - 1)
            out[px_y, px_x] = col
    return out


def bake_vertex_color_mixes():
    """Bake Color Attribute x Texture base colors into plain image textures.

    Uses a Cycles DIFFUSE color-only bake per object, then rewires Base Color
    to the baked texture so the standard extraction path supports it.
    """
    candidates = [mat for mat in bpy.data.materials if _find_vertex_color_mix(mat) is not None]
    if not candidates:
        return
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    candidate_set = set(candidates)
    n_baked = 0
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat not in candidate_set or not obj.data.uv_layers:
                continue
            # Sharing a material across objects would overwrite the bake.
            users = sum(1 for o in scene.objects if o.type == 'MESH'
                        for s in o.material_slots if s.material == mat)
            if users > 1:
                mat = mat.copy()
                slot.material = mat
            found = _find_vertex_color_mix(mat)
            if found is None:
                continue
            target_node, sock_name, tex_node = found
            if tex_node is not None:
                w, h = tex_node.image.size[0], tex_node.image.size[1]
            else:
                w, h = 1024, 1024
            cap = 2048.0 / max(w, h)
            if cap < 1.0:
                w, h = max(1, int(w * cap)), max(1, int(h * cap))
            bake_img = bpy.data.images.new('baked_base_color', width=w, height=h,
                                           alpha=False, float_buffer=True)
            bake_node = mat.node_tree.nodes.new('ShaderNodeTexImage')
            bake_node.image = bake_img
            mat.node_tree.nodes.active = bake_node
            # Bake also targets image nodes in OTHER slots (fallback when the
            # active node is not an image), overwriting source textures via
            # circular self-bakes. Isolate this slot with a texture-less
            # placeholder material during the bake.
            placeholder = bpy.data.materials.new('bake_placeholder')
            placeholder.use_nodes = True
            saved_mats = [s.material for s in obj.material_slots]
            for s in obj.material_slots:
                if s.material is not mat:
                    s.material = placeholder
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            try:
                if target_node.type == 'BSDF_PRINCIPLED':
                    bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'}, margin=8, use_clear=True)
                else:
                    bpy.ops.object.bake(type='EMIT', margin=8, use_clear=True)
            finally:
                for s, m in zip(obj.material_slots, saved_mats):
                    s.material = m
                bpy.data.materials.remove(placeholder)
            px = np.array(bake_img.pixels[:], dtype=np.float32).reshape(h, w, 4)[..., :3]
            # Some meshes make the Cycles bake silently return an all-black
            # image (renders fine, bake covers no texels). Detect that and
            # fall back to a numpy UV rasterization of the base-color subtree.
            src_mean = float(np.array(tex_node.image.pixels[:]).mean()) if tex_node is not None else 1.0
            if px.mean() < 1e-4 and src_mean > 0.02:
                slot_index = next(i for i, s in enumerate(obj.material_slots) if s.material is mat)
                sw, sh = min(w, 1024), min(h, 1024)
                px = _software_bake_base_color(obj, mat, slot_index, target_node, sock_name, sw, sh)
                w, h = sw, sh
                print(f'[INFO] Cycles bake black for {mat.name}; used software bake (mean={px.mean():.4f}).')
            # Bake output is scene-linear; store sRGB-encoded bytes to match
            # how extract_image reads regular (byte/sRGB) textures.
            enc = _srgb_encode(np.clip(px, 0.0, 1.0))
            rgba = np.concatenate([enc, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
            out_img = bpy.data.images.new('baked_base_color_u8', width=w, height=h, alpha=False)
            out_img.colorspace_settings.name = 'sRGB'
            out_img.pixels.foreach_set(rgba.astype(np.float32).ravel())
            bake_node.image = out_img
            mat.node_tree.links.new(bake_node.outputs['Color'], target_node.inputs[sock_name])
            # Deactivate the bake node: otherwise the next slot's bake call
            # re-bakes this material into out_img, which now feeds Base Color
            # (circular dependency -> black textures).
            mat.node_tree.nodes.active = target_node
            bpy.data.images.remove(bake_img)
            n_baked += 1
    print(f'[INFO] Baked {n_baked} vertex-color x texture base colors.')


def main(arg):    
    # Initialize context
    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
    print('[INFO] Scene initialized.')
    
    # Normalize scene
    scale, offset = normalize_scene()
    print('[INFO] Scene normalized.')

    # Bake vertex-color modulated textures into plain textures (glTF COLOR_0)
    bake_vertex_color_mixes()
    
    # Start dumping
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    output = {
        'materials': [],
        'objects': [],
    }

    # Dumping materials
    for mat in bpy.data.materials:
        assert mat.use_nodes == True, "Material is not supported"

        pack = {
            "baseColorFactor": [1.0, 1.0, 1.0],
            "alphaFactor": 1.0,
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
            "alphaMode": "OPAQUE",
            "alphaCutoff": 0.5,
            "baseColorTexture": None,
            "alphaTexture": None,
            "metallicTexture": None,
            "roughnessTexture": None,
        }

        try:
            principled_node = mat.node_tree.nodes.get('Principled BSDF')
            if principled_node is None:
                # glTF alpha-blend/emissive materials import as an
                # Emission + Transparent + Mix Shader tree without Principled.
                # Approximate them from the Emission node's color input.
                emission = next((n for n in mat.node_tree.nodes if n.type == 'EMISSION'), None)
                assert emission is not None, "Material is not supported"
                if emission.inputs['Color'].is_linked:
                    link = emission.inputs['Color'].links[0]
                    factor, image = try_extract_image_with_factor(link, 'RGB')
                    pack["baseColorFactor"] = factor
                    pack["baseColorTexture"] = image
                    try:
                        afactor, aimage = try_extract_image_with_factor(link, 'A')
                        pack["alphaFactor"] = afactor
                        pack["alphaTexture"] = aimage
                        pack["alphaMode"] = "BLEND"
                    except Exception:
                        pass
                else:
                    pack["baseColorFactor"] = list(emission.inputs['Color'].default_value)
                pack["metallicFactor"] = 0.0
                pack["roughnessFactor"] = 0.5
                output['materials'].append(pack)
                continue

            # Handle base color
            if not principled_node.inputs['Base Color'].is_linked:
                pack["baseColorFactor"] = list(principled_node.inputs['Base Color'].default_value)
            else:
                link = principled_node.inputs['Base Color'].links[0]
                if link.from_node.type == 'RGB':
                    pack["baseColorFactor"] = list(link.from_node.outputs[0].default_value)
                else:
                    factor, image = try_extract_image_with_factor(link, 'RGB')
                    pack["baseColorFactor"] = factor
                    pack["baseColorTexture"] = image

            # Handle alpha
            if not principled_node.inputs['Alpha'].is_linked:
                pack["alphaFactor"] = principled_node.inputs['Alpha'].default_value
                if pack["alphaFactor"] < 1.0:
                    pack["alphaMode"] = "BLEND"
            else:
                link = principled_node.inputs['Alpha'].links[0]
                node = link.from_node
                if node.type == 'VALUE':
                    pack["alphaFactor"] = node.outputs[0].default_value
                    if pack["alphaFactor"] < 1.0:
                        pack["alphaMode"] = "BLEND"
                else:
                    pack["alphaMode"] = "BLEND"
                    if node.type == 'MATH':
                        if node.operation == 'ROUND':
                            assert node.inputs[0].is_linked, "Material is not supported"
                            pack["alphaMode"] = "MASK"
                            link = node.inputs[0].links[0]
                        elif node.operation == 'SUBTRACT':
                            assert node.inputs[0].default_value == 1.0 and \
                                node.inputs[1].is_linked and \
                                node.inputs[1].links[0].from_node.type == 'MATH' and \
                                node.inputs[1].links[0].from_node.operation == 'LESS_THAN', \
                                "Material is not supported"
                            assert node.inputs[1].links[0].from_node.inputs[0].is_linked, "Material is not supported"
                            pack["alphaMode"] = "MASK"
                            pack["alphaCutoff"] = node.inputs[1].links[0].from_node.inputs[1].default_value
                            link = node.inputs[1].links[0].from_node.inputs[0].links[0]
                    factor, image = try_extract_image_with_factor(link, 'A')
                    pack["alphaFactor"] = factor
                    pack["alphaTexture"] = image

            # Handle metallic
            if not principled_node.inputs['Metallic'].is_linked:
                pack["metallicFactor"] = principled_node.inputs['Metallic'].default_value
            else:
                link = principled_node.inputs['Metallic'].links[0]
                node = link.from_node
                if node.type == 'VALUE':
                    pack["metallicFactor"] = node.outputs[0].default_value
                else:
                    factor, image = try_extract_image_with_factor(link, 'B')
                    pack["metallicFactor"] = factor
                    pack["metallicTexture"] = image

            # Handle roughness
            if not principled_node.inputs['Roughness'].is_linked:
                pack["roughnessFactor"] = principled_node.inputs['Roughness'].default_value
            else:
                link = principled_node.inputs['Roughness'].links[0]
                node = link.from_node
                if node.type == 'VALUE':
                    pack["roughnessFactor"] = node.outputs[0].default_value
                else:
                    factor, image = try_extract_image_with_factor(link, 'G')
                    pack["roughnessFactor"] = factor
                    pack["roughnessTexture"] = image

            output['materials'].append(pack)
        except:
            with open(arg.output_path + '_error.txt', 'w') as f:
                f.write(str([[n.name] for n in mat.node_tree.nodes]))
            raise RuntimeError("Material is not supported")

    # Dumping meshes
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        
        pack = {
            "vertices": None,
            "faces": None,
            "uvs": None,
            "matIDs": None,
        }
        
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        
        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(eval_mesh)
        bm.free()
                
        pack["vertices"] = np.array([
            v.co[:] for v in eval_mesh.vertices
        ], dtype=np.float32)   # (N, 3)
        
        pack["faces"] = np.array([
            [eval_mesh.loops[i].vertex_index for i in poly.loop_indices]
            for poly in eval_mesh.polygons
        ], dtype=np.int32)   # (F, 3)
        
        pack["normals"] = np.array([
            [eval_mesh.loops[i].normal for i in poly.loop_indices]
            for poly in eval_mesh.polygons
        ], dtype=np.float32)  # (F, 3, 3)
        
        if eval_mesh.uv_layers.active is not None:
            pack["uvs"] = np.array([
                [eval_mesh.uv_layers.active.data[i].uv for i in poly.loop_indices]
                for poly in eval_mesh.polygons
            ], dtype=np.float32)  # (F, 3, 2)

        pack["mat_ids"] = np.array([
            bpy.data.materials.find(obj.material_slots[poly.material_index].name)
            if len(obj.material_slots) > 0 and obj.material_slots[poly.material_index].material is not None else -1
            for poly in eval_mesh.polygons
        ], dtype=np.int32)

        output['objects'].append(pack)

    # Save output
    os.makedirs(os.path.dirname(arg.output_path), exist_ok=True)
    with open(arg.output_path, 'wb') as f:
        pickle.dump(output, f)
    print('[INFO] Output saved to {}.'.format(arg.output_path))

        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
    parser.add_argument('--object', type=str, help='Path to the 3D model file to be rendered.')
    parser.add_argument('--output_path', type=str, default='/tmp', help='The path the output will be dumped to.')
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
    
