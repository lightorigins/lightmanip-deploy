"""What the browser needs to draw a MuJoCo model."""

import mujoco
import numpy as np

from ..robots import PLAIN

KINDS = mujoco.mjtGeom
SHAPES = {  # what the browser can draw
    int(KINDS.mjGEOM_MESH): "mesh",
    int(KINDS.mjGEOM_BOX): "box",
    int(KINDS.mjGEOM_SPHERE): "sphere",
    int(KINDS.mjGEOM_CAPSULE): "capsule",
    int(KINDS.mjGEOM_CYLINDER): "cylinder",
}


def describe(m, looks, views, hidden):
    """The bodies, their shapes and the cameras.

    The browser has its own floor, tables and loose objects. looks: these objects. views: the camera behind each name.
    hidden: the names of the tables' shapes.
    """
    shapes, loose = [], [m.body(name).id for name in looks]
    for i in range(m.ngeom):
        kind, finish = SHAPES.get(int(m.geom_type[i])), m.geom_matid[i]
        color, metal, rough = m.geom_rgba[i], 0, 0.5
        if finish >= 0:
            color = m.mat_rgba[finish] if np.allclose(color, PLAIN) else color
            metal, rough = m.mat_metallic[finish], m.mat_roughness[finish]
        unseen = m.geom_group[i] > 2 or color[3] == 0  # by default MuJoCo does not draw the higher groups either
        if not kind or unseen or m.geom_bodyid[i] in loose or m.geom(i).name in hidden:
            continue
        shape = {"body": int(m.geom_bodyid[i]), "kind": kind, "size": m.geom_size[i].tolist()}
        if kind == "mesh":
            shape["mesh"] = m.mesh(m.geom_dataid[i]).name
        shape |= {"pos": m.geom_pos[i].tolist(), "quat": m.geom_quat[i].tolist(), "color": color[:3].tolist()}
        # MuJoCo has -1 for a material that does not say.
        shapes.append(shape | {"metal": max(float(metal), 0), "rough": float(rough) if rough >= 0 else 0.5})
    cameras = {}
    for name, view in views.items():
        camera = m.cam(view)
        place = {"pos": camera.pos.tolist(), "quat": camera.quat.tolist(), "fovy": float(camera.fovy[0])}
        cameras[name] = {"body": int(camera.bodyid[0]), **place}
    return {
        "bodies": [m.body(i).name for i in range(m.nbody)],
        "shapes": shapes,
        "looks": {name: look._asdict() for name, look in looks.items()},
        "cameras": cameras,
    }


def meshes(m):
    """The robots' meshes: a table of contents, and all vertices (position, normal) and triangles as bytes."""
    contents, blobs, offset = {}, [], 0
    for i in range(m.nmesh):
        faces = slice(m.mesh_faceadr[i], m.mesh_faceadr[i] + m.mesh_facenum[i])
        corners = np.column_stack([m.mesh_face[faces].ravel(), m.mesh_facenormal[faces].ravel()])
        unique, index = np.unique(corners, axis=0, return_inverse=True)
        position = m.mesh_vert[m.mesh_vertadr[i] + unique[:, 0]]
        normal = m.mesh_normal[m.mesh_normaladr[i] + unique[:, 1]]
        vertices = np.hstack([position, normal]).astype("<f4").tobytes()
        triangles = index.astype("<u4").tobytes()
        contents[m.mesh(i).name] = {"offset": offset, "vertices": len(unique), "indices": index.size}
        blobs += [vertices, triangles]
        offset += len(vertices) + len(triangles)
    return contents, b"".join(blobs)
