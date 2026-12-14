"""Project points into the unrotated, native RGB image (u right, v down)."""

import numpy as np

GAZE_MAX_AGE_NS = 50_000_000


def normalized_rgb(camera, point_camera):
    p = np.asarray(point_camera, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or p[2] <= 0:
        return None
    px = camera.project(p)
    if px is None:
        return None
    uv = np.asarray(px).reshape(2) / np.asarray(camera.get_image_size()).reshape(2)
    return uv if np.isfinite(uv).all() and (uv >= 0).all() and (uv < 1).all() else None


def gaze_on_rgb(
    gaze, gaze_ns, rgb_ns, camera, camera_from_cpf, *, robot_from_camera=None, plane_z=0.0
):
    """Return (normalized xy, depth source) at the RGB exposure, or None.

    camera_from_cpf transforms the CPF at the gaze capture into the RGB camera
    at the image capture. An optional tabletop intersection is marked explicitly.
    """
    from projectaria_tools.core import mps

    if (
        gaze is None
        or not gaze.combined_gaze_valid
        or camera_from_cpf is None
        or not 0 <= rgb_ns - gaze_ns <= GAZE_MAX_AGE_NS
        or not np.isfinite([gaze.yaw, gaze.pitch]).all()
    ):
        return None
    measured = np.isfinite(gaze.depth) and gaze.depth > 0
    point = mps.get_eyegaze_point_at_depth(gaze.yaw, gaze.pitch, gaze.depth if measured else 1.0)
    origin = camera_from_cpf[:3, 3]
    ray = camera_from_cpf[:3, :3] @ np.asarray(point).reshape(3)
    scale = 1.0
    if not measured:
        if robot_from_camera is None:
            return None
        vertical = robot_from_camera[2, :3]
        dz = vertical @ ray
        if abs(dz) < 1e-8:
            return None
        scale = (plane_z - robot_from_camera[2, 3] - vertical @ origin) / dz
        if scale <= 0:
            return None
    uv = normalized_rgb(camera, origin + scale * ray)
    return None if uv is None else (uv, "depth" if measured else "table")
