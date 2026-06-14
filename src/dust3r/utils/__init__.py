from .image import normalize_rgb, denormalize_rgb

from .render import render_meshes, vis_heatmap, OPENCV_TO_OPENGL_CAMERA_CONVENTION

def __getattr__(name):
    if name == "SMPL_Layer":
        try:
            from .smpl_layer import SMPL_Layer
        except ModuleNotFoundError as exc:
            if exc.name == "roma":
                raise ModuleNotFoundError(
                    "roma is required only for SMPL_Layer. "
                    "Install it with: pip install roma"
                ) from exc
            raise
        globals()["SMPL_Layer"] = SMPL_Layer
        return SMPL_Layer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "normalize_rgb",
    "denormalize_rgb",
    "render_meshes",
    "vis_heatmap",
    "OPENCV_TO_OPENGL_CAMERA_CONVENTION",
    "SMPL_Layer",
]
