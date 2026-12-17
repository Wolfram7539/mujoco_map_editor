"""3D viewport helpers independent of Qt."""
import numpy as np


def zoom_axes(ax, step, reference_spans):
    """Uniform zoom about the view centre, bounded relative to fitted bounds."""
    if not np.isfinite(step) or step == 0:
        return
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    spans = limits[:, 1]-limits[:, 0]
    references = np.asarray(reference_spans)
    ratio = spans/references
    factor = float(np.clip(1.2**(-np.clip(step, -20, 20)),
                           np.max(.02/ratio), np.min(50./ratio)))
    centers = limits.mean(axis=1)
    for setter, center, span in zip((ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d), centers, spans):
        setter(center-span*factor/2, center+span*factor/2)
