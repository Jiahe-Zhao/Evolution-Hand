"""Display skin that can render prototype rest geometry without touching assets."""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from ax50_visualskin import asset_path
from ax50_visualskin.visual import deform


class PrototypeVisualSkin:
    """Same deformation as ``ax50_visualskin.visual.VisualSkin``.

    ``rest_vertices`` (world metres at rest) overrides the baseline display
    skin so Stage 3 radius changes are visible in renders and remain consistent
    with the prototype collision hulls.
    """

    def __init__(self, side, body_names, device="cuda:0", rest_vertices=None):
        self.side = side
        self.device = device
        z = dict(np.load(asset_path(side) / "display_skin.npz"))
        self.faces = z["faces"]
        self.names = [str(x).rsplit("/", 1)[-1] for x in body_names]
        rest_names = list(z["bone_names"])
        used = np.unique(z["bone_indices"])
        self.used = used
        self.current_ids = np.array([self.names.index(str(rest_names[i])) for i in used])
        self.rest_q = z["rest_body_q"][used]
        mapping = {int(i): j for j, i in enumerate(used)}
        ids = np.array([[mapping[int(i)] for i in row] for row in z["bone_indices"]], np.int32)
        vertices = z["vertices"] if rest_vertices is None else np.asarray(rest_vertices, dtype=np.float64)
        with wp.ScopedDevice(device):
            self.rest = wp.array(vertices, dtype=wp.vec3)
            self.ids = wp.array(ids, dtype=wp.vec4i)
            self.weights = wp.array(z["weights"], dtype=wp.vec4)
            self.delta = wp.empty(len(used), dtype=wp.transform)
            self.vertices = wp.empty(len(vertices), dtype=wp.vec3)
        self._rest_rot = Rotation.from_quat(self.rest_q[:, 3:])
        self._rest_inv = self._rest_rot.inv()

    def update(self, body_q):
        """Return ``(vertices, faces)`` in world metres."""
        poses = body_q.numpy() if isinstance(body_q, wp.array) else np.asarray(body_q)
        poses = poses[self.current_ids]
        rot = Rotation.from_quat(poses[:, 3:]) * self._rest_inv
        trans = poses[:, :3] - rot.apply(self.rest_q[:, :3])
        self.delta.assign(np.column_stack([trans, rot.as_quat()]).astype(np.float32))
        wp.launch(
            deform,
            len(self.vertices),
            inputs=[self.rest, self.ids, self.weights, self.delta, self.vertices],
            device=self.device,
        )
        return self.vertices.numpy(), self.faces
