"""Sequential, opt-in prototype stages for the AX50 rigid tactile hand.

Stage 1  PIP -> DIP control coordination (not an anatomical tendon).
Stage 2  Four real MCP lateral abduction/adduction axes (additive DOFs).
Stage 3  Parameterised finger and thumb phalanx radius increase.

The class subclasses :class:`ax50_rigid.runtime.HandRuntime` and rebuilds the
same model with explicit prototype edits. Independent joint-space defaults are
unchanged, but all prototype collision shapes use a 0.8 mm contact gap rather
than the baseline runtime's default. This is a physical contact change.
"""
import hashlib
import json

import numpy as np
import warp as wp
import newton
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics as P
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from ax50_visualskin import asset_path
from ax50_rigid.runtime import (
    HandRuntime as RigidHandRuntime,
    accumulate,
    hand_pd,
    integrate_tactile,
    lump_tissue_mass,
    peaks,
)

from .visual import PrototypeVisualSkin

DISTAL_FINGERS = (2, 3, 4, 5)
FINGER_SEGMENTS = (1, 2, 3)
THUMB_SEGMENTS = (1, 2)

# Engineering design targets, informed by human/Shadow/Sharpa hand proportions
# but not an exact anatomical standard. Width is bone-local X, depth is
# bone-local Y, length is bone-local Z. Metacarpals, palm and thenar stay at
# baseline size; only the phalanges are re-proportioned.
FINGER_PROFILES = {
    "anthro_v1": dict(
        proximal_width_over_palm={1: 0.25, 2: 0.235, 3: 0.235, 4: 0.225, 5: 0.195},
        segment_width_over_proximal={
            1: {1: 1.0, 2: 0.90},
            2: {1: 1.0, 2: 0.92, 3: 0.85},
            3: {1: 1.0, 2: 0.92, 3: 0.85},
            4: {1: 1.0, 2: 0.92, 3: 0.85},
            5: {1: 1.0, 2: 0.92, 3: 0.85},
        },
        depth_over_width=0.85,
        # Local joint-end narrowing. The full-width shaft still reaches the
        # design target; only the transition next to each joint is tapered so
        # a re-proportioned phalanx does not collide with its neighbour's
        # metacarpal head. Values are engineering choices, not anatomy claims.
        joint_taper=dict(
            base_scale=0.86,
            base_length_m=0.009,
            max_base_fraction=0.5,
            tip_scale=0.94,
            tip_length_m=0.002,
            max_tip_fraction=0.2,
        ),
    ),
}


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def palm_width(skin):
    """World Z extent of the four metacarpal dominant-owner skin envelopes.

    In the asset rest frame the four metacarpals are spread along world Z and
    the fingers run along world +X, so this is the across-palm width.
    """
    owner = np.asarray(skin["bone_indices"])[
        np.arange(len(skin["vertices"])), np.argmax(skin["weights"], axis=1)
    ]
    names = [str(n) for n in skin["bone_names"]]
    selected = np.isin(owner, [names.index(f"link_{d}_0") for d in DISTAL_FINGERS])
    vertices = np.asarray(skin["vertices"], dtype=np.float64)[selected]
    return float(np.ptp(vertices[:, 2]))


def pure_bone_extents(skin, name, min_weight=0.99):
    """Bone-local X/Y/Z extent of vertices dominated by ``name`` above ``min_weight``."""
    owner = np.asarray(skin["bone_indices"])[
        np.arange(len(skin["vertices"])), np.argmax(skin["weights"], axis=1)
    ]
    names = [str(n) for n in skin["bone_names"]]
    bone = names.index(name)
    selected = (owner == bone) & (
        np.asarray(skin["weights"]).max(axis=1) > min_weight
    )
    rest = np.asarray(skin["rest_body_q"], dtype=np.float64)[bone]
    local = Rotation.from_quat(rest[3:]).inv().apply(
        np.asarray(skin["vertices"], dtype=np.float64)[selected] - rest[:3]
    )
    return np.ptp(local, axis=0)


def bone_local_z_range(skin, name):
    """Bone-local Z span of all vertices owned by ``name`` (blended ends included)."""
    owner = np.asarray(skin["bone_indices"])[
        np.arange(len(skin["vertices"])), np.argmax(skin["weights"], axis=1)
    ]
    names = [str(n) for n in skin["bone_names"]]
    bone = names.index(name)
    selected = owner == bone
    rest = np.asarray(skin["rest_body_q"], dtype=np.float64)[bone]
    local = Rotation.from_quat(rest[3:]).inv().apply(
        np.asarray(skin["vertices"], dtype=np.float64)[selected] - rest[:3]
    )
    return float(local[:, 2].min()), float(local[:, 2].max())


def _taper_for_bone(spec, z_max):
    if not spec:
        return None
    base_len = min(spec["base_length_m"], spec["max_base_fraction"] * z_max)
    tip_len = min(spec["tip_length_m"], spec["max_tip_fraction"] * z_max)
    return dict(
        base_scale=float(spec["base_scale"]),
        base_length_m=float(base_len),
        tip_scale=float(spec["tip_scale"]),
        tip_length_m=float(tip_len),
        tip_start_m=float(z_max - tip_len),
    )


def profile_factors(skin, profile="anthro_v1"):
    """Per-bone (sx, sy) radial factors and the measurements behind them."""
    if profile not in FINGER_PROFILES:
        raise ValueError(f"unknown finger_profile {profile!r}")
    spec = FINGER_PROFILES[profile]
    width = palm_width(skin)
    factors = {}
    bones = {}
    for digit, segment_factors in spec["segment_width_over_proximal"].items():
        proximal_width = spec["proximal_width_over_palm"][digit] * width
        for segment, segment_factor in segment_factors.items():
            name = f"link_{digit}_{segment}"
            base = pure_bone_extents(skin, name)
            target_width = proximal_width * segment_factor
            target_depth = spec["depth_over_width"] * target_width
            factors[name] = (target_width / base[0], target_depth / base[1])
            _, z_max = bone_local_z_range(skin, name)
            bones[name] = dict(
                digit=digit,
                segment=segment,
                base_extent_m=base.tolist(),
                target_width_m=target_width,
                target_depth_m=target_depth,
                radial_x_factor=factors[name][0],
                radial_y_factor=factors[name][1],
                local_z_max_m=z_max,
                taper=_taper_for_bone(spec.get("joint_taper"), z_max),
            )
    return dict(
        profile=profile,
        palm_width_m=width,
        proximal_width_over_palm=spec["proximal_width_over_palm"],
        segment_width_over_proximal=spec["segment_width_over_proximal"],
        depth_over_width=spec["depth_over_width"],
        joint_taper=spec.get("joint_taper"),
        bones=bones,
    )


def _apply_bone_factors(skin, factors, tapers=None):
    """Scale each bone-local X/Y coordinate, keeping the weighted blend continuous.

    ``tapers`` optionally narrows the radial scale next to the bone ends. It is
    applied per influence before the weighted blend, so the surface stays
    continuous and both the visual mesh and the collision hulls see it.
    """
    vertices = np.asarray(skin["vertices"], dtype=np.float64)
    rest = np.asarray(skin["rest_body_q"], dtype=np.float64)
    indices = np.asarray(skin["bone_indices"])
    weights = np.asarray(skin["weights"], dtype=np.float64)
    names = [str(n) for n in skin["bone_names"]]
    scale = np.ones((len(names), 2))
    for name, (sx, sy) in factors.items():
        scale[names.index(name)] = (sx, sy)
    if tapers:
        base_scale = np.ones(len(names))
        base_len = np.zeros(len(names))
        tip_scale = np.ones(len(names))
        tip_len = np.zeros(len(names))
        tip_start = np.full(len(names), np.inf)
        for name, taper in tapers.items():
            i = names.index(name)
            base_scale[i] = taper["base_scale"]
            base_len[i] = taper["base_length_m"]
            tip_scale[i] = taper["tip_scale"]
            tip_len[i] = taper["tip_length_m"]
            tip_start[i] = taper["tip_start_m"]
    out = np.zeros_like(vertices)
    total = np.zeros(len(vertices))
    for k in range(indices.shape[1]):
        bi = indices[:, k]
        w = weights[:, k]
        rot = Rotation.from_quat(rest[bi, 3:])
        local = rot.inv().apply(vertices - rest[bi, :3])
        sx = scale[bi, 0].copy()
        sy = scale[bi, 1].copy()
        if tapers:
            z = local[:, 2]
            factor = np.ones(len(z))
            active = base_len[bi] > 0.0
            if active.any():
                u = smoothstep(z[active] / base_len[bi][active])
                factor[active] = base_scale[bi][active] + (1.0 - base_scale[bi][active]) * u
            active = np.isfinite(tip_start[bi]) & (tip_len[bi] > 0.0)
            if active.any():
                u = smoothstep((z[active] - tip_start[bi][active]) / tip_len[bi][active])
                factor[active] *= 1.0 + (tip_scale[bi][active] - 1.0) * u
            sx *= factor
            sy *= factor
        local[:, 0] *= sx
        local[:, 1] *= sy
        world = rot.apply(local) + rest[bi, :3]
        out += w[:, None] * world
        total += w
    return out / np.maximum(total, 1e-20)[:, None]


def scale_display_skin_profile(skin, profile="anthro_v1"):
    """Apply an opt-in anatomical proportion profile to the display skin.

    Returns ``(vertices, measurements)``. Only phalanges are scaled; the
    metacarpal, palm and thenar keep their baseline geometry. Lengths, joint
    anchors, mass and inertia are untouched.
    """
    measurements = profile_factors(skin, profile)
    factors = {
        name: (row["radial_x_factor"], row["radial_y_factor"])
        for name, row in measurements["bones"].items()
    }
    tapers = {
        name: row["taper"]
        for name, row in measurements["bones"].items()
        if row.get("taper")
    }
    return _apply_bone_factors(skin, factors, tapers=tapers), measurements


def _bone_radial_scale(name, scale, segments):
    parts = str(name).split("_")
    if len(parts) == 3 and parts[0] == "link":
        try:
            digit, segment = int(parts[1]), int(parts[2])
        except ValueError:
            return 1.0
        if digit in segments and segment in segments[digit]:
            return scale
    return 1.0


def scale_display_skin(skin, scale, segments=None, **_ignored):
    """Scale bone-local X/Y for four finger phalanges and thumb prox/distal.

    ``segments`` optionally maps digit numbers to segment numbers. The
    metacarpal/thenar (``link_1_0``) and palm are never scaled. Longitudinal
    coordinates and joint anchors are unchanged; weighted transitions remain
    continuous. The sole scale controls both fingers and thumb phalanges.
    """
    if segments is None:
        segments = {1: THUMB_SEGMENTS, **{d: FINGER_SEGMENTS for d in DISTAL_FINGERS}}
    if scale == 1.0:
        return np.asarray(skin["vertices"], dtype=np.float64).copy()
    names = [str(n) for n in skin["bone_names"]]
    factors = {
        name: (factor, factor)
        for name in names
        for factor in (_bone_radial_scale(name, scale, segments),)
        if factor != 1.0
    }
    return _apply_bone_factors(skin, factors)


def add_lateral_axes(stage, side, limit_deg=10.0, mass=1e-5, inertia=1e-10):
    """Author four MCP lateral joints in the USD session layer.

    Each finger gets a massless-ish carrier body coincident with ``link_N_0``
    and a revolute ``digit_N_abduct`` joint about bone-local Y (world Y at
    rest).  The existing ``digit_N_flex_1`` joint is reparented onto the
    carrier, so lateral motion is additive to flexion and arch.
    """
    root = f"/ax50_{side}"
    geom = f"{root}/Geometry"
    joints = f"{root}/Joints"
    made = []
    for digit in DISTAL_FINGERS:
        base = f"{geom}/link_{digit}_0"
        base_prim = stage.GetPrimAtPath(base)
        if not base_prim:
            raise RuntimeError(f"missing USD body {base}")
        translate = base_prim.GetAttribute("xformOp:translate").Get()
        orient = base_prim.GetAttribute("xformOp:orient").Get()

        carrier_path = f"{geom}/mcp_lat_{digit}"
        xform = UsdGeom.Xform.Define(stage, carrier_path)
        xform.AddTranslateOp().Set(translate)
        xform.AddOrientOp().Set(orient)
        prim = xform.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        mass_api = P.MassAPI.Apply(prim)
        mass_api.CreateDensityAttr(0.0)
        mass_api.CreateMassAttr(float(mass))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        joint_path = f"{joints}/digit_{digit}_abduct"
        joint = P.RevoluteJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(base)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(carrier_path)])
        joint.CreateAxisAttr("Y")
        # The carrier shares the metacarpal frame, but its rotation pivot
        # must be the existing MCP anchor, not the metacarpal origin.
        flex_joint = P.RevoluteJoint(stage.GetPrimAtPath(f"{joints}/digit_{digit}_flex_1"))
        mcp_anchor = flex_joint.GetLocalPos0Attr().Get()
        joint.CreateLocalPos0Attr(mcp_anchor)
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr(mcp_anchor)
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLowerLimitAttr(-float(limit_deg))
        joint.CreateUpperLimitAttr(float(limit_deg))
        joint.CreateCollisionEnabledAttr(False)

        flex_path = f"{joints}/digit_{digit}_flex_1"
        flex_prim = stage.GetPrimAtPath(flex_path)
        if not flex_prim:
            raise RuntimeError(f"missing USD joint {flex_path}")
        P.RevoluteJoint(flex_prim).CreateBody0Rel().SetTargets([Sdf.Path(carrier_path)])
        made.append((digit, carrier_path, joint_path))
    return made


class PrototypeHand(RigidHandRuntime):
    """Opt-in prototype stages layered on the unchanged baseline runtime."""

    def __init__(
        self,
        side="left",
        wrist="locked",
        coordination="independent",
        pip_dip_ratio=0.65,
        distal_residual=0.0,
        mcp_lateral=False,
        mcp_lateral_limit_deg=10.0,
        finger_radius_scale=1.0,
        finger_profile=None,
        collision_surface=None,
        self_contact_tactile=False,
        **kwargs,
    ):
        if coordination not in ("independent", "pip_dip"):
            raise ValueError("coordination must be 'independent' or 'pip_dip'")
        if not 0.0 <= pip_dip_ratio <= 2.0:
            raise ValueError("pip_dip_ratio must be in [0, 2]")
        if finger_radius_scale < 1.0:
            raise ValueError("finger_radius_scale must be >= 1 (baseline or thicker)")
        if finger_profile is not None and finger_profile not in FINGER_PROFILES:
            raise ValueError(f"finger_profile must be one of {sorted(FINGER_PROFILES)} or None")
        if finger_profile is not None and finger_radius_scale != 1.0:
            raise ValueError("finger_profile and finger_radius_scale are mutually exclusive")
        if collision_surface not in (None, "mineral_v3"):
            raise ValueError("collision_surface must be None or 'mineral_v3'")
        self.coordination = coordination
        self.pip_dip_ratio = float(pip_dip_ratio)
        self.mcp_lateral = bool(mcp_lateral)
        self.mcp_lateral_limit_deg = float(mcp_lateral_limit_deg)
        self.finger_radius_scale = float(finger_radius_scale)
        self.finger_profile = finger_profile
        self.collision_surface = collision_surface
        self.self_contact_tactile_enabled = bool(self_contact_tactile)
        self.profile_measurements = None
        self.surface_provenance = None
        self._residual = self._normalise_residual(distal_residual)
        super().__init__(side=side, wrist=wrist, **kwargs)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _normalise_residual(value):
        if isinstance(value, dict):
            return {digit: float(value.get(digit, value.get(str(digit), 0.0))) for digit in DISTAL_FINGERS}
        return {digit: float(value) for digit in DISTAL_FINGERS}

    def set_distal_residual(self, residual):
        """Set the independent DIP residual (radians) used by pip_dip mode."""
        self._residual = self._normalise_residual(residual)

    @staticmethod
    def _sha256(array):
        return hashlib.sha256(
            np.ascontiguousarray(array, dtype=np.float64).tobytes()
        ).hexdigest()

    def _surface_provenance(self, raw_skin, base_vertices, collision_vertices, thumb_report):
        """Hashes and provenance for the shared render/collision surface."""
        return dict(
            collision_surface=self.collision_surface,
            base_profile=self.finger_profile,
            finger_radius_scale=self.finger_radius_scale,
            base_vertices_sha256=self._sha256(base_vertices),
            collision_vertices_sha256=self._sha256(collision_vertices),
            faces_sha256=self._sha256(raw_skin["faces"]),
            weights_sha256=self._sha256(raw_skin["weights"]),
            max_offset_from_base_mm=float(
                np.linalg.norm(collision_vertices - base_vertices, axis=1).max() * 1000.0
            ),
            thumb_report=thumb_report,
            applied_before_hull_build=True,
            visual_uses_same_vertices=True,
            collision_approximation=(
                "per-bone convex hull of the shared skin surface; convex hulls may "
                "bridge concavities such as the first web; no additional "
                "self-collision exclusions"
            ),
        )

    def _build(self, iterations, indent, gravity, scene_builder):
        self.asset = asset_path(self.side)
        self.convention = json.loads((self.asset / "joint_convention.json").read_text())[
            "canonical_to_native"
        ]
        stage = Usd.Stage.Open(str(self.asset / "hand.usda"))
        stage.SetEditTarget(stage.GetSessionLayer())
        for prim in list(stage.Traverse()):
            if prim.IsA(P.Joint) and (
                indent
                or (
                    self.wrist == "locked"
                    and prim.GetName().startswith(("wrist_", "diagnostic_wrist_"))
                )
            ):
                P.FixedJoint.Define(stage, prim.GetPath())
        self.lateral_axes = (
            add_lateral_axes(stage, self.side, self.mcp_lateral_limit_deg)
            if self.mcp_lateral
            else []
        )
        for _, _, joint_path in self.lateral_axes:
            name = joint_path.rsplit("/", 1)[-1]
            # Canonical + must produce mirror-image motion on the two hands.
            self.convention[name] = 1.0 if self.side == "left" else -1.0

        b = newton.ModelBuilder(gravity=gravity)
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.add_usd(
            stage,
            xform=wp.transform(self.position, self.orientation),
            collapse_fixed_joints=False,
            enable_self_collisions=True,
        )
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs

        if isinstance(b._shape_collision_filter_pairs, list):
            pairs = _BuilderShapeCollisionFilterPairs()
            for pair in b._shape_collision_filter_pairs:
                pairs.append(pair)
            b._shape_collision_filter_pairs = pairs
        self.hand_body_count = b.body_count
        self.body_names = [str(n).rsplit("/", 1)[-1] for n in b.body_label]
        self.joint_names = [""] * len(b.joint_target_ke)
        for j, label in enumerate(b.joint_label):
            if b.joint_type[j] == newton.JointType.FIXED:
                continue
            i = b.joint_qd_start[j]
            self.joint_names[i] = str(label).rsplit("/", 1)[-1]
            b.joint_target_mode[i] = newton.JointTargetMode.NONE
            b.joint_target_ke[i] = 0.0
            b.joint_target_kd[i] = 0.0
            b.joint_armature[i] = 0.00008
        for i in range(b.shape_count):
            b.shape_flags[i] = int(b.shape_flags[i]) & ~int(newton.ShapeFlags.COLLIDE_SHAPES)

        raw_skin = dict(np.load(self.asset / "display_skin.npz"))
        raw_owner = raw_skin["bone_indices"][
            np.arange(len(raw_skin["vertices"])), np.argmax(raw_skin["weights"], axis=1)
        ]
        # Lumping uses the baseline skin so total mass/inertia are unchanged.
        self.lumped_skin_mass_kg = lump_tissue_mass(
            b, self.asset, raw_skin, raw_owner, self.body_names
        )
        skin = raw_skin
        if self.finger_profile is not None:
            skin_vertices, self.profile_measurements = scale_display_skin_profile(
                raw_skin, self.finger_profile
            )
        else:
            skin_vertices = scale_display_skin(raw_skin, self.finger_radius_scale)
        base_vertices = np.array(skin_vertices, copy=True)
        thumb_report = None
        if self.collision_surface == "mineral_v3":
            # Apply the Mineral v3 cosmetic surface to the anthropometric skin
            # before any collision hull is built, so rendering and physics share
            # one surface. Mass is lumped from the raw skin above and is
            # unaffected.
            from .thumb_appearance import thumb_vertices

            base_skin = dict(raw_skin)
            base_skin["vertices"] = base_vertices
            skin_vertices, thumb_report = thumb_vertices(base_skin, self.side)
        if (
            self.finger_profile is not None
            or self.finger_radius_scale != 1.0
            or self.collision_surface is not None
        ):
            skin = dict(raw_skin)
            skin["vertices"] = skin_vertices
        owner = raw_owner
        self.skin_rest_vertices = skin_vertices
        self.skin_arrays = dict(
            vertices=skin_vertices,
            faces=raw_skin["faces"],
            bone_indices=raw_skin["bone_indices"],
            weights=raw_skin["weights"],
            bone_names=raw_skin["bone_names"],
            rest_body_q=raw_skin["rest_body_q"],
        )
        self.surface_provenance = self._surface_provenance(
            raw_skin, base_vertices, skin_vertices, thumb_report
        )
        self.skin_shapes = []
        self.skin_manifest = []
        for bone in np.unique(owner):
            name = str(skin["bone_names"][bone])
            body = self.body_names.index(name)
            rest = skin["rest_body_q"][bone]
            vertices = Rotation.from_quat(rest[3:]).inv().apply(
                skin["vertices"][owner == bone] - rest[:3]
            )
            hull = trimesh.convex.convex_hull(vertices)
            mesh = newton.Mesh(
                vertices=np.asarray(hull.vertices, dtype=np.float32),
                indices=np.asarray(hull.faces, dtype=np.int32).ravel(),
            )
            shape = b.add_shape_mesh(
                body,
                mesh=mesh,
                cfg=newton.ModelBuilder.ShapeConfig(
                    density=0.0, mu=0.8, ke=20000.0, kd=100.0, gap=0.0008
                ),
                label="rigid_skin/" + name,
            )
            self.skin_shapes.append(shape)
            self.skin_manifest.append(
                dict(
                    body=name,
                    shape=shape,
                    vertices=len(hull.vertices),
                    volume_m3=float(hull.volume),
                )
            )
        shape_by_body = {item["body"]: item["shape"] for item in self.skin_manifest}
        self.internal_palm_pairs = [
            ("link_1_0", "link_2_0"),
            ("link_2_0", "link_3_0"),
            ("link_3_0", "link_4_0"),
            ("link_4_0", "link_5_0"),
        ]
        for a, c in self.internal_palm_pairs:
            b.shape_collision_filter_pairs.append((shape_by_body[a], shape_by_body[c]))
        # Preserve the baseline's anatomical parent-child collision policy after
        # inserting a carrier between each finger base and proximal phalanx.
        # Neighbor fingers and all other non-parent self-collisions stay enabled.
        for digit in DISTAL_FINGERS if self.mcp_lateral else ():
            pair = (shape_by_body[f"link_{digit}_0"], shape_by_body[f"link_{digit}_1"])
            if pair not in b.shape_collision_filter_pairs:
                b.shape_collision_filter_pairs.append(pair)
        self.hand_dof_count = len(self.joint_names)
        self.caps = wp.array(
            [0.8 if n.startswith("digit_") else 1.0 for n in self.joint_names],
            dtype=float,
            device=self.device,
        )
        self.action_names = [n for n in self.joint_names if n and n != "tissue"]
        self.action_indices = np.array(
            [self.joint_names.index(n) for n in self.action_names], dtype=int
        )
        self.signs = np.array([self.convention[n] for n in self.action_names])
        if hasattr(self, "_add_brush"):
            self._add_brush(b)
        if scene_builder is not None:
            scene_builder(b)
        b.request_contact_attributes("force")
        self.model = b.finalize(device=self.device)
        self.body_names_all = [str(n).rsplit("/", 1)[-1] for n in self.model.body_label]
        self.state = self.model.state()
        self.next = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.control = self.model.control()
        self.target = wp.clone(self.state.joint_q)
        self._initial_q = self.state.joint_q.numpy().copy()
        lower = self.model.joint_limit_lower.numpy()[self.action_indices] * self.signs
        upper = self.model.joint_limit_upper.numpy()[self.action_indices] * self.signs
        self.action_lower = np.minimum(lower, upper)
        self.action_upper = np.maximum(lower, upper)
        self.rigid = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=str(self.device) == "cpu",
            use_mujoco_contacts=True,
            iterations=iterations,
            nconmax=4096,
            njmax=8192,
            integrator="implicitfast",
        )
        capacity = 4096 if str(self.device) == "cpu" else max(
            4096, self.rigid.get_max_contact_count()
        )
        self.collision = newton.CollisionPipeline(self.model, rigid_contact_max=capacity)
        self.contacts = self.collision.contacts()
        self.rigid_observation = self.contacts
        self.total_force = wp.zeros(self.hand_body_count, dtype=wp.vec3, device=self.device)
        self.current_rigid_load = wp.zeros(self.hand_body_count, device=self.device)
        self.peak_rigid_load = wp.zeros(self.hand_body_count, device=self.device)
        self.active_contacts = wp.zeros(self.hand_body_count, dtype=int, device=self.device)
        self.force_impulse = wp.zeros(self.hand_body_count, dtype=wp.vec3, device=self.device)
        self.load_impulse = wp.zeros(self.hand_body_count, device=self.device)
        self._tactile_window_duration = 0.0
        self._advance_graph = None
        self.indent = indent

    # ------------------------------------------------------------ coordination
    def set_targets(self, targets, distal_residual=None):
        """Set canonical targets; in pip_dip mode DIP targets are derived.

        The mapping is ``DIP = ratio * PIP + residual`` clamped to the DIP
        joint limits.  It is a control-coordination prototype, not a tendon.
        """
        super().set_targets(targets)
        if self.coordination != "pip_dip":
            return
        residual = self._normalise_residual(
            self._residual if distal_residual is None else distal_residual
        )
        target = self.target.numpy()
        for digit in DISTAL_FINGERS:
            pip_name = f"digit_{digit}_flex_2"
            dip_name = f"digit_{digit}_flex_3"
            pip_i = self.action_names.index(pip_name)
            dip_i = self.action_names.index(dip_name)
            pip = target[self.action_indices[pip_i]] * self.signs[pip_i]
            dip = self.pip_dip_ratio * pip + residual[digit]
            dip = float(np.clip(dip, self.action_lower[dip_i], self.action_upper[dip_i]))
            target[self.action_indices[dip_i]] = dip * self.signs[dip_i]
        self.target.assign(target)

    def target_positions(self):
        """Canonical target positions for every action."""
        return self.target.numpy()[self.action_indices] * self.signs

    # -------------------------------------------------------------- diagnostics
    def collision_configuration(self):
        """Report enabled skin collision and the intentional internal exclusions."""
        flags = self.model.shape_flags.numpy()
        gaps = self.model.shape_gap.numpy()[self.skin_shapes]
        raw_pairs = self.model.shape_collision_filter_pairs
        pairs = raw_pairs if isinstance(raw_pairs, (set, list, tuple)) else raw_pairs.numpy().tolist()
        label = {item["shape"]: item["body"] for item in self.skin_manifest}
        skin_pairs = sorted(
            tuple(sorted((label[a], label[b]))) for a, b in pairs if a in label and b in label
        )
        parent_pairs = [
            (f"link_{digit}_{segment}", f"link_{digit}_{segment + 1}")
            for digit in (1, *DISTAL_FINGERS)
            for segment in ((0, 1) if digit == 1 else (0, 1, 2))
        ]
        expected = sorted(tuple(sorted(pair)) for pair in self.internal_palm_pairs + parent_pairs)
        exported = None
        if str(self.device) == "cpu":
            mapping = self.rigid.mjc_geom_to_newton_shape.numpy()[0]
            geom = {int(shape): i for i, shape in enumerate(mapping) if shape in label}
            exported = sorted(set(float(self.rigid.mj_model.geom_gap[geom[s]]) for s in self.skin_shapes))
        return dict(
            skin_shape_count=len(self.skin_shapes),
            collide_shapes_enabled=all(
                bool(int(flags[s]) & int(newton.ShapeFlags.COLLIDE_SHAPES)) for s in self.skin_shapes
            ),
            internal_skin_filter_pairs=[list(pair) for pair in skin_pairs],
            only_internal_palm_pairs_excluded=skin_pairs == expected,
            model_contact_gap_m=sorted(set(float(gap) for gap in gaps)),
            mujoco_exported_geom_gap_m=exported,
            contact_gap_is_not_penetration_tolerance=True,
        )

    def contact_separation(self):
        """Solver contact distances [m], negative for penetration."""
        n = int(self.contacts.rigid_contact_count.numpy()[0])
        if str(self.device) == "cpu":
            return np.array([c.dist for c in self.rigid.mj_data.contact[:n]], dtype=np.float32)
        out = wp.zeros(self.contacts.rigid_contact_max, dtype=wp.float32, device=self.device)
        newton.eval_rigid_contact_kinematics(
            self.model, self.state, self.contacts, out_distance=out
        )
        return out.numpy()[:n]

    def contact_points_world(self):
        """World contact points on both geom bodies, plus their body names.

        The CPU solver stores ``rigid_contact_point0`` in shape0's body frame
        and ``rigid_contact_point1`` in shape1's body frame.  Exposing point1
        directly avoids the approximation of transforming a shape0 point into
        the shape1 frame when classifying, for example, thumb/index pads.
        """
        if str(self.device) != "cpu":
            raise NotImplementedError("contact_points_world currently reads the MuJoCo CPU solver")
        n = int(self.contacts.rigid_contact_count.numpy()[0])
        shape_body = self.model.shape_body.numpy()
        poses = self.state.body_q.numpy()
        s0 = self.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = self.contacts.rigid_contact_shape1.numpy()[:n]
        b0 = shape_body[s0] if n else np.zeros(0, dtype=int)
        b1 = shape_body[s1] if n else np.zeros(0, dtype=int)

        def to_world(points, bodies):
            out = np.array(points[:n], dtype=np.float64, copy=True)
            for i, body in enumerate(bodies):
                if body >= 0:
                    out[i] = (
                        Rotation.from_quat(poses[body, 3:]).apply(out[i]) + poses[body, :3]
                    )
            return out

        p0 = to_world(self.contacts.rigid_contact_point0.numpy(), b0)
        p1 = to_world(self.contacts.rigid_contact_point1.numpy(), b1)
        names = self.body_names_all
        return dict(
            shape0=s0,
            shape1=s1,
            body0=[names[b] if 0 <= b < len(names) else f"body_{b}" for b in b0],
            body1=[names[b] if 0 <= b < len(names) else f"body_{b}" for b in b1],
            point_on_shape0_world_m=p0,
            point_on_shape1_world_m=p1,
            normal_world=self.contacts.rigid_contact_normal.numpy()[:n],
            force_on_shape0_world_N=self.contacts.force.numpy()[:n, :3],
            frame="world",
            units="m",
            source="Newton SolverMuJoCo CPU contact point0/point1",
        )

    def contact_diagnostics(self):
        """Contact summary with penetration, self-contact and per-body loads."""
        records = self.contact_records()
        n = len(records["shape0"])
        shape_body = self.model.shape_body.numpy()
        s0 = records["shape0"]
        s1 = records["shape1"]
        b0 = shape_body[s0]
        b1 = shape_body[s1]
        on_hand0 = (b0 >= 0) & (b0 < self.hand_body_count)
        on_hand1 = (b1 >= 0) & (b1 < self.hand_body_count)
        self_contact = on_hand0 & on_hand1
        external = on_hand0 ^ on_hand1
        distance = self.contact_separation() if n else np.zeros(0)
        forces = records["force_on_shape0_world_N"]
        magnitude = np.linalg.norm(forces, axis=1) if n else np.zeros(0)
        return dict(
            contact_count=n,
            self_contact_count=int(self_contact.sum()),
            external_contact_count=int(external.sum()),
            min_separation_m=float(distance.min()) if n else None,
            max_penetration_m=float(max(0.0, -distance.min())) if n else 0.0,
            max_contact_force_N=float(magnitude.max()) if n else 0.0,
            self_contact_force_N=float(magnitude[self_contact].sum()) if n else 0.0,
            external_contact_force_N=float(magnitude[external].sum()) if n else 0.0,
        )

    def joint_forces(self):
        """Joint drive force (N or N.m) keyed by action name."""
        values = self.control.joint_f.numpy()[self.action_indices] * self.signs
        return dict(zip(self.action_names, values.tolist()))

    def self_contact_tactile(self):
        """Opt-in tactile channel that includes hand-internal contacts.

        Loads are read from the solver contact records. Nothing is fabricated:
        a contact with zero force contributes nothing. External contacts are
        excluded here so this channel is a strict complement of the baseline
        external-only channel.
        """
        records = self.contact_records()
        n = len(records["shape0"])
        shape_body = self.model.shape_body.numpy()
        total = np.zeros((self.hand_body_count, 3), dtype=np.float64)
        load = np.zeros(self.hand_body_count, dtype=np.float64)
        active = np.zeros(self.hand_body_count, dtype=int)
        if n:
            b0 = shape_body[records["shape0"]]
            b1 = shape_body[records["shape1"]]
            forces = records["force_on_shape0_world_N"]
            for i in range(n):
                a, c = int(b0[i]), int(b1[i])
                if not (0 <= a < self.hand_body_count and 0 <= c < self.hand_body_count):
                    continue
                norm = float(np.linalg.norm(forces[i]))
                if norm <= 1.0e-9:
                    continue
                total[a] += forces[i]
                total[c] -= forces[i]
                load[a] += norm
                load[c] += norm
                active[a] += 1
                active[c] += 1
        return dict(
            body_names=self.body_names,
            force_on_body_N=total,
            sum_force_magnitudes_N=load,
            active_contacts=active,
            frame="world",
            units="N",
            source="Newton SolverMuJoCo rigid contact force",
            external_only=False,
            includes_self=True,
            self_only=True,
            includes_external=False,
        )

    def tactile(self, external_only=True):
        if external_only:
            return super().tactile(True)
        if not self.self_contact_tactile_enabled:
            raise ValueError(
                "self-contact tactile channel is opt-in; construct with "
                "self_contact_tactile=True"
            )
        return self.self_contact_tactile()

    def observe(self):
        out = super().observe()
        out["target_joint_position"] = self.target_positions()
        out["coordination"] = self.coordination
        out["pip_dip_ratio"] = self.pip_dip_ratio if self.coordination == "pip_dip" else None
        out["mcp_lateral"] = self.mcp_lateral
        out["finger_radius_scale"] = self.finger_radius_scale
        out["finger_profile"] = self.finger_profile
        out["collision_surface"] = self.collision_surface
        out["action_dim"] = len(self.action_names)
        return out

    def visual_skin(self, **kwargs):
        return PrototypeVisualSkin(
            self.side,
            self.body_names_all,
            device=self.device,
            rest_vertices=self.skin_rest_vertices,
            **kwargs,
        )
