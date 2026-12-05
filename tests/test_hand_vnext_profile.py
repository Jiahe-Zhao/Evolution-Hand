"""Opt-in ``anthro_v1`` profile tests (geometry, mass/inertia, collision policy).

Run with the pinned interpreter, e.g.::

    /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python \
        tests/test_hand_vnext_profile.py -v

Importing ``render_vnext`` first bootstraps ``portable_runtime`` and the
packaged ``ax50_visualskin`` path, exactly like the project scripts.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/hand_vnext"))
import render_vnext  # noqa: F401,E402  (bootstrap first)

import common  # noqa: E402
from ax50_hand_vnext.prototype import (  # noqa: E402
    FINGER_PROFILES,
    palm_width,
    profile_factors,
    pure_bone_extents,
    scale_display_skin_profile,
)


def build(side, **kwargs):
    return common.build(
        side=side, device="cpu", wrist="locked", mcp_lateral=True,
        coordination="pip_dip", **kwargs
    )


class AnthroProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hands = {}
        for side in ("left", "right"):
            cls.hands[side] = dict(
                baseline=build(side),
                anthro=build(side, finger_profile="anthro_v1"),
            )

    def test_default_is_baseline_and_profile_is_opt_in(self):
        for side in ("left", "right"):
            hand = self.hands[side]["baseline"]
            self.assertIsNone(hand.finger_profile)
            self.assertEqual(hand.finger_radius_scale, 1.0)
            anthro = self.hands[side]["anthro"]
            self.assertEqual(anthro.finger_profile, "anthro_v1")
            self.assertEqual(anthro.finger_radius_scale, 1.0)
            self.assertNotEqual(anthro.profile_measurements, None)

    def test_profile_and_scalar_scale_are_exclusive(self):
        with self.assertRaises(ValueError):
            build("left", finger_profile="anthro_v1", finger_radius_scale=1.1)
        with self.assertRaises(ValueError):
            build("left", finger_profile="does_not_exist")

    def test_measured_extents_match_design_targets(self):
        for side in ("left", "right"):
            hand = self.hands[side]["anthro"]
            measurements = hand.profile_measurements
            self.assertAlmostEqual(
                measurements["palm_width_m"], palm_width(self.hands[side]["baseline"].skin_arrays), places=12
            )
            for name, row in measurements["bones"].items():
                extent = pure_bone_extents(hand.skin_arrays, name)
                self.assertLessEqual(
                    abs(extent[0] / row["target_width_m"] - 1.0), 0.01,
                    f"{side} {name} width {extent[0]} vs {row['target_width_m']}",
                )
                self.assertLessEqual(
                    abs(extent[1] / row["target_depth_m"] - 1.0), 0.01,
                    f"{side} {name} depth {extent[1]} vs {row['target_depth_m']}",
                )
                self.assertLessEqual(
                    abs(extent[2] / row["base_extent_m"][2] - 1.0), 1e-3,
                    f"{side} {name} length changed",
                )
                self.assertLessEqual(
                    abs(extent[1] / extent[0] - measurements["depth_over_width"]), 0.01,
                    f"{side} {name} depth/width is not oval",
                )

    def test_proximal_ratios_match_profile(self):
        spec = FINGER_PROFILES["anthro_v1"]["proximal_width_over_palm"]
        for side in ("left", "right"):
            hand = self.hands[side]["anthro"]
            palm = hand.profile_measurements["palm_width_m"]
            for digit in (1, 2, 3, 4, 5):
                extent = pure_bone_extents(hand.skin_arrays, f"link_{digit}_1")
                self.assertLessEqual(abs(extent[0] / palm - spec[digit]), 0.01)
            for digit in (2, 3, 4, 5):
                for segment, factor in ((2, 0.92), (3, 0.85)):
                    extent = pure_bone_extents(hand.skin_arrays, f"link_{digit}_{segment}")
                    proximal = pure_bone_extents(hand.skin_arrays, f"link_{digit}_1")
                    self.assertLessEqual(abs(extent[0] / proximal[0] - factor), 0.01)
            thumb_distal = pure_bone_extents(hand.skin_arrays, "link_1_2")
            thumb_proximal = pure_bone_extents(hand.skin_arrays, "link_1_1")
            self.assertLessEqual(abs(thumb_distal[0] / thumb_proximal[0] - 0.90), 0.01)

    def test_palm_metacarpal_thenar_unchanged(self):
        unscaled = ["link_1_0", "link_2_0", "link_3_0", "link_4_0", "link_5_0"]
        for side in ("left", "right"):
            baseline = self.hands[side]["baseline"]
            anthro = self.hands[side]["anthro"]
            self.assertAlmostEqual(
                palm_width(baseline.skin_arrays), anthro.profile_measurements["palm_width_m"], places=12
            )
            # Blended transition vertices may move; nearly pure palm-owned vertices must stay within 20 micrometres.
            raw = baseline.skin_arrays
            names = [str(n) for n in raw["bone_names"]]
            w = np.asarray(raw["weights"])
            ids = np.asarray(raw["bone_indices"])
            owner = ids[np.arange(len(ids)), w.argmax(axis=1)]
            mask = np.isin(owner, [names.index(n) for n in unscaled]) & (w.max(axis=1) > 0.999)
            self.assertGreater(mask.sum(), 0)
            np.testing.assert_allclose(raw["vertices"][mask], anthro.skin_arrays["vertices"][mask], rtol=0, atol=2e-5)
            self.assertLess(abs(palm_width(anthro.skin_arrays)-palm_width(raw)), 0.0003)

    def test_mass_and_inertia_unchanged(self):
        for side in ("left", "right"):
            baseline = self.hands[side]["baseline"]
            anthro = self.hands[side]["anthro"]
            self.assertEqual(baseline.body_names_all, anthro.body_names_all)
            self.assertTrue(
                np.allclose(
                    baseline.model.body_mass.numpy(), anthro.model.body_mass.numpy(),
                    rtol=0.0, atol=1e-12,
                )
            )
            self.assertTrue(
                np.allclose(
                    baseline.model.body_inertia.numpy(), anthro.model.body_inertia.numpy(),
                    rtol=0.0, atol=1e-12,
                )
            )
            self.assertAlmostEqual(
                baseline.lumped_skin_mass_kg, anthro.lumped_skin_mass_kg, places=12
            )

    def test_collision_flags_and_exclusions_unchanged(self):
        for side in ("left", "right"):
            baseline = self.hands[side]["baseline"]
            anthro = self.hands[side]["anthro"]
            base_cfg = baseline.collision_configuration()
            anthro_cfg = anthro.collision_configuration()
            self.assertTrue(base_cfg["collide_shapes_enabled"])
            self.assertTrue(anthro_cfg["collide_shapes_enabled"])
            self.assertTrue(base_cfg["only_internal_palm_pairs_excluded"])
            self.assertTrue(anthro_cfg["only_internal_palm_pairs_excluded"])
            self.assertEqual(
                base_cfg["internal_skin_filter_pairs"], anthro_cfg["internal_skin_filter_pairs"]
            )
            self.assertEqual(base_cfg["skin_shape_count"], anthro_cfg["skin_shape_count"])
            self.assertEqual(base_cfg["model_contact_gap_m"], anthro_cfg["model_contact_gap_m"])
            self.assertEqual(
                base_cfg["mujoco_exported_geom_gap_m"],
                anthro_cfg["mujoco_exported_geom_gap_m"],
            )
            self.assertTrue(
                np.array_equal(
                    baseline.model.shape_flags.numpy()[baseline.skin_shapes],
                    anthro.model.shape_flags.numpy()[anthro.skin_shapes],
                )
            )

    def test_visual_and_collision_share_the_scaled_surface(self):
        for side in ("left", "right"):
            hand = self.hands[side]["anthro"]
            self.assertTrue(
                np.array_equal(hand.skin_arrays["vertices"], hand.skin_rest_vertices)
            )
            hand.reset()
            hand.advance(0.05)
            visual, _ = hand.visual_skin().update(hand.state.body_q)
            # Compare in the same deformed world frame, not against asset rest coordinates.
            from scipy.spatial.transform import Rotation
            skin = hand.skin_arrays
            bq = hand.state.body_q.numpy()
            names = [str(n).rsplit("/",1)[-1] for n in hand.body_names_all]
            rest_names = [str(n) for n in skin["bone_names"]]
            rest = np.asarray(skin["rest_body_q"])
            ids = np.asarray(skin["bone_indices"])
            weights = np.asarray(skin["weights"])
            expected = np.zeros_like(hand.skin_rest_vertices)
            for k in range(ids.shape[1]):
                bi=ids[:,k]
                cur=bq[[names.index(rest_names[int(i)]) for i in bi]]
                local=Rotation.from_quat(rest[bi,3:]).inv().apply(hand.skin_rest_vertices-rest[bi,:3])
                expected += weights[:,k,None]*(Rotation.from_quat(cur[:,3:]).apply(local)+cur[:,:3])
            np.testing.assert_allclose(visual, expected, rtol=0, atol=2e-7)

    def test_profile_factors_are_geometry_only(self):
        # The factor is derived from the untouched raw skin; the target widths
        # are therefore independent of the scaling order and identical on both
        # hands (the hands are mirror images with identical palm width).
        left = profile_factors(self.hands["left"]["baseline"].skin_arrays, "anthro_v1")
        right = profile_factors(self.hands["right"]["baseline"].skin_arrays, "anthro_v1")
        self.assertAlmostEqual(left["palm_width_m"], right["palm_width_m"], places=12)
        for name in left["bones"]:
            self.assertAlmostEqual(
                left["bones"][name]["radial_x_factor"],
                right["bones"][name]["radial_x_factor"],
                delta=2e-7,
            )
            self.assertAlmostEqual(
                left["bones"][name]["radial_y_factor"],
                right["bones"][name]["radial_y_factor"],
                delta=2e-7,
            )


if __name__ == "__main__":
    unittest.main()
