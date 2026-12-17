from dataclasses import replace
from pathlib import Path
from unittest import TestCase
import numpy as np

from src.diffraction.registration import Registration
from src.pipelines.uncertainty import counts, lens_errors, pattern_errors
from src.web.server import describe, saved_estimates


class ToyLens:
    def propagate(self, v):
        # Four independently varying pixels and a fixed reference.
        return None, np.tile(np.sqrt(np.exp(np.r_[v / 100, 0])), (100, 1))


class Uncertainty(TestCase):
    def test_counting_scale_and_angle_period(self):
        def evaluate(dose, angle):
            return lens_errors(ToyLens(), (-50, 20, angle), 15, dose, (0, 0), 0)

        self.assertIsNone(evaluate("0.5", 42)["axis_se_deg"])
        low = evaluate("50", 42)
        self.assertIsNotNone(low["axis_se_deg"])
        high = evaluate("200", 222)
        for key in ["df_se_nm", "ast_se_nm", "axis_se_deg"]:
            self.assertAlmostEqual(low[key], 2 * high[key], places=6)

    def test_unresolved_axis(self):
        u = lens_errors(ToyLens(), (-50, 0, 45), 15, "200", (0, 0), 0)
        self.assertIsNone(u["axis_se_deg"])
        self.assertIsNone(u["ast_se_nm"])
        self.assertGreater(u["df_se_nm"], 0)

    def test_unavailable(self):
        for dose, correction, mode, t, why in [
            ("noise-free", (0, 0), 0, 15, "noise-free"),
            ("50", (0, 1), 0, 15, "adjusted"),
            ("50", (0, 0), 2, 15, "adjusted"),
            ("50", (0, 0), 0, 25, "boundary"),
        ]:
            self.assertEqual(
                lens_errors(None, (-50, 10, 20), t, dose, correction, mode),
                {"status": why},
            )
        for d in ("nan", "0", "-1", ""):
            with self.assertRaises(ValueError):
                counts(d)

    def test_condition_on_material_and_report_rejections(self):
        fit = Registration("au", 4.0, 0, 1, 0, 0)
        trials = iter([fit, replace(fit, cell=4.02), replace(fit, specimen="si"), None])

        def refit(_):
            trial = next(trials)
            if trial is None:
                raise ValueError("unverified")
            return trial

        u = pattern_errors("example", "50", np.ones((4, 4)), fit, refit, 4)
        self.assertEqual((u["same"], u["rejected"], u["repeats"]), (2, 1, 4))
        self.assertAlmostEqual(u["cell_sd_A"], 0.02 / np.sqrt(2))
        self.assertEqual(u["reasons"], {"unverified": 1})

    def test_no_accepted_repeats(self):
        def reject(_):
            raise ValueError("no fit")

        fit = Registration("au", 4.0, 0, 1, 0, 0)
        u = pattern_errors("example", "50", np.ones((4, 4)), fit, reject, 3)
        self.assertIsNone(u["cell_sd_A"])
        self.assertEqual(u["rejected"], 3)
        self.assertEqual(
            pattern_errors("example", "noise-free", None, fit, reject),
            {"status": "noise-free"},
        )

    def test_offline_snapshot(self):
        p = Path("validation/predictions.csv")
        missing = Path("absent.csv")
        data = describe(p, missing)
        saved_estimates(p, missing, data)
        states = [r["uncertainty"]["status"] for r in data["rows"]]
        self.assertEqual(
            [states.count(k) for k in ("lens", "pattern", "noise-free")], [45, 24, 23]
        )
        other = describe(p, missing)
        other["csv"] += " "
        saved_estimates(p, missing, other)
        self.assertIn("uncertaintyWarning", other)
        self.assertFalse(any("uncertainty" in row for row in other["rows"]))
