import unittest
from unittest.mock import patch

from src.diffraction.registration import Registration, UnverifiedFit, recover
from src.diffraction.spots import SHELLS, UnsupportedSpecimen


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.bank = {name: name for name in SHELLS}

    def test_pass_through(self):
        fit = Registration("au", 4.078, 4, 0.9, 0, 0)
        with patch("src.diffraction.registration.joint", return_value=fit):
            self.assertIs(recover(None, {}, 1), fit)

    def test_invalid_input_is_not_retried(self):
        with patch(
            "src.diffraction.registration.joint",
            side_effect=ValueError("Invalid reference"),
        ):
            with self.assertRaisesRegex(ValueError, "Invalid reference"):
                recover(None, {}, 1)

    def retry(self, scores, reason):
        def fit(image, name, scale, nominal):
            if name not in scores:
                raise UnverifiedFit("bad fit")
            return nominal, 0, scores[name], 0, 0

        with patch("src.diffraction.registration.joint", side_effect=reason), patch(
            "src.diffraction.registration.register", side_effect=fit
        ):
            return recover(None, self.bank, 1)

    def test_best_phase_and_trace(self):
        for error in (UnsupportedSpecimen, UnverifiedFit):
            fit = self.retry({"au": 0.89, "si": 0.98}, error("initial rejection"))
            self.assertEqual(fit.specimen, "si")
            self.assertEqual(fit.recovery_reason, "initial rejection")

    def test_weak_empty_or_ambiguous(self):
        for scores, message in [
            ({}, "No reliable"),
            ({"sto": 0.94}, "No reliable"),
            ({"sto": 0.97, "si": 0.99}, "Ambiguous"),
        ]:
            with self.assertRaisesRegex(UnverifiedFit, message):
                self.retry(scores, UnsupportedSpecimen("unsupported"))
