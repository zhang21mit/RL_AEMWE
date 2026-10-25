"""Regression coverage for disabling only the transient voltage correction.

Run with ``python -m unittest discover -s tests -p test_voltage_ablation.py``.
The fixtures use the real networks, small CPU tensors, and no training data.
"""

import importlib.util
import itertools
from pathlib import Path
import unittest
from unittest import mock

import torch
import torch.nn.functional as F


_SPEC = importlib.util.spec_from_file_location(
    "train_iv_ablation_under_test", Path(__file__).resolve().parents[1] / "train_IV.py"
)
train_iv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train_iv)


class VoltageAblationTests(unittest.TestCase):
    def make_fixture(self, *, gated=True, shared_layers=1):
        # Include low current, the gate midpoint, and positive/negative high current.
        current = torch.tensor([0.0, 0.0001, 0.0005, 0.01, -0.1], dtype=torch.float64)
        data = {
            "t": torch.tensor([0.0, 1.0, 3.0, 6.0, 10.0], dtype=torch.float64),
            "I": current,
            "V0": torch.tensor([1.4, 0.2, 0.03, 0.4], dtype=torch.float64),
            "corr_x": torch.linspace(-0.3, 0.8, 45, dtype=torch.float64).reshape(5, 9),
            "t_relative_raw": torch.tensor([0.2, 0.8, 0.5, 1.2, 2.0], dtype=torch.float64),
            "V": torch.tensor([0.9, 0.8, 1.1, 1.6, 1.3], dtype=torch.float64),
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            kinetics = train_iv.CurrentToKineticsNN(
                hidden_size=8, num_hidden_layers=2
            ).double()
            correction = train_iv.VoltageCorrectionNN(
                hidden_size=8,
                num_hidden_layers=2,
                split_embed=True,
                residual_gating=True,
                low_current_gate=gated,
                gate_shared_layers=shared_layers,
                gate_exp_hidden_size=4,
                gate_exp_num_layers=1,
            ).double()
        return data, kinetics, correction

    @staticmethod
    def predict(data, kinetics, correction, scale):
        return train_iv.predict(
            data["t"], data["I"], data["V0"], data["corr_x"],
            data["t_relative_raw"], kinetics, correction, corr_scale=scale,
        )

    @staticmethod
    def expected_components(data, kinetics, correction):
        # An independent expression for the existing physical base and decay law.
        current, params = data["I"], data["V0"]
        kinetics_output = kinetics(current)
        dt = torch.diff(data["t"])
        di = torch.diff(current)
        mean_rates = (kinetics_output[1:, 1:] + kinetics_output[:-1, 1:]) / 2
        increments = (
            mean_rates[:, 0] * dt
            + mean_rates[:, 1] * di.abs()
            + mean_rates[:, 2] * di.square() / dt
        ) / (3600 * 24 * 30)
        elapsed = torch.cat((current.new_zeros(1), increments.cumsum(0)))
        base = (
            params[0] + params[1] * current
            + params[2] * torch.log(current + params[3].abs() + 0.01)
            + kinetics_output[:, 0] * elapsed
        )
        outputs = correction(data["corr_x"])
        if not correction.low_current_gate:
            return base, outputs, None, None
        transient, raw_decay = outputs
        amplitude, decay_time, beta = F.softplus(raw_decay).unbind(1)
        decay = amplitude * torch.exp(-(data["t_relative_raw"] / decay_time) ** beta)
        gate = torch.sigmoid(
            (current.abs() * 4.0 - correction.gate_threshold)
            / correction.get_temperature()
        )
        return base, transient, decay, gate

    def assert_low_branch_has_gradients(self, correction):
        branches = (
            [correction.exp_head] if correction.exp_head is not None
            else [correction.exp_branch, correction.exp_out]
        )
        for branch in branches:
            for name, param in branch.named_parameters():
                with self.subTest(low_current_parameter=name):
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.abs().sum().item(), 1e-12)

    def assert_transient_head_has_no_gradient(self, correction):
        for head in (correction.out_head, correction.gate_head):
            for param in head.parameters():
                self.assertTrue(param.grad is None or torch.count_nonzero(param.grad) == 0)

    def test_zero_scale_keeps_decay_and_removes_transient_prediction(self):
        for shared_layers in (0, 1, 2):
            with self.subTest(shared_layers=shared_layers):
                data, kinetics, correction = self.make_fixture(shared_layers=shared_layers)
                base, transient, decay, gate = self.expected_components(data, kinetics, correction)
                actual = self.predict(data, kinetics, correction, 0.0)
                expected = gate * base + (1 - gate) * decay
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                self.assertGreater((actual[:2] - base[:2]).abs().min().item(), 0.1)
                torch.testing.assert_close(actual[3:], base[3:], rtol=0, atol=0)
                self.assertGreater(transient[3:].abs().min().item(), 1e-4)

                # A large change to the transient head must have no effect at scale zero.
                with torch.no_grad():
                    correction.out_head.weight.add_(10.0)
                    correction.out_head.bias.add_(10.0)
                torch.testing.assert_close(
                    self.predict(data, kinetics, correction, 0.0), actual, rtol=0, atol=0
                )
                decay_head = correction.exp_head or correction.exp_out
                with torch.no_grad():
                    decay_head.bias[0].add_(0.5)
                changed = self.predict(data, kinetics, correction, 0.0)
                self.assertGreater((changed[:2] - actual[:2]).abs().min().item(), 1e-3)
                torch.testing.assert_close(changed[3:], actual[3:], rtol=0, atol=0)

    def test_original_inference_only_auxiliary_loss_trains_decay_at_zero_scale(self):
        for shared_layers in (0, 1, 2):
            with self.subTest(shared_layers=shared_layers):
                data, kinetics, correction = self.make_fixture(shared_layers=shared_layers)
                base, _, decay, _ = self.expected_components(data, kinetics, correction)
                low_mask = data["I"].abs() * 4.0 < train_iv.LOW_CURRENT_ABS_THRESHOLD
                expected_mse = (data["V"] - base).square().mean()
                expected_aux = (data["V"][low_mask] - decay[low_mask]).square().mean()
                loss, mse, smooth, regularizer = train_iv.loss_function(
                    [data], kinetics, correction, None, corr_scale=0.0,
                    gate_inference_only=True, gate_aux_loss_weight=0.5,
                )
                torch.testing.assert_close(mse, expected_mse)
                torch.testing.assert_close(loss, expected_mse + 0.5 * expected_aux)
                self.assertGreater((loss - mse).item(), 1e-3)
                self.assertEqual(smooth.item(), 0.0)
                self.assertEqual(regularizer.item(), 0.0)
                loss.backward()
                self.assert_low_branch_has_gradients(correction)
                self.assert_transient_head_has_no_gradient(correction)

    def test_training_gate_uses_actual_prediction_mse_at_zero_scale(self):
        data, kinetics, correction = self.make_fixture()
        prediction = self.predict(data, kinetics, correction, 0.0)
        base, _, decay, gate = self.expected_components(data, kinetics, correction)
        expected_prediction = gate * base + (1 - gate) * decay
        torch.testing.assert_close(prediction, expected_prediction)
        loss, mse, _, regularizer = train_iv.loss_function(
            [data], kinetics, correction, None, corr_scale=0.0,
            gate_inference_only=False, gate_aux_loss_weight=0.0,
        )
        expected_mse = (data["V"] - prediction).square().mean()
        torch.testing.assert_close(mse, expected_mse)
        torch.testing.assert_close(loss, expected_mse)
        self.assertEqual(regularizer.item(), 0.0)
        loss.backward()
        self.assert_low_branch_has_gradients(correction)
        self.assert_transient_head_has_no_gradient(correction)

    def test_zero_scale_without_gate_skips_correction_and_keeps_base(self):
        data, kinetics, correction = self.make_fixture(gated=False)
        base, _, _, _ = self.expected_components(data, kinetics, correction)
        with mock.patch.object(correction, "forward", side_effect=AssertionError("unused branch")):
            prediction = self.predict(data, kinetics, correction, 0.0)
            loss, mse, _, regularizer = train_iv.loss_function(
                [data], kinetics, correction, None, corr_scale=0.0,
                gate_inference_only=True, gate_aux_loss_weight=0.5,
            )
        torch.testing.assert_close(prediction, base)
        torch.testing.assert_close(mse, (data["V"] - base).square().mean())
        torch.testing.assert_close(loss, mse)
        self.assertEqual(regularizer.item(), 0.0)
        loss.backward()
        self.assertTrue(all(param.grad is None for param in correction.parameters()))

    def test_unit_scale_preserves_predictions_and_both_loss_modes(self):
        for gated, shared_layers in ((False, 0), (True, 0), (True, 1), (True, 2)):
            with self.subTest(gated=gated, shared_layers=shared_layers):
                data, kinetics, correction = self.make_fixture(
                    gated=gated, shared_layers=shared_layers
                )
                base, transient, decay, gate = self.expected_components(data, kinetics, correction)
                main = base + transient
                expected_prediction = gate * main + (1 - gate) * decay if gated else main
                torch.testing.assert_close(
                    self.predict(data, kinetics, correction, 1.0), expected_prediction,
                    rtol=1e-12, atol=1e-12,
                )
                for inference_only in (False, True):
                    loss, mse, _, regularizer = train_iv.loss_function(
                        [data], kinetics, correction, None, corr_scale=1.0,
                        gate_inference_only=inference_only, gate_aux_loss_weight=0.5,
                    )
                    training_prediction = main if inference_only else expected_prediction
                    expected_mse = (data["V"] - training_prediction).square().mean()
                    expected_loss = expected_mse
                    if gated:
                        low_mask = data["I"].abs() * 4.0 < train_iv.LOW_CURRENT_ABS_THRESHOLD
                        expected_loss = expected_loss + 0.5 * (
                            data["V"][low_mask] - decay[low_mask]
                        ).square().mean()
                    torch.testing.assert_close(mse, expected_mse)
                    torch.testing.assert_close(loss, expected_loss)
                    torch.testing.assert_close(regularizer, transient.square().mean())


class DecayStabilityTests(unittest.TestCase):
    def check_float32_decay(self, device):
        # Zero time is present in real trajectories. On MPS, a scalar clamp floor
        # can reuse the earlier min=0 graph and let log(0) poison beta gradients.
        rows = list(itertools.product(
            [0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 10.0, 1e3, 1e5, 1e8],
            [-30.0, -10.0, -2.0, 0.0, 2.0, 10.0],
            [-20.0, -10.0, -2.0, 0.0, 2.0, 10.0, 20.0],
        ))
        inputs = torch.tensor(rows, dtype=torch.float32)
        raw = torch.stack((torch.zeros_like(inputs[:, 0]), inputs[:, 1], inputs[:, 2]), 1)
        raw = raw.to(device).requires_grad_()
        voltage = train_iv.low_current_decay_voltage(inputs[:, 0].to(device), raw)
        self.assertTrue(torch.isfinite(voltage).all())
        voltage.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all(), "Decay gradients must remain finite at t=0.")

        # CPU float64 is an independent reference for backend rounding only.
        reference_raw = raw.detach().cpu().double().requires_grad_()
        amplitude = F.softplus(reference_raw[:, 0]).clamp(max=5.0)
        decay_time = F.softplus(reference_raw[:, 1]).clamp(min=1e-6, max=1e4)
        beta = F.softplus(reference_raw[:, 2]).clamp(min=1e-6, max=10.0)
        scaled = (inputs[:, 0].double() / decay_time).clamp(min=1e-12)
        log_power = (beta * scaled.log()).clamp(min=-80.0, max=80.0)
        reference = amplitude * (-log_power.exp()).exp()
        reference.sum().backward()
        torch.testing.assert_close(
            voltage.detach().cpu().double(), reference.detach(), rtol=5e-4, atol=5e-5,
        )
        torch.testing.assert_close(
            raw.grad.cpu().double(), reference_raw.grad, rtol=5e-4, atol=5e-5,
        )
        zero_time = inputs[:, 0] == 0
        self.assertGreater(raw.grad.cpu()[zero_time, 2].abs().sum().item(), 1e-3)

    def test_zero_time_and_extreme_decay_gradients_float32_cpu(self):
        self.check_float32_decay("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_zero_time_and_extreme_decay_gradients_float32_mps(self):
        self.check_float32_decay("mps")


if __name__ == "__main__":
    unittest.main()
