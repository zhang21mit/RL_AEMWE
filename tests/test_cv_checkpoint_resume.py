"""Checkpoint regression using tiny synthetic data and the real CPU training loop.

Run: python -m unittest discover -s tests -p test_cv_checkpoint_resume.py
No experimental files are loaded or changed.
"""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import train_IV_CV as cv


class DeliberateInterruption(Exception):
    pass


def synthetic_trajectory(name, device, fitted_params, **kwargs):
    offset = int(name[-1]) * .02
    return {
        "t": torch.arange(8, dtype=torch.float32, device=device),
        "I": torch.tensor([0., .0001, .001, .01, .02, .01, .001, 0.], device=device),
        "V": torch.linspace(.7 + offset, 1.3 + offset, 8, device=device),
        "V0": torch.tensor([1.4, .2, .03, .4], device=device),
        "segment_index": torch.arange(8, device=device, dtype=torch.long),
        "corr_x": torch.linspace(-.3 + offset, .8 + offset, 72, device=device).reshape(8, 9),
        "t_relative_raw": torch.linspace(0., 2., 8, device=device),
        "info": {},
    }


def identical(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


class CVCheckpointResumeTests(unittest.TestCase):
    def test_interrupted_training_matches_uninterrupted(self):
        real_open, real_replace = open, os.replace

        def open_without_experimental_parameters(path, *args, **kwargs):
            if str(path).replace("\\", "/").endswith("Data/Benchmark/fitted_parameters.json"):
                return io.StringIO("{}")
            return real_open(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cv, "load_traj", side_effect=synthetic_trajectory))
            stack.enter_context(mock.patch("builtins.open", side_effect=open_without_experimental_parameters))
            stack.enter_context(mock.patch.object(cv, "save_test_voltage_overlay", return_value=None))
            stack.enter_context(mock.patch.object(cv, "save_test_voltage_txt", return_value=None))
            stack.enter_context(mock.patch.object(torch.backends.mps, "is_available", return_value=False))
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=False))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            settings = dict(
                trajectory_names=[f"synthetic{i}" for i in range(5)],
                fixed_test_name="synthetic4", output_dir=directory,
                device="cpu", epochs=5, seed=42, checkpoint_every=1,
                hidden_size=8, num_hidden_layers=1, corr_hidden_size=8, corr_num_hidden_layers=1,
                gate_exp_hidden_size=4, gate_exp_num_layers=1, gate_shared_layers=1,
                optimizer_name="adamw", lr=.001, traj_batch_size=2, dropout_p=.1,
                scheduler_name="cosine", cosine_t_max=5000, cosine_warm_up=50,
                disable_vcorr=True, low_current_gate=True, gate_inference_only=True,
                gate_aux_loss_weight=.5, corr_zero_last_layer=True, init_method="xavier_tanh",
                early_stopping_patience=0,
            )
            cv.run_leave_one_out_cv(**settings, run_name="baseline")
            saves = 0

            def interrupt_after_second_checkpoint(src, dst):
                nonlocal saves
                real_replace(src, dst)
                if str(dst).endswith("_checkpoint.pt"):
                    saves += 1
                    if saves == 2:
                        raise DeliberateInterruption()

            with mock.patch.object(os, "replace", side_effect=interrupt_after_second_checkpoint):
                with self.assertRaises(DeliberateInterruption):
                    cv.run_leave_one_out_cv(**settings, run_name="resumed")
            online = Path(directory) / "resumed/resumed_loss_online.txt"
            with online.open("a") as handle:
                handle.write("5,synthetic4,3,999,999\n")
            cv.run_leave_one_out_cv(**settings, run_name="resumed", auto_resume=True)
            checkpoints = [torch.load(Path(directory) / name / f"{name}_checkpoint.pt",
                                      map_location="cpu", weights_only=False)
                           for name in ("baseline", "resumed")]
            for key in ("train_loss_mat", "test_loss_mat", "fold_state", "rng_state"):
                self.assertTrue(identical(checkpoints[0][key], checkpoints[1][key]), key)
            self.assertEqual(online.read_text(),
                             (Path(directory) / "baseline/baseline_loss_online.txt").read_text())
            self.assertEqual(checkpoints[1]["resume_epoch_done"], 5)
            before_rejected_resume = online.read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume training settings differ: epochs"):
                cv.run_leave_one_out_cv(**dict(settings, epochs=6), run_name="resumed", auto_resume=True)
            self.assertEqual(online.read_bytes(), before_rejected_resume)


if __name__ == "__main__":
    unittest.main()
