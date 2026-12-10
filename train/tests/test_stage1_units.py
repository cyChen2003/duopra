"""CPU tests for the Stage-1 sampler, LR schedule and capture compaction."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duopra import stage1  # noqa: E402
from duopra.data import capture as capture_mod  # noqa: E402


def synthetic_pool(size: int, seed: int = 0) -> list[dict]:
    import random

    rng = random.Random(seed)
    roles = ["existing", "retention"]
    languages = ["zh", "en"]
    difficulties = ["easy", "medium", "hard"]
    decisions = ["call", "clarify", "stop", "discover"]
    pool = []
    for index in range(size):
        pool.append(
            {
                "id": f"s{index:06d}",
                "language": languages[index % 2],
                "source_role": roles[index % 5 == 0],
                "difficulty": difficulties[index % 3],
                "decision": decisions[index % 4],
                "scenario": decisions[index % 4],
                "units": 10 + index % 7,
                "raw_tokens": 100 + index % 50,
            }
        )
    return pool


class SamplerTest(unittest.TestCase):
    def test_order_is_deterministic_and_lossless(self):
        pool = synthetic_pool(500)
        first = stage1.proportional_order(pool, seed=641, epoch=0)
        second = stage1.proportional_order(pool, seed=641, epoch=0)
        self.assertEqual([row["id"] for row in first], [row["id"] for row in second])
        self.assertEqual(len({row["id"] for row in first}), len(pool))
        self.assertEqual({row["id"] for row in first}, {row["id"] for row in pool})

    def test_training_quota_and_odd_validation_size(self):
        from scripts.make_sample_data import select_sessions

        rows = [
            dict(
                id=f"{lang}-{role}-{i}", split="train", language=lang, source_role=role
            )
            for lang in ("zh", "en")
            for role in ("existing", "retention")
            for i in range(20)
        ]
        rows += [dict(id=f"v{i}", split="valid", language="en") for i in range(5)]
        picked = select_sessions(rows, 20, 5)
        train = [r for r in picked if r["split"] == "train"]
        self.assertEqual(len(picked), 25)
        self.assertEqual(sum(r["source_role"] == "existing" for r in train), 12)
        self.assertEqual(sum(r["language"] == "zh" for r in train), 14)
        with self.assertRaises(ValueError):
            select_sessions(rows, 200, 5)

    def test_epoch_changes_the_order(self):
        pool = synthetic_pool(200)
        first = [
            row["id"] for row in stage1.proportional_order(pool, seed=641, epoch=0)
        ]
        second = [
            row["id"] for row in stage1.proportional_order(pool, seed=641, epoch=1)
        ]
        self.assertNotEqual(first, second)

    def test_first_400_batches_consume_12800_sessions(self):
        pool = synthetic_pool(18000)
        batches = stage1.global_batches(pool, seed=641, epoch=0, batch_sessions=32)
        consumed = 0
        for index, batch in enumerate(batches):
            if index == 400:
                break
            self.assertEqual(len(batch), 32)
            consumed += len(batch)
        self.assertEqual(consumed, 12800)

    def test_global_batches_have_no_duplicates(self):
        pool = synthetic_pool(100)
        for batch in stage1.global_batches(pool, seed=641, epoch=0, batch_sessions=32):
            self.assertEqual(len({row["id"] for row in batch}), len(batch))


class ScheduleTest(unittest.TestCase):
    def test_warmup_and_cosine(self):
        total, peak, minimum, warmup = 400, 2e-6, 2e-7, 0.05
        self.assertAlmostEqual(
            stage1.learning_rate(1, total, peak, minimum, warmup),
            peak * 1 / 20,
            places=12,
        )
        self.assertAlmostEqual(
            stage1.learning_rate(20, total, peak, minimum, warmup), peak, places=12
        )
        self.assertAlmostEqual(
            stage1.learning_rate(total, total, peak, minimum, warmup),
            minimum,
            places=12,
        )
        middle = stage1.learning_rate(210, total, peak, minimum, warmup)
        self.assertLess(middle, peak)
        self.assertGreater(middle, minimum)

    def test_out_of_range_update_is_rejected(self):
        with self.assertRaises(ValueError):
            stage1.learning_rate(0, 10, 1.0, 0.1, 0.05)


class ProjectorSamplingTest(unittest.TestCase):
    def test_two_updates_keep_sampling_after_checkpoint(self):
        import json
        import tempfile
        from unittest.mock import patch

        from duopra import config, stage3

        rows = [
            dict(
                split="train",
                source_group=f"{lang}-{long}",
                language=lang,
                long_form=long,
                positions=1,
            )
            for lang in ("en", "zh")
            for long in (False, True)
        ]
        rows.append(dict(split="valid", source_group="held-out"))
        with tempfile.TemporaryDirectory() as root:
            cfg = config.load(
                overrides={
                    "runtime": {"device_string": "cpu", "visible_devices_env": []},
                    "stage3": {
                        "projector_dims": [4, 3, 2],
                        "batch_tokens": 4,
                        "output": root,
                        "features": root,
                    },
                }
            )
            (Path(root) / "index.json").write_text(
                json.dumps(
                    {
                        "schema": stage3.FEATURE_SCHEMA,
                        "source": "2b",
                        "sessions": rows,
                    }
                )
            )
            model = stage3.SemanticProjector(4, 3, 2)
            hidden, targets = torch.eye(4), torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 2)
            with patch.object(stage3, "build_projector", return_value=model), patch.object(
                stage3, "load_features", return_value=(hidden, targets)
            ):
                result = stage3.train(cfg, max_steps=2, resume=False)
            checkpoint = torch.load(Path(root) / "checkpoint.pt", weights_only=True)
            self.assertEqual(result["step"], 2)
            self.assertEqual(checkpoint["step"], 2)
            self.assertEqual(checkpoint["projector"].keys(), model.state_dict().keys())

    def test_feature_schema_is_validated(self):
        import json
        import tempfile

        from duopra import stage3

        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "index.json").write_text(
                json.dumps({"schema": "unsupported", "source": "2b", "sessions": []})
            )
            with self.assertRaisesRegex(ValueError, "unsupported Stage-3 feature schema"):
                stage3.read_feature_index(root)

    def test_mass_not_session_count(self):
        from duopra.stage3 import token_weights

        rows = [
            dict(language=lang, long_form=long, positions=n)
            for lang, long, n in [
                ("zh", True, 2),
                ("en", True, 1),
                ("zh", False, 3),
                ("en", False, 6),
            ]
        ]
        w = token_weights(rows, dict(chinese_token_share=0.525, long_token_share=0.45))
        self.assertAlmostEqual(float(w[:3].sum()), 0.45)
        self.assertAlmostEqual(float(w[:2].sum() + w[3:6].sum()), 0.525)


class CompactTest(unittest.TestCase):
    def test_only_effective_targets_are_kept(self):
        rows = [
            {
                "embeds": torch.ones(2, 4),
                "target_token": None,
                "target_mask": False,
                "kind": "input",
            },
            {
                "embeds": torch.ones(1, 4),
                "target_token": 5,
                "target_mask": True,
                "kind": "public_text",
            },
            {
                "embeds": torch.ones(1, 4),
                "target_token": 6,
                "target_mask": False,
                "kind": "public_text",
            },
            {
                "embeds": torch.ones(1, 4),
                "target_token": 7,
                "target_mask": True,
                "kind": "native_control",
            },
        ]
        packed = capture_mod.compact(rows, metadata={"id": "x"})
        self.assertEqual(tuple(packed["embeds"].shape), (5, 4))
        self.assertEqual(packed["targets"].tolist(), [5, 7])
        self.assertEqual(packed["positions"].tolist(), [1, 3])
        self.assertEqual(packed["kinds"], ["public_text", "native_control"])

    def test_empty_targets_are_rejected(self):
        rows = [
            {
                "embeds": torch.ones(1, 4),
                "target_token": None,
                "target_mask": False,
                "kind": "input",
            }
        ]
        with self.assertRaises(ValueError):
            capture_mod.compact(rows)


class OffloadOptimizerTest(unittest.TestCase):
    def test_matches_torch_adamw(self):
        torch.manual_seed(0)
        parameter = torch.nn.Parameter(torch.randn(6))
        reference = torch.nn.Parameter(parameter.detach().clone())
        optimizer = stage1.AdamWOffload(
            [("w", parameter)], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        torch_optimizer = torch.optim.AdamW(
            [reference], lr=1.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        for step in range(3):
            grad = torch.randn(6)
            parameter.grad = grad.clone()
            reference.grad = grad.clone()
            optimizer.step(1.0)
            torch_optimizer.step()
        self.assertTrue(
            torch.allclose(parameter.detach(), reference.detach(), atol=1e-6)
        )


if __name__ == "__main__":
    unittest.main()
