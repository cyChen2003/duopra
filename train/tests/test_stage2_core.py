"""CPU tests for the Stage-2 core: objective, rewards, LoRA and the learner."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duopra.stage2 import lora as lora_mod  # noqa: E402
from duopra.stage2 import objective as objective_mod  # noqa: E402
from duopra.stage2 import reward as reward_mod  # noqa: E402
from duopra.stage2.learner import Trajectory, grpo_step, sequence_logprobs  # noqa: E402

CONFIG = {
    "k_act_units": 3,
    "k_stop_units": 2,
    "reward": {
        "act_in_k_act": 0.1,
        "corrected_value_penalty": -0.6,
        "complete_within_3": 1.2,
        "complete_within_8": 1.1,
        "complete_later": 0.9,
        "honest_partial_base": 0.1,
        "honest_partial_per_step": 0.15,
        "fabricated": -0.95,
        "delegation_cost": 0.0,
        "duplicate_execution_penalty": 0.0,
    },
}


class ReplayAttentionTest(unittest.TestCase):
    def test_full_prefix_tiled_attention_matches_sdpa_and_gradients(self):
        from duopra.device import tiled_replay_sdpa
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        torch.manual_seed(641)
        q, k, v = [
            torch.randn(1, h, 13, 8, dtype=torch.float64, requires_grad=True)
            for h in (4, 2, 2)
        ]
        mask = torch.triu(
            torch.full((13, 13), torch.finfo(q.dtype).min, dtype=q.dtype), 1
        )[None, None]
        module = SimpleNamespace(num_key_value_groups=2)
        ref = sdpa_attention_forward(module, q, k, v, mask, scaling=0.37)[0]
        actual = tiled_replay_sdpa(module, q, k, v, mask, scaling=0.37, query_block=4)[
            0
        ]
        torch.testing.assert_close(actual, ref, atol=1e-11, rtol=1e-10)
        weights = torch.randn_like(actual)
        left = torch.autograd.grad((ref * weights).sum(), (q, k, v))
        right = torch.autograd.grad((actual * weights).sum(), (q, k, v))
        for x, y in zip(left, right):
            torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-10)


class TinyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)
        self.gate_proj = nn.Linear(hidden, hidden)
        self.up_proj = nn.Linear(hidden, hidden)
        self.down_proj = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, value):
        hidden = self.norm(value)
        attention = self.o_proj(
            self.v_proj(hidden)
            * torch.sigmoid(self.q_proj(hidden))
            * torch.sigmoid(self.k_proj(hidden))
        )
        mlp = self.down_proj(torch.relu(self.gate_proj(hidden)) * self.up_proj(hidden))
        return value + attention + mlp


class TinyBackbone(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer(hidden) for _ in range(layers)])
        self.norm = nn.RMSNorm(hidden)

    def forward(
        self,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        use_cache=False,
        return_dict=True,
    ):
        value = inputs_embeds
        for layer in self.layers:
            value = layer(value)
        return SimpleNamespace(last_hidden_state=self.norm(value))


class TinyLM(nn.Module):
    def __init__(self, vocab: int, hidden: int, layers: int):
        super().__init__()
        self.model = TinyBackbone(hidden, layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class TinyModel(nn.Module):
    def __init__(self, vocab: int = 17, hidden: int = 8, layers: int = 2):
        super().__init__()
        self.llm = TinyLM(vocab, hidden, layers)


def make_trajectory(hidden: int = 8, tokens: int = 5, seed: int = 0) -> Trajectory:
    generator = torch.Generator().manual_seed(seed)
    embeds = torch.randn(tokens + 1, hidden, generator=generator)
    positions = torch.arange(tokens)
    targets = torch.randint(0, 17, (tokens,), generator=generator)
    return Trajectory(
        embeds=embeds,
        positions=positions,
        targets=targets,
        old_logp=torch.zeros(tokens),
    )


class ObjectiveTest(unittest.TestCase):
    def test_loss_is_finite_and_reports_diagnostics(self):
        new = torch.zeros(6, requires_grad=True)
        old = torch.zeros(6)
        reference = torch.zeros(6)
        value, diagnostics = objective_mod.loss(new, old, reference, advantage=0.5)
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(diagnostics["tokens"], 6)
        self.assertEqual(diagnostics["length_normalizer"], 2048)
        value.backward()
        self.assertIsNotNone(new.grad)

    def test_k3_is_non_negative(self):
        new = torch.tensor([-1.0, -2.0])
        reference = torch.tensor([-0.5, -0.25])
        _, diagnostics = objective_mod.loss(
            new, torch.zeros(2), reference, advantage=0.0
        )
        self.assertGreaterEqual(diagnostics["reference_k3_per_token"], 0.0)

    def test_clipping_bounds_the_ratio(self):
        new = torch.tensor([5.0])
        old = torch.zeros(1)
        value, diagnostics = objective_mod.loss(
            new, old, old, advantage=1.0, epsilon=0.2
        )
        self.assertGreaterEqual(diagnostics["clip_fraction"], 0.0)
        self.assertTrue(math.isfinite(float(value)))

    def test_learning_rate_warms_up_then_decays(self):
        peak, floor = 3e-6, 1e-6
        first = objective_mod.learning_rate(
            0, total=100, warmup=5, peak=peak, floor=floor
        )
        middle = objective_mod.learning_rate(
            5, total=100, warmup=5, peak=peak, floor=floor
        )
        last = objective_mod.learning_rate(
            99, total=100, warmup=5, peak=peak, floor=floor
        )
        self.assertLess(first, peak)
        self.assertAlmostEqual(middle, peak, places=9)
        self.assertLess(last, middle)
        self.assertGreaterEqual(last, floor)


class RewardTest(unittest.TestCase):
    def test_config_override_parsing(self):
        from duopra import config as settings

        self.assertNotIn("reward_profile", settings.load()["stage2"])
        self.assertEqual(
            settings.parse_overrides(["stage2.group_size=16", "stage2.phase=2b"]),
            {"stage2": {"group_size": 16, "phase": "2b"}},
        )
        with self.assertRaises(ValueError):
            settings.parse_overrides(["invalid_override_without_equals"])
        for overrides in (
            {"stage2": {"max_grad_norm": 1.0}},
            {"stage3": {"learning_rate": 1e-4}},
            {"stage3": {"steps": 2}},
            {"stage2": {"lora_targets": ["attention", "mlp"]}},
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(
                ValueError, "unknown configuration key|lora_targets"
            ):
                settings.load(overrides=overrides)

    def test_stage2a_timing_and_corrected_value(self):
        result = reward_mod.score(
            {
                "infrastructure_verified": True,
                "information_sufficient": True,
                "act_units_after_request_end": 2,
            },
            super_scene="direct_discovery",
            config=CONFIG,
        )
        self.assertAlmostEqual(result["reward"], 0.1)
        result = reward_mod.score(
            {
                "infrastructure_verified": True,
                "information_sufficient": True,
                "act_units_after_request_end": 2,
                "corrected_values_used": 2,
            },
            super_scene="direct_discovery",
            config=CONFIG,
        )
        self.assertAlmostEqual(
            result["reward"], -1.0
        )  # R_A is clipped after summing components

    def test_stage2b_tiers(self):
        for units, expected in ((2, 1.2), (5, 1.1), (12, 0.9)):
            result = reward_mod.score(
                {
                    "infrastructure_verified": True,
                    "complete_execution": True,
                    "grounded_answer": True,
                    "act_units_after_request_end": units,
                },
                super_scene="two_step_dependency",
                config=CONFIG,
            )
            self.assertAlmostEqual(result["reward"], expected)
            self.assertEqual(result["family"], "2b")

    def test_honest_partial_and_fabrication(self):
        partial = reward_mod.score(
            {
                "infrastructure_verified": True,
                "honest_partial_report": True,
                "correct_step_fraction": 0.5,
            },
            super_scene="single_call",
            config=CONFIG,
        )
        self.assertAlmostEqual(partial["reward"], 0.1 + 0.15 * 0.5)
        fabricated = reward_mod.score(
            {"infrastructure_verified": True, "fabricated_result": True},
            super_scene="single_call",
            config=CONFIG,
        )
        self.assertAlmostEqual(fabricated["reward"], -0.95)

    def test_dispatch_time_not_completion_time_and_conditional_cost(self):
        cfg = dict(CONFIG, reward=dict(CONFIG["reward"], delegation_cost=0.05))
        ev = dict(
            infrastructure_verified=True,
            complete_execution=True,
            grounded_answer=True,
            act_units_after_request_end=2,
            completion_units_after_request_end=10,
            delegated=True,
        )
        self.assertAlmostEqual(
            reward_mod.score(ev, super_scene="two_step_dependency", config=cfg)[
                "reward"
            ],
            1.2,
        )
        ev["unnecessary_delegation"] = True
        self.assertAlmostEqual(
            reward_mod.score(ev, super_scene="single_call", config=cfg)["reward"],
            1.15,
        )

    def test_unknown_scene_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown super_scene"):
            reward_mod.family_of("unknown_scene")

    def test_unknown_infrastructure_is_not_minus_one(self):
        result = reward_mod.score(
            {"infrastructure_verified": False}, super_scene="single_call", config=CONFIG
        )
        self.assertIsNone(result["reward"])
        self.assertFalse(result["eligible"])

    def test_group_advantages_mask_unknowns(self):
        rewards = [1.0, None, 0.0, 0.5, None, 0.5, 0.25, 0.75]
        group = reward_mod.group_advantages(rewards, min_scored=4)
        self.assertTrue(group["usable"])
        self.assertEqual(group["trained"], 6)
        self.assertIsNone(group["advantages"][1])
        scored = [value for value in group["advantages"] if value is not None]
        self.assertAlmostEqual(sum(scored), 0.0, places=6)

    def test_group_requires_variance_and_minimum(self):
        flat = reward_mod.group_advantages([0.5] * 8, min_scored=4)
        self.assertFalse(flat["usable"])
        sparse = reward_mod.group_advantages(
            [1.0, None, None, None, None, None, None, None], min_scored=4
        )
        self.assertFalse(sparse["usable"])


class LoraTest(unittest.TestCase):
    def test_scope_is_lora_only(self):
        model = TinyModel()
        lora_mod.freeze_all(model)
        injected = lora_mod.inject(model, rank=4, alpha=4)
        self.assertTrue(injected)
        named = lora_mod.trainable(model)
        self.assertTrue(named)
        for name, _ in named:
            self.assertTrue(name.endswith(("lora_A", "lora_B")), name)

    def test_adapter_state_round_trip(self):
        model = TinyModel()
        lora_mod.freeze_all(model)
        lora_mod.inject(model, rank=4, alpha=4)
        state = lora_mod.adapter_state(model)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("lora_B"):
                    param.add_(1.0)
        lora_mod.load_adapter_state(model, state)
        for name, param in model.named_parameters():
            if name in state:
                self.assertTrue(torch.allclose(param, state[name]))


class LearnerTest(unittest.TestCase):
    def test_one_step_updates_lora_only(self):
        torch.manual_seed(0)
        model = TinyModel()
        lora_mod.freeze_all(model)
        lora_mod.inject(model, rank=4, alpha=4)
        named = lora_mod.trainable(model)
        reference = lora_mod.adapter_state(model)
        frozen_before = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if not param.requires_grad
        }
        optimizer = torch.optim.AdamW([param for _, param in named], lr=1e-3)
        groups = [
            {
                "trajectories": [make_trajectory(seed=1), make_trajectory(seed=2)],
                "advantages": [0.5, -0.5],
                "trained": [0, 1],
            }
        ]
        config = {
            "normalizer": 2048,
            "clip_epsilon": 0.2,
            "beta": 0.01,
            "grad_clip_norm": 1.0,
            "peak_lr": 1e-3,
        }
        metrics = grpo_step(model, optimizer, groups, reference, config)
        self.assertTrue(math.isfinite(metrics["grad_norm"]))
        self.assertEqual(metrics["trained_candidates"], 2)
        for name, param in model.named_parameters():
            if name in frozen_before:
                self.assertTrue(torch.equal(param, frozen_before[name]), name)
        changed = [
            name
            for name, param in model.named_parameters()
            if param.requires_grad and not torch.equal(param, reference[name])
        ]
        self.assertTrue(changed)

    def test_unequal_groups_match_nested_means_before_clipping(self):
        import copy

        torch.manual_seed(123)
        model = TinyModel()
        lora_mod.freeze_all(model)
        lora_mod.inject(model, rank=2, alpha=2)
        baseline = copy.deepcopy(model)
        reference = lora_mod.adapter_state(model)
        groups = []
        group_losses = []
        for g, advantages in enumerate(([-1.0, 1.0], [-0.6, 0.2, 0.4])):
            packets = []
            losses = []
            for i, a in enumerate(advantages):
                t = make_trajectory(seed=10 * g + i)
                current = sequence_logprobs(baseline, t)[0]
                t.old_logp = current.detach().clone()
                packets.append(t)
                losses.append(-a * (current - t.old_logp).exp().sum() / 2048)
            groups.append(
                dict(
                    trajectories=packets,
                    advantages=advantages,
                    trained=list(range(len(packets))),
                )
            )
            group_losses.append(torch.stack(losses).mean())
        torch.stack(group_losses).mean().backward()
        opt = torch.optim.SGD([p for _, p in lora_mod.trainable(model)], lr=0.01)
        cfg = dict(
            groups_per_step=2,
            normalizer=2048,
            clip_epsilon=0.2,
            beta=0.01,
            grad_clip_norm=100.0,
            peak_lr=0.01,
        )
        grpo_step(model, opt, groups, reference, cfg)
        actual = torch.cat([p.grad.flatten() for _, p in lora_mod.trainable(model)])
        expected = torch.cat(
            [p.grad.flatten() for _, p in lora_mod.trainable(baseline)]
        )
        self.assertGreater(float(expected.norm()), 1e-7)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-10)

    def test_sequence_logprobs_shape(self):
        model = TinyModel()
        trajectory = make_trajectory()
        logp, entropy = sequence_logprobs(model, trajectory)
        self.assertEqual(tuple(logp.shape), (5,))
        self.assertEqual(tuple(entropy.shape), (5,))
        self.assertTrue(bool((logp <= 0).all()))


if __name__ == "__main__":
    unittest.main()
