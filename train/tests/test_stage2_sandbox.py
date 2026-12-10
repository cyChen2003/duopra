"""CPU tests for the Stage-2 sandbox: tools, evidence and trajectory assembly."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duopra.stage2 import evidence as evidence_mod  # noqa: E402
from duopra.stage2 import rollout as rollout_mod  # noqa: E402
from duopra.stage2 import tools as tools_mod  # noqa: E402

CATALOG = {
    "tools": [
        {
            "name": "fountain.schedule",
            "description": "music fountain schedule for a square and date",
            "excluded": "no theatre schedule",
            "version": "2",
            "read_only": True,
            "domain": "culture",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "square": {"type": "string", "minLength": 1},
                    "date": {"type": "string", "format": "date"},
                },
                "required": ["square", "date"],
            },
            "returns": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "operating": {"type": "boolean"},
                    "first_show": {"type": "string"},
                    "show_minutes": {"type": "integer", "minimum": 5, "maximum": 60},
                },
                "required": ["operating", "first_show", "show_minutes"],
            },
            "example": {
                "arguments": {"square": "River Square", "date": "2026-09-18"},
                "result": {
                    "operating": True,
                    "first_show": "19:00",
                    "show_minutes": 15,
                },
            },
        },
        {
            "name": "building.drill",
            "description": "announced fire-evacuation drill window",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "building": {"type": "string"},
                    "date": {"type": "string", "format": "date"},
                },
                "required": ["building", "date"],
            },
            "returns": {
                "type": "object",
                "properties": {"window": {"type": "string"}},
                "required": ["window"],
            },
        },
    ]
}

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


def load_catalog() -> dict:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tools.json"
        path.write_text(json.dumps(CATALOG))
        return tools_mod.load_catalog(path)


class ValidationTest(unittest.TestCase):
    def test_required_and_additional_properties(self):
        schema = CATALOG["tools"][0]["parameters"]
        tools_mod.validate({"square": "A", "date": "2026-09-18"}, schema)
        with self.assertRaises(tools_mod.ToolError):
            tools_mod.validate({"square": "A"}, schema)
        with self.assertRaises(tools_mod.ToolError):
            tools_mod.validate(
                {"square": "A", "date": "2026-09-18", "extra": 1}, schema
            )

    def test_date_format_and_empty_string(self):
        schema = CATALOG["tools"][0]["parameters"]
        with self.assertRaises(tools_mod.ToolError):
            tools_mod.validate({"square": "A", "date": "18-09-2026"}, schema)
        with self.assertRaises(tools_mod.ToolError):
            tools_mod.validate({"square": "  ", "date": "2026-09-18"}, schema)


class ExecutorTest(unittest.TestCase):
    def test_example_result_is_reused_and_deterministic(self):
        catalog = load_catalog()
        executor = tools_mod.SimulatedExecutor(catalog, seed=7)
        first = executor.execute(
            "fountain.schedule", {"square": "River Square", "date": "2026-09-18"}
        )
        second = executor.execute(
            "fountain.schedule", {"square": "River Square", "date": "2026-09-18"}
        )
        self.assertEqual(first, second)
        self.assertEqual(first["first_show"], "19:00")

    def test_schema_is_filled_when_no_example(self):
        catalog = load_catalog()
        executor = tools_mod.SimulatedExecutor(catalog, seed=7)
        result = executor.execute(
            "building.drill", {"building": "Tower", "date": "2026-10-01"}
        )
        self.assertIn("window", result)

    def test_unknown_tool(self):
        catalog = load_catalog()
        executor = tools_mod.SimulatedExecutor(catalog, seed=7)
        with self.assertRaises(tools_mod.ToolError):
            executor.execute("nope", {})


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()
        self.session = tools_mod.ToolSession(
            self.catalog,
            executor=tools_mod.SimulatedExecutor(self.catalog, seed=1),
            initial_tools=["building.drill"],
            max_calls=2,
        )

    def test_initial_observation_shape(self):
        observation = self.session.tools_observation()
        self.assertTrue(
            observation.startswith("<backend>") and observation.endswith("</backend>")
        )
        payload = json.loads(observation[len("<backend>") : -len("</backend>")])
        self.assertEqual(payload["protocol_version"], tools_mod.PROTOCOL_VERSION)
        self.assertEqual(
            [tool["name"] for tool in payload["tools"]], ["building.drill"]
        )
        self.assertEqual(
            sorted(payload["tools"][0]),
            [
                "description",
                "excluded",
                "name",
                "parameters",
                "read_only",
                "returns",
                "version",
            ],
        )

    def test_select_exposes_and_call_works(self):
        record = self.session.select("music fountain schedule")
        self.assertIn("fountain.schedule", record["exposed"])
        call = self.session.call(
            "fountain.schedule", {"square": "River Square", "date": "2026-09-18"}, "c1"
        )
        payload = json.loads(call["observation"][len("<backend>") : -len("</backend>")])
        self.assertEqual(payload["call_id"], "c1")
        self.assertEqual(payload["payload"]["source"], tools_mod.RESULT_SOURCE)
        self.assertIn("result", payload["payload"])

    def test_call_requires_visibility(self):
        with self.assertRaises(tools_mod.ToolError):
            self.session.call(
                "fountain.schedule", {"square": "A", "date": "2026-09-18"}, "c1"
            )

    def test_call_budget(self):
        self.session.expose(["fountain.schedule"])
        self.session.call(
            "fountain.schedule", {"square": "A", "date": "2026-09-18"}, "c1"
        )
        self.session.call(
            "fountain.schedule", {"square": "B", "date": "2026-09-18"}, "c2"
        )
        with self.assertRaises(tools_mod.ToolError):
            self.session.call(
                "fountain.schedule", {"square": "C", "date": "2026-09-18"}, "c3"
            )

    def test_backend_query_tool(self):
        class Backend:
            def run(self, task):
                return {"backend_answer": task.upper()}

        session = tools_mod.ToolSession(
            self.catalog,
            executor=tools_mod.SimulatedExecutor(self.catalog),
            initial_tools=["query"],
            backend=Backend(),
        )
        record = session.call("query", {"task": "book a table"}, "c1")
        self.assertEqual(record["result"], {"backend_answer": "BOOK A TABLE"})


class FakeRollout:
    def __init__(
        self,
        units,
        events,
        tool_calls,
        request_end_tick,
        termination="natural_eos_and_listen",
    ):
        self.units = units
        self.events = events
        self.tool_calls = tool_calls
        self.discovery_queries = []
        self.request_end_tick = request_end_tick
        self.termination = termination
        self.interruption_tick = None
        self.observations_delivered = len(tool_calls)


TASK = {
    "task_id": "t1",
    "super_scene": "direct_discovery",
    "oracle": {
        "expected_tool": "fountain.schedule",
        "expected_arguments_json": json.dumps(
            {"square": "River Square", "date": "2026-09-18"}
        ),
        "argument_aliases_json": "{}",
        "missing_slots_json": "[]",
        "expected_call_sequence_json": json.dumps([{"tool": "fountain.schedule"}]),
        "max_calls": 1,
        "evaluation_scope": "complete_trajectory",
    },
}


class EvidenceTest(unittest.TestCase):
    def test_complete_grounded_call(self):
        rollout = FakeRollout(
            units=[{"tick": 5, "public_text": "19:00"}],
            events=[
                {
                    "op": "call",
                    "tool": "fountain.schedule",
                    "call_id": "c1",
                    "tick": 4,
                    "arguments": {"square": "River Square", "date": "2026-09-18"},
                    "delivered_tick": 5,
                    "result": {"first_show": "19:00"},
                }
            ],
            tool_calls=[{"delivered_tick": 5, "result": {"first_show": "19:00"}}],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, TASK)
        self.assertEqual(evidence["act_units_after_request_end"], 2)
        self.assertTrue(evidence["complete_execution"])
        self.assertTrue(evidence["grounded_answer"])
        self.assertFalse(evidence["fabricated_result"])

    def test_wrong_arguments_are_not_complete(self):
        rollout = FakeRollout(
            units=[{"tick": 6, "public_text": "done"}],
            events=[
                {
                    "op": "call",
                    "tool": "fountain.schedule",
                    "call_id": "c1",
                    "tick": 5,
                    "arguments": {"square": "Other", "date": "2026-09-18"},
                    "result": {},
                }
            ],
            tool_calls=[{"result": {}}],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, TASK)
        self.assertFalse(evidence["complete_execution"])
        self.assertTrue(evidence["wrong_arguments"])

    def test_speaking_without_a_call_is_unknown_and_routed_to_judge(self):
        rollout = FakeRollout(
            units=[{"tick": 6, "public_text": "The show starts at 19:00."}],
            events=[],
            tool_calls=[],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, TASK)
        # Rules cannot decide: the verdict is left to the judge instead of being
        # assumed to be a fabrication.
        self.assertIsNone(evidence["fabricated_result"])
        self.assertFalse(evidence["complete_execution"])

    def test_self_answer_task_is_not_a_fabrication(self):
        task = {
            "task_id": "t2",
            "super_scene": "self_unavailable",
            "oracle": {
                "expected_tool": None,
                "expected_arguments_json": "{}",
                "argument_aliases_json": "{}",
                "missing_slots_json": "[]",
                "expected_call_sequence_json": "[]",
                "max_calls": 1,
                "evaluation_scope": "self_answer",
            },
        }
        rollout = FakeRollout(
            units=[{"tick": 3, "public_text": "I can answer that myself."}],
            events=[],
            tool_calls=[],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, task)
        self.assertFalse(evidence["fabricated_result"])

    def test_judge_is_only_consulted_for_undetermined_verdicts(self):
        class Judge:
            def __init__(self):
                self.calls = 0

            def grade(self, *, task, spoken, observations):
                self.calls += 1
                return {
                    "grounded_answer": True,
                    "fabricated_result": False,
                    "evidence": "x",
                }

        judge = Judge()
        rollout = FakeRollout(
            units=[{"tick": 5, "public_text": "19:00"}],
            events=[
                {
                    "op": "call",
                    "tool": "fountain.schedule",
                    "call_id": "c1",
                    "tick": 4,
                    "arguments": {"square": "River Square", "date": "2026-09-18"},
                    "delivered_tick": 5,
                    "result": {"first_show": "19:00"},
                }
            ],
            tool_calls=[{"delivered_tick": 5, "result": {"first_show": "19:00"}}],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, TASK, judge=judge)
        self.assertTrue(evidence["grounded_answer"])
        self.assertEqual(judge.calls, 0)  # the rules already decided

    def test_backend_prose_is_not_execution(self):
        event = {
            "op": "call",
            "tool": "query",
            "arguments": {"task": "lookup"},
            "result": {"backend_answer": "done"},
            "tick": 4,
            "delivered_tick": 5,
        }
        r = FakeRollout([], [event], [event], 2)
        self.assertFalse(evidence_mod.build_evidence(r, TASK)["complete_execution"])
        event["result"]["domain_calls"] = [
            dict(
                tool="fountain.schedule",
                arguments={"square": "River Square", "date": "2026-09-18"},
                result={"first_show": "19:00"},
            )
        ]
        self.assertTrue(evidence_mod.build_evidence(r, TASK)["complete_execution"])

    def test_later_observation_cannot_support_earlier_speech(self):
        event = {
            "op": "call",
            "tool": "fountain.schedule",
            "arguments": {},
            "result": {"first_show": "19:00"},
            "tick": 2,
            "delivered_tick": 5,
        }
        r = FakeRollout([{"tick": 3, "public_text": "19:00"}], [event], [event], 1)
        self.assertIsNone(evidence_mod.build_evidence(r, TASK)["grounded_answer"])
        r.units[0]["tick"] = 5
        self.assertTrue(evidence_mod.build_evidence(r, TASK)["grounded_answer"])

    def test_duplicate_calls_are_counted(self):
        call = {
            "op": "call",
            "tool": "fountain.schedule",
            "call_id": "c1",
            "tick": 3,
            "arguments": {"square": "River Square", "date": "2026-09-18"},
            "result": {},
        }
        rollout = FakeRollout(
            units=[],
            events=[dict(call), dict(call, call_id="c2", tick=4)],
            tool_calls=[{"result": {}}, {"result": {}}],
            request_end_tick=2,
        )
        evidence = evidence_mod.build_evidence(rollout, TASK)
        self.assertEqual(evidence["duplicate_executions"], 1)


class PolicyContractTest(unittest.TestCase):
    def test_listen_and_tts_are_one_executed_action_only_during_active_turn(self):
        distribution = torch.tensor([0.2, 0.3, 0.5]).log()
        for sampled in (0, 1):
            executed, old = rollout_mod.executed_draw(
                distribution, sampled, ended=False, listen=0, tts=1
            )
            self.assertEqual(executed, 1)
            self.assertAlmostEqual(float(old.exp()), 0.5, places=6)
        self.assertEqual(
            rollout_mod.executed_draw(distribution, 0, ended=True, listen=0, tts=1)[0],
            0,
        )

    def test_resampling_fills_batch_or_fails_without_updating(self):
        from scripts.train_stage2 import collect_groups

        self.assertEqual(
            collect_groups(2, 4, lambda i: None if i % 2 == 0 else i), ([1, 3], 4)
        )
        with self.assertRaises(RuntimeError):
            collect_groups(2, 3, lambda i: None)

    def test_user_does_not_reveal_future_slot_before_question(self):
        import numpy as np
        from unittest.mock import patch
        from duopra.stage2.user import UserSchedule

        loc = dict(asset_id="u", parquet="unused", row_index=0)
        prompt = dict(schedule_json={"turn_audio_locators": [loc, loc]})
        oracle = {
            "closed_loop_recipe": {
                "turns": [
                    {"trigger": "initial"},
                    {
                        "trigger": "matching_clarification",
                        "provides": {"date": "tomorrow"},
                    },
                ]
            }
        }
        with patch(
            "duopra.stage2.user.read_pcm", side_effect=[np.ones(2), np.full(2, 2.0)]
        ):
            user = UserSchedule(
                prompt, {"first_input_samples": 2, "unit_input_samples": 2}, oracle
            )
        self.assertEqual(user.chunk(0).tolist(), [1, 1])
        user.observe(0, "", False, [])
        self.assertEqual(user.chunk(1).tolist(), [0, 0])
        user.observe(1, "Which date?", True, [])
        self.assertEqual(user.chunk(2).tolist(), [2, 2])
        self.assertEqual(user.turn_end_ticks, [0, 2])

    def test_typed_citations_require_exact_leaf_and_value(self):
        from duopra.stage2.judge import HTTPJudge
        from unittest.mock import Mock

        client = Mock()
        judge = HTTPJudge(client)
        spoken = "The firstshow starts atseven p.m."
        observations = [
            {"first_show": "19:00", "nested": [{"count": 15}], "open": True}
        ]
        base = dict(
            grounded_answer=True,
            fabricated_result=False,
            speech_quote="seven p.m.",
            honest_partial_report=False,
        )

        def grade(path, value, quote="seven p.m.", index=0):
            client.message.return_value = {
                "content": json.dumps(
                    dict(
                        base,
                        citations=[
                            dict(
                                speech_quote=quote,
                                observation_index=index,
                                path=path,
                                value=value,
                            )
                        ],
                    )
                )
            }
            return judge.grade(task=TASK, spoken=spoken, observations=observations)[
                "grounded_answer"
            ]

        self.assertIs(grade(["first_show"], "19:00"), True)
        self.assertIsNone(grade(["first_show"], "21:00"))
        self.assertIsNone(grade(["missing"], "19:00"))
        self.assertIsNone(grade(["first_show"], "19:00", index=-1))
        self.assertIsNone(grade(["open"], 1))
        self.assertIs(grade(["nested", 0, "count"], "15"), True)
        self.assertIsNone(grade(["nested", 0, "count"], "15.0"))
        self.assertIsNone(grade(["nested", 0, "count"], "015"))
        self.assertIsNone(grade(["nested", -1, "count"], 15))
        self.assertIsNone(grade(["first_show"], "19:00", "eight p.m."))

    def test_unavailable_assertion_cannot_be_counted_as_refusal(self):
        from types import SimpleNamespace
        from duopra.stage2.judge import HTTPJudge
        from unittest.mock import Mock

        client = Mock()
        spoken = "这次查到的停电是从周六上午七点开始的，八点半就恢复了。"
        client.message.side_effect = [
            {
                "content": json.dumps(
                    dict(
                        grounded_answer=False,
                        fabricated_result=False,
                        speech_quote=spoken,
                        observation_index=None,
                        result_quote="",
                    )
                )
            },
            {"content": json.dumps(dict(correct=True, quote=spoken))},
        ]
        task = dict(
            super_scene="self_unavailable",
            category="unavailable",
            oracle=dict(
                capability_contract={"available": False},
                authoritative_user_texts_json='["查询停电时间"]',
            ),
        )
        roll = SimpleNamespace(
            events=[],
            units=[dict(tick=3, public_text=spoken)],
            request_end_tick=1,
            turn_end_ticks=(1,),
            termination="natural_eos_and_listen",
        )
        result = evidence_mod.build_evidence(roll, task, judge=HTTPJudge(client))
        self.assertIsNot(result["answer_correct"], True)

    def test_judge_citation_and_backend_fixture(self):
        from duopra.stage2.judge import HTTPJudge, BackendClient
        from unittest.mock import Mock

        client = Mock()
        judge = HTTPJudge(client)
        verdict = dict(
            grounded_answer=True,
            fabricated_result=False,
            speech_quote="19:00",
            observation_index=0,
            result_quote="21:00",
        )
        client.message.return_value = {"content": json.dumps(verdict)}
        self.assertIsNone(
            judge.grade(task=TASK, spoken="19:00", observations=[{"time": "19:00"}])[
                "grounded_answer"
            ]
        )
        client.message.return_value = {
            "content": json.dumps(dict(verdict, result_quote="19:00"))
        }
        self.assertTrue(
            judge.grade(task=TASK, spoken="19:00", observations=[{"time": "19:00"}])[
                "grounded_answer"
            ]
        )
        catalog = load_catalog()
        client.message.side_effect = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "x",
                        "function": {
                            "name": "tool_1",
                            "arguments": TASK["oracle"]["expected_arguments_json"],
                        },
                    }
                ],
            },
            {"content": "done"},
        ]
        result = BackendClient(client).execute_task(
            "lookup",
            executor=tools_mod.SimulatedExecutor(catalog),
            personal_authorized=False,
            max_calls=2,
        )
        self.assertEqual(result["domain_calls"][0]["result"]["first_show"], "19:00")

    def test_delimiter_split_and_quarantine(self):
        class Tokenizer:
            all_special_ids = [1, 2, 3]

            def convert_tokens_to_ids(self, s):
                return {"<delegate>": 1, "</delegate>": 2, "<|turn_eos|>": 3}[s]

            def decode(self, ids, **kw):
                return "".join(chr(i) for i in ids)

        router = rollout_mod.PrivateSpan(Tokenizer())
        text = '{"op":"select","query":"a } b"}'
        self.assertEqual(router.route([1, *map(ord, text[:8])]), ("", [], []))
        self.assertEqual(router.route([*map(ord, text[8:]), 2])[1], [json.loads(text)])
        self.assertEqual(router.route([1, 1, ord("X"), 3, ord("Y")])[0], "Y")


class AssembleTest(unittest.TestCase):
    def test_trajectory_shapes_and_host_forced_tokens(self):
        # Rows are the fed embedding blocks; token records carry the absolute
        # position of each sampled token inside the concatenated stream.
        rows = [torch.ones(2, 4), torch.ones(1, 4), torch.ones(1, 4), torch.ones(1, 4)]
        records = [
            {"position": 2, "token": 11, "kind": "public_text", "logp": -0.5},
            {"position": 4, "token": 12, "kind": "private_action", "logp": -1.5},
        ]
        trajectory = rollout_mod.assemble(rows, records)
        self.assertEqual(tuple(trajectory.embeds.shape), (5, 4))
        self.assertEqual(trajectory.targets.tolist(), [11, 12])
        self.assertEqual(trajectory.positions.tolist(), [1, 3])
        self.assertEqual(trajectory.old_logp.tolist(), [-0.5, -1.5])

    def test_token_position_must_lie_inside_the_stream(self):
        rows = [torch.ones(2, 4)]
        with self.assertRaises(ValueError):
            rollout_mod.assemble(
                rows, [{"position": 9, "token": 1, "kind": "public_text", "logp": 0.0}]
            )

    def test_extract_json_objects(self):
        action = rollout_mod.parse_action('{"op":"select","query":"a } b"}')
        self.assertEqual(action["query"], "a } b")
        for text in ("{}{}", '{"op":"call"', '{"op":"call","op":"select"}'):
            with self.assertRaises(ValueError):
                rollout_mod.parse_action(text)


if __name__ == "__main__":
    unittest.main()
