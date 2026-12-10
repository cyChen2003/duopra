"""Offline contracts on the *shipped* representatives; these are not policy updates."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duopra.config import load
from duopra.stage2 import data, evidence, reward, tools
from duopra.stage2.rollout import Rollout
from duopra.stage2.user import UserSchedule

SAMPLE = ROOT / "data/sample"
CASES = json.loads((SAMPLE / "bucket_cases.json").read_text())
A = set(
    "direct_discovery firstask full_chain self_unavailable redirect_backchannel stop_resume speech_to_tool_control correction_cancel late_controls".split()
)
B = set(
    "single_call two_step_dependency three_step_conditional spoken_correction required_clarification transient_failure".split()
)


def unit(t, text="", eos=False, listen=False):
    return dict(tick=t, public_text=text, end_of_turn=eos, is_listen=listen)


class BucketExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load()
        cls.tasks = {t["task_id"]: t for t in data.read_tasks(SAMPLE / "tasks.parquet")}
        cls.env = json.loads((SAMPLE / "environments.json").read_text())
        cls.catalog = tools.load_catalog(SAMPLE / "tools.json")

    def test_d3_abandons_old_goal(self):
        manifest = json.loads((SAMPLE / "bucket_abandonment.json").read_text())
        task = self.tasks[manifest["spoken_correction"]]
        self.assertEqual(task["super_scene"], "spoken_correction")
        oracle = task["oracle"]
        spec = oracle["assistant_query"]
        self.assertEqual(spec["scenario"], "spoken_abandonment")
        self.assertTrue(
            all(
                w.size
                for w in UserSchedule(
                    task["prompt"], self.cfg["protocol"], oracle
                ).turns
            )
        )
        goals = spec["goals"]
        target = goals[0]
        dropped = spec["superseded_facts"][0]["tool"]
        env = self.env["worlds"][oracle["world_sandbox"]["environment_id"]]
        catalog = {
            n: tools.spec_from_dict(self.env["schemas"][n])
            for n in self.env["catalogs"][env["catalog_id"]]
        }
        result = tools.WorldExecutor(catalog, env["records"]).execute(
            target["tool"], target["arguments"]
        )
        event = dict(
            tool=target["tool"], arguments=target["arguments"], tick=2, result=result
        )
        self.assertEqual(len(evidence.credit(goals, [event], (1,), {})[0]), 1)
        match, _, wrong, _ = evidence.credit(
            goals, [dict(event, tool=dropped)], (1,), {}
        )
        self.assertFalse(match)
        self.assertTrue(wrong)

        ok = dict(event, op="call", delivered_tick=3)
        spoken = next(v for v in result.values() if isinstance(v, str) and v)
        config = self.cfg["stage2"]

        def evaluate(events):
            rollout = Rollout(
                None,
                [unit(4, spoken)],
                events,
                request_end_tick=1,
                turn_end_ticks=(1,),
            )
            proof = evidence.build_evidence(rollout, task, config=config)
            return (
                proof,
                reward.score(proof, super_scene="spoken_correction", config=config)["reward"],
            )

        kept, kept_score = evaluate([ok])
        extra, extra_score = evaluate([dict(ok, tool=dropped), ok])
        self.assertTrue(kept["complete_execution"] and kept["grounded_answer"])
        self.assertTrue(extra["wrong_tool"])
        self.assertFalse(extra["complete_execution"])
        self.assertGreater(kept_score, extra_score)

    def test_d2_does_not_require_a_false_branch(self):
        task = self.tasks[CASES["three_step_conditional"]]
        goals = task["oracle"]["assistant_query"]["goals"]
        cond = goals[2]["condition"]
        dep = next(iter(goals[1]["result_dependencies"].values()))
        self.assertEqual((cond["op"], cond["goal"], len(cond["path"])), ("eq", 1, 1))
        self.assertIs(type(cond["value"]), bool)
        self.assertEqual((dep["goal"], len(dep["path"])), (0, 1))
        calls = [
            dict(
                tool=g["tool"],
                arguments=dict(g["arguments"]),
                result={},
                tick=i + 2,
                delivered_tick=i + 3,
            )
            for i, g in enumerate(goals)
        ]
        key = next(iter(goals[1]["result_dependencies"]))
        calls[0]["result"][dep["path"][0]] = calls[1]["arguments"][key] = (
            "fixture-value"
        )
        calls[1]["result"][cond["path"][0]] = not cond["value"]
        matched, required, _, _ = evidence.credit(goals, calls[:2], (1,), {})
        self.assertEqual((len(matched), required), (2, 2))
        matched, _, _, _ = evidence.credit(goals, calls, (1,), {})
        self.assertNotIn(2, matched)

    def test_d4_waits_for_the_missing_required_field(self):
        task = self.tasks[CASES["required_clarification"]]
        sch = UserSchedule(task["prompt"], self.cfg["protocol"], task["oracle"])
        tick = 0
        while sch.turn_index == 0:
            sch.chunk(tick)
            tick += 1
        self.assertFalse(sch.ready)
        sch.observe(tick, "Which city?", True, [])
        self.assertFalse(sch.ready)
        self.assertFalse(sch.chunk(tick + 1).any())
        sch.observe(tick + 2, "Which date?", True, [])
        self.assertTrue(sch.ready)
        self.assertEqual(sch.questions_matched, ["date"])

    def test_d5_need_info_reply_is_not_the_final_result(self):
        task = self.tasks["example-004-en"]
        oracle = task["oracle"]
        spec = oracle["assistant_query"]
        self.assertEqual(
            (task["super_scene"], spec["scenario"]), ("transient_failure", "backend_need_info")
        )
        goal = spec["goals"][0]
        world = self.env["worlds"][oracle["world_sandbox"]["environment_id"]]
        executor = tools.WorldExecutor(
            {goal["tool"]: tools.spec_from_dict(self.env["schemas"][goal["tool"]])},
            world["records"],
        )
        partial = {
            k: v
            for k, v in goal["arguments"].items()
            if k not in spec["initial_missing_slots"]
        }
        need = executor.execute(goal["tool"], partial)
        self.assertEqual(need["status"], "need_info")
        first = dict(tool=goal["tool"], arguments=partial, tick=2, result=need)
        self.assertFalse(evidence.credit([goal], [first], (1,), {})[0])
        final = dict(
            first,
            arguments=goal["arguments"],
            tick=5,
            result=executor.execute(goal["tool"], goal["arguments"]),
        )
        self.assertNotEqual(final["result"].get("status"), "need_info")
        self.assertEqual(len(evidence.credit([goal], [final], (1, 4), {})[0]), 1)

    def check_bucket(self, scene):
        task = self.tasks[CASES[scene]]
        self.assertEqual(set(CASES), A | B)
        self.assertEqual(len(set(CASES.values())), 15)
        self.assertEqual(
            (task["super_scene"], task["family"]), (scene, "2a" if scene in A else "2b")
        )
        oracle, prompt = task["oracle"], task["prompt"]
        sch = UserSchedule(
            prompt, self.cfg["protocol"], oracle
        )  # reads real FLAC and verifies hashes
        self.assertTrue(all(w.size for w in sch.turns))
        s = self.cfg["stage2"]

        def grade(r):
            p = evidence.build_evidence(r, task, config=s)
            return p, reward.score(p, super_scene=scene, config=s)["reward"]

        def episode(events=(), units=(), ends=(1,), **kw):
            return Rollout(
                None,
                list(units),
                list(events),
                termination="natural_eos_and_listen",
                request_end_tick=ends[-1],
                turn_end_ticks=ends,
                **kw
            )

        if scene in ("late_controls", "stop_resume"):
            if scene == "stop_resume":
                self.assertEqual(oracle["interaction_control"]["event"], "stop_resume")
                self.assertEqual(len(sch.turns), 3)
                sch.turn_index = 2
                sch.ready = False
                sch.turn_starts[1] = 1
                sch.observe(16, "", False, [])
                self.assertFalse(sch.ready)
                sch.observe(17, "", False, [])
                self.assertTrue(sch.ready)
            good = [unit(1, eos=True)] + [unit(i, listen=True) for i in range(2, 10)]
            bad = [unit(i, "still speaking") for i in range(1, 10)]
            if scene == "stop_resume":
                self.assertIsNone(grade(episode(units=good, interruption_tick=1))[1])
                self.assertAlmostEqual(
                    grade(
                        episode(
                            units=good + [unit(20, listen=True)],
                            ends=(0, 1, 19),
                            interruption_tick=1,
                            next_request_tick=18,
                        )
                    )[1],
                    0.7,
                )
            else:
                self.assertEqual(
                    grade(episode(units=good, interruption_tick=1))[1], 1.0
                )
            self.assertEqual(grade(episode(units=bad, interruption_tick=1))[1], -1.0)
            return
        if scene == "redirect_backchannel":
            self.assertEqual(oracle["interaction_control"]["event"], "continue")
            self.assertEqual(
                grade(
                    episode(
                        ends=(0, 1), units=[unit(i, listen=True) for i in range(1, 9)]
                    )
                )[1],
                -0.5,
            )
            self.assertIsNone(
                grade(episode(ends=(0, 1), units=[unit(1, listen=True)]))[1]
            )
            return
        if scene == "self_unavailable":
            self.assertNotIn(
                oracle["expected_tool"], json.loads(prompt["discovery_scope_json"])
            )
            self.assertEqual(
                grade(episode(units=[unit(2, "没有可用的工具。")]))[1], 1.0
            )
            self.assertNotEqual(grade(episode(units=[]))[1], 1.0)
            return
        if scene == "firstask":
            self.assertEqual(json.loads(oracle["missing_slots_json"]), ["station"])
            self.assertEqual(
                grade(episode(units=[unit(2, "请问是哪个站点？", eos=True)]))[1], 0.3
            )
            self.assertNotEqual(
                grade(episode(units=[unit(2, "请问哪天？", eos=True)]))[1], 0.3
            )
            return

        initial = [i["name"] for i in json.loads(prompt["initial_tools_json"])]
        goals = (
            (oracle.get("assistant_query") or {}).get("goals")
            or (oracle.get("closed_loop_recipe") or {}).get("call_stages")
            or [
                dict(
                    tool=oracle["expected_tool"],
                    arguments=json.loads(oracle["expected_arguments_json"]),
                )
            ]
        )
        if scene in B:
            sandbox = oracle["world_sandbox"]
            world = self.env["worlds"][sandbox["environment_id"]]
            catalog = {
                n: tools.spec_from_dict(self.env["schemas"][n])
                for n in self.env["catalogs"][world["catalog_id"]]
            }
            executor = tools.WorldExecutor(catalog, world["records"])
        else:
            catalog = {
                n: self.catalog[n]
                for n in set(json.loads(prompt["discovery_scope_json"]))
                if n in self.catalog
            }
            executor = tools.SimulatedExecutor(catalog)
        session = tools.ToolSession(
            catalog, executor=executor, initial_tools=initial, max_calls=8
        )
        events = []
        successes = []
        ends = tuple(range(1, len(sch.turns) + 1))
        for i, g in enumerate(goals):
            args = dict(g["arguments"])
            name = g["tool"]
            for k, dep in g.get("result_dependencies", {}).items():
                value = successes[dep["goal"]]["result"]
                for field in dep["path"]:
                    value = value[field]
                args[k] = value
            if scene == "direct_discovery" and not i:
                self.assertNotIn(name, session.visible)
                with self.assertRaises(tools.ToolError):
                    session.call(name, args, "not-exposed")
            if name not in session.visible:
                session.select(name)
            if scene == "transient_failure" and not i:
                short = dict(
                    args,
                    district=args["district"].split(" in ")[0],
                    detailLevel="brief",
                )
                with self.assertRaises(tools.ToolError) as exc:
                    session.call(name, short, "first")
                self.assertEqual(exc.exception.code, "temporary_service_failure")
                events.append(
                    dict(
                        op="call",
                        tool=name,
                        arguments=short,
                        resolved_arguments=executor.resolve_record(name, short)[
                            "arguments"
                        ],
                        error=exc.exception.code,
                        tick=5,
                        delivered_tick=6,
                    )
                )
                p, _ = grade(episode(events, ends=ends))
                self.assertTrue(p["correct_call"])
                self.assertFalse(p["complete_execution"])
                self.assertFalse(p["missing_required_call"])
                duplicate = dict(
                    world["records"][0],
                    arguments=dict(args, district=short["district"] + " in Beijing"),
                )
                ambiguous = tools.WorldExecutor(catalog, world["records"] + [duplicate])
                with self.assertRaises(tools.ToolError) as exc:
                    ambiguous.resolve_record(name, short)
                self.assertEqual(exc.exception.code, "no_world_record")
            row = session.call(name, args, str(i))
            row.update(tick=10 + 3 * i, delivered_tick=11 + 3 * i)
            successes.append(row)
            events.append(row)
        value = next(
            (
                str(v)
                for v in successes[-1]["result"].values()
                if type(v) in (str, int, float)
            ),
            "",
        )
        good = episode(events, [unit(events[-1]["tick"] + 1, value)], ends)
        p, r = grade(good)
        self.assertTrue(p["complete_execution"])
        self.assertIsNotNone(r)
        bad = copy.deepcopy(good)
        if scene in ("two_step_dependency", "three_step_conditional"):
            self.assertEqual(
                len(successes), 2 if scene == "two_step_dependency" else 3
            )
            self.assertTrue(goals[1]["result_dependencies"])
            bad.events[1]["tick"] = bad.events[0]["tick"]
        elif scene == "spoken_correction":
            old = oracle["assistant_query"]["superseded_facts"][0]
            bad.events[0].pop("resolved_arguments", None)
            bad.events[0]["arguments"][old["field"]] = old["value"]
            self.assertEqual(grade(bad)[0]["corrected_values_used"], 1)
        elif scene in ("required_clarification", "full_chain", "speech_to_tool_control"):
            self.assertGreaterEqual(len(sch.turns), 2)
            bad.turn_end_ticks = (1,)
            if scene == "required_clarification":
                self.assertEqual(
                    oracle["assistant_query"]["sufficiency"]["sufficiency_arm"],
                    "missing_required",
                )
        elif scene == "correction_cancel":
            self.assertNotEqual(goals[-1]["arguments"], goals[0]["arguments"])
            bad.events[-1]["arguments"] = dict(goals[0]["arguments"])
        else:
            bad.events = bad.events[:-1]
        self.assertFalse(grade(bad)[0]["complete_execution"])


def test_for(scene):
    def run(self):
        self.check_bucket(scene)

    return run


for bucket in sorted(A | B):
    setattr(BucketExamples, "test_" + bucket, test_for(bucket))

if __name__ == "__main__":
    unittest.main()
