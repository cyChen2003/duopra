"""Draw tasks by family and expose query on replay samples, not just in pool labels."""

import json
import random

from .reward import family_of


def read_tasks(path):
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row.update(
            prompt=json.loads(row["prompt_json"]),
            oracle=json.loads(row["oracle_json"]),
            family=family_of(row["super_scene"]),
        )
    return rows


def sample_groups(rows, *, groups, step, seed, config):
    phase = config.get("phase", "2a")
    if phase not in ("2a", "2b") or not rows:
        raise ValueError("need a nonempty task pool and phase 2a or 2b")
    mix = config["task_mix_2b"]
    rng = random.Random(seed * 1_000_003 + step)
    if (
        not all(
            0 <= mix[k] <= 1
            for k in ("new_families", "stage2a_replay", "stage2a_with_query")
        )
        or abs(mix["new_families"] + mix["stage2a_replay"] - 1) > 1e-8
    ):
        raise ValueError("invalid Stage-2 curriculum weights")
    pools = [[r for r in rows if r["family"] == f] for f in ("2a", "2b")]
    if phase == "2a" and not pools[0]:
        raise ValueError("no Stage-2a tasks")
    selected = []
    for _ in range(groups):
        new = (
            phase == "2b"
            and bool(pools[1])
            and (not pools[0] or rng.random() < mix["new_families"])
        )
        row = rng.choice(pools[int(new)])
        expose = new or (phase == "2b" and rng.random() < mix["stage2a_with_query"])
        prompt = dict(row["prompt"])
        initial = [
            s
            for s in json.loads(prompt["initial_tools_json"])
            if s["name"] not in ("assistant.query", "query")
        ]
        if expose:
            initial.append({"name": "query"})
        prompt["initial_tools_json"] = json.dumps(initial, ensure_ascii=False)
        selected.append([dict(row, prompt=prompt)])
    return selected
