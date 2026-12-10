#!/usr/bin/env python
"""Extract a small, self-contained set of Stage-2 tasks.

Each task keeps its prompt and oracle, and the scripted user audio it references
is copied into a local parquet so the sample has no external dependencies. The
tool catalogue is trimmed to the fields the sandbox uses.

Example:
    python scripts/make_sample_tasks.py \
        --tasks /path/to/train.parquet --registry /path/to/registry.json \
        --out data/sample/tasks.parquet --count 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

KEEP_TOOL_FIELDS = (
    "name",
    "description",
    "excluded",
    "parameters",
    "returns",
    "version",
    "read_only",
    "domain",
    "requires_session_authorization",
    "example",
)


def private_location(value, markers=()):
    """Block host paths and service URLs without embedding site-specific names."""
    import re

    if any(marker.casefold() in value.casefold() for marker in markers if marker):
        return True
    return bool(
        re.search(
            r'''(?:^|[\s"'=:(])(?:/(?!/)[\w.-]+/|[A-Za-z]:[\\/]|~[/\\])|(?:https?|ssh|file|s3)://''',
            value,
            re.I,
        )
    )


def sanitize(value, markers=()):
    """Drop every value that carries an internal path, and any container left empty."""
    if isinstance(value, str):
        return None if private_location(value, markers) else value
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            item = sanitize(item, markers)
            if item is not None:
                cleaned[key] = item
        return cleaned or None
    if isinstance(value, list):
        cleaned = [sanitize(item, markers) for item in value]
        cleaned = [item for item in cleaned if item is not None]
        return cleaned or None
    return value


def pick(rows: list[dict], count: int) -> list[dict]:
    """Deterministic pick spread over (category, language)."""
    ordered = sorted(
        rows,
        key=lambda row: (
            row.get("category") or "",
            row.get("language") or "",
            row["task_id"],
        ),
    )
    if count >= len(ordered):
        return ordered
    stride = len(ordered) / count
    return [ordered[int(index * stride)] for index in range(count)]


def rewrite_locators(prompt: dict, row_indices: list[int], audio_parquet: str) -> dict:
    """Point every audio locator at its own row of the local sample parquet.

    One row per locator: two turns may reuse the same asset id for different
    audio, so the rows must not be merged.
    """

    def rewrite(locator: dict, row_index: int) -> dict:
        value = dict(locator)
        value["parquet"] = audio_parquet
        value["row_group"] = 0
        value["row_index"] = row_index
        return value

    prompt = dict(prompt)
    cursor = 0
    if prompt.get("audio_locator_json"):
        prompt["audio_locator_json"] = json.dumps(
            rewrite(json.loads(prompt["audio_locator_json"]), row_indices[cursor]),
            ensure_ascii=False,
        )
        cursor += 1
    schedule = (
        json.loads(prompt["schedule_json"])
        if isinstance(prompt.get("schedule_json"), str)
        else (prompt.get("schedule_json") or {})
    )
    if schedule.get("turn_audio_locators"):
        schedule = dict(schedule)
        schedule["turn_audio_locators"] = [
            rewrite(item, row_indices[cursor + offset])
            for offset, item in enumerate(schedule["turn_audio_locators"])
        ]
        prompt["schedule_json"] = json.dumps(schedule, ensure_ascii=False)
    return prompt


def portable_path(value, root: Path) -> str:
    """Keep generated metadata relative to the training repository when possible."""
    path = Path(value).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from duopra import config as config_mod
    from duopra.data import sessions as session_io

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--tasks", required=True, help="task parquet (prompt_json/oracle_json)"
    )
    parser.add_argument(
        "--registry",
        required=True,
        action="append",
        help="tool registry JSON; repeat for extension catalogs",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--audio-out", default=None)
    parser.add_argument("--catalog-out", default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument(
        "--environments",
        default=None,
        help="ENVIRONMENTS.json with the Stage-2b worlds",
    )
    parser.add_argument("--environments-out", default=None)
    parser.add_argument(
        "--bucket-cases",
        action="append",
        help="JSON object mapping each scene to a fixed task ID; repeat for additional subscenes",
    )
    parser.add_argument(
        "--enabled", help="enabled source row indices; required with --bucket-cases"
    )
    parser.add_argument(
        "--private-markers",
        default="",
        help="comma-separated extra substrings to strip during sanitization",
    )
    args = parser.parse_args()

    cfg = config_mod.load(args.config)
    ratios = cfg["data"].get("sample_ratios") or {}
    out_path = args.out or cfg["data"]["tasks"]
    audio_out_path = args.audio_out or cfg["data"].get(
        "task_audio", "data/sample/task_audio.parquet"
    )
    catalog_out_path = args.catalog_out or cfg["data"]["tools"]
    environments_out_path = args.environments_out or cfg["data"]["environments"]
    count = int(
        args.count
        if args.count is not None
        else ratios.get("default_task_count", 20)
    )
    markers = tuple(m for m in args.private_markers.split(",") if m)

    rows = pq.read_table(args.tasks).to_pylist()
    selected = pick(rows, count)
    if args.bucket_cases:
        if not args.enabled:
            parser.error("--bucket-cases requires --enabled")
        cases = [
            item
            for manifest in args.bucket_cases
            for item in json.loads(Path(manifest).read_text()).items()
        ]
        enabled = {
            rows[i]["task_id"]: rows[i]
            for i in json.loads(Path(args.enabled).read_text())["indices"]
        }
        selected = [row for row in selected if row["task_id"] in enabled]
        for scene, task_id in cases:
            if task_id not in enabled or enabled[task_id]["super_scene"] != scene:
                raise ValueError(f"wrong scene or ineligible task: {scene}/{task_id}")
            if not any(row["task_id"] == task_id for row in selected):
                selected.append(enabled[task_id])

    audio_rows, task_rows = [], []
    needed_tools: set[str] = set()
    environments = (
        json.loads(Path(args.environments).read_text()) if args.environments else None
    )
    needed_worlds: dict[str, dict] = {}
    needed_catalogs: dict[str, list] = {}
    needed_schemas: dict[str, dict] = {}
    for index, row in enumerate(selected):
        prompt = json.loads(row["prompt_json"])
        locators = []
        if prompt.get("audio_locator_json"):
            locators.append(json.loads(prompt["audio_locator_json"]))
        schedule = (
            json.loads(prompt["schedule_json"])
            if isinstance(prompt.get("schedule_json"), str)
            else (prompt.get("schedule_json") or {})
        )
        locators.extend(schedule.get("turn_audio_locators") or [])
        row_indices = []
        seen_locators: dict[str, int] = {}
        for offset, locator in enumerate(locators):
            fingerprint = json.dumps(
                [
                    locator.get("asset_id"),
                    locator["parquet"],
                    locator.get("row_group"),
                    locator.get("row_index"),
                    locator.get("read_end_sample"),
                ],
                sort_keys=True,
            )
            if fingerprint in seen_locators:
                row_indices.append(seen_locators[fingerprint])
                continue
            source = pq.ParquetFile(locator["parquet"]).read_row_group(
                locator["row_group"]
            )
            record = source.slice(locator["row_index"], 1).to_pylist()[0]
            asset = next(
                (
                    item
                    for item in record["assets"]
                    if item.get("id") == locator["asset_id"]
                ),
                None,
            )
            if asset is None:
                raise KeyError(
                    f"missing asset {locator['asset_id']} for {row['task_id']}"
                )
            audio_rows.append(
                {
                    "id": f"{row['task_id']}#{offset}",
                    "assets": [{"id": asset["id"], "flac": asset["flac"]}],
                }
            )
            row_indices.append(len(audio_rows) - 1)
            seen_locators[fingerprint] = len(audio_rows) - 1
        prompt = rewrite_locators(
            prompt, row_indices, portable_path(audio_out_path, config_mod.ROOT)
        )
        prompt = sanitize(prompt, markers) or {}
        initial_schemas = json.loads(prompt.get("initial_tools_json") or "[]")
        for name in [item["name"] for item in initial_schemas]:
            needed_tools.add(name)
        needed_tools.update(json.loads(prompt.get("discovery_scope_json") or "[]"))
        oracle = sanitize(json.loads(row["oracle_json"]), markers) or {}
        if oracle.get("expected_tool"):
            needed_tools.add(oracle["expected_tool"])
        sandbox = oracle.get("world_sandbox")
        if environments and sandbox:
            world_id, catalog_id = sandbox["environment_id"], sandbox["catalog_id"]
            world = environments["worlds"][world_id]
            needed_worlds[world_id] = world
            names = environments["catalogs"][catalog_id]
            needed_catalogs[catalog_id] = names
            for name in names:
                if name in environments["schemas"]:
                    needed_schemas[name] = environments["schemas"][name]
            for item in initial_schemas:
                needed_schemas.setdefault(item["name"], item)
            oracle["world_sandbox"] = dict(
                sandbox,
                environment_ref={
                    "path": portable_path(environments_out_path, config_mod.ROOT)
                },
            )
        task_rows.append(
            {
                "task_id": row["task_id"],
                "super_scene": row["super_scene"],
                "category": row.get("category"),
                "language": row.get("language"),
                "prompt_json": json.dumps(prompt, ensure_ascii=False),
                "oracle_json": json.dumps(oracle, ensure_ascii=False),
            }
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(task_rows), out, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(
            audio_rows,
            schema=pa.schema(
                [
                    ("id", pa.string()),
                    (
                        "assets",
                        pa.list_(
                            pa.struct([("id", pa.string()), ("flac", pa.binary())])
                        ),
                    ),
                ]
            ),
        ),
        audio_out_path,
        compression="zstd",
    )

    if environments and needed_worlds:
        session_io.write_json_atomic(
            environments_out_path,
            {
                "schemas": needed_schemas,
                "catalogs": needed_catalogs,
                "worlds": needed_worlds,
            },
        )

    by_name = {}
    for registry_path in args.registry:
        registry = json.loads(Path(registry_path).read_text())
        for tool in registry["tools"] if isinstance(registry, dict) else registry:
            if tool["name"] in by_name and by_name[tool["name"]] != tool:
                raise ValueError(f"conflicting schemas for {tool['name']}")
            by_name[tool["name"]] = tool
    missing = (
        needed_tools
        - by_name.keys()
        - needed_schemas.keys()
        - {"query", "assistant.query"}
    )
    if missing:
        raise ValueError(f"missing registry schemas: {sorted(missing)}")
    catalog = [
        {key: tool[key] for key in KEEP_TOOL_FIELDS if key in tool}
        for tool in by_name.values()
        if tool["name"] in needed_tools
    ]
    session_io.write_json_atomic(catalog_out_path, {"tools": catalog})

    summary = {
        "tasks": len(task_rows),
        "tools": len(catalog),
        "languages": sorted({row["language"] for row in task_rows if row["language"]}),
        "categories": sorted({row["category"] for row in task_rows if row["category"]}),
        "super_scenes": sorted({row["super_scene"] for row in task_rows}),
    }
    session_io.write_json_atomic(out.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
