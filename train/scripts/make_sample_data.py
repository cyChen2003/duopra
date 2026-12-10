#!/usr/bin/env python
"""Extract a small sample of packed sessions from a full corpus index.

The sample is what the repository ships so that the pipeline can be exercised
end to end: it keeps the gold unit-level trace (`record_json`) and the user
audio (`user_stream` FLAC). Other assets of the source corpus (teacher
references, assistant reference streams) are not needed for training and are
dropped.

Example:
    python scripts/make_sample_data.py \
        --index /path/to/DATA_INDEX.parquet \
        --out data/sample/sessions.parquet --train 16 --valid 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

OUT_FIELDS = [
    ("id", pa.string()),
    ("split", pa.string()),
    ("language", pa.string()),
    ("source_role", pa.string()),
    ("group", pa.string()),
    ("difficulty", pa.string()),
    ("decision", pa.string()),
    ("scenario", pa.string()),
    ("units", pa.int64()),
    ("raw_tokens", pa.int64()),
    ("length_cost", pa.float64()),
    ("record_sha256", pa.string()),
    ("source_record_sha256", pa.string()),
    ("record_json", pa.string()),
    (
        "assets",
        pa.list_(
            pa.struct(
                [
                    ("id", pa.string()),
                    ("role", pa.string()),
                    ("sample_rate", pa.int32()),
                    ("sha256", pa.string()),
                    ("flac", pa.large_binary()),
                ]
            )
        ),
    ),
]


def pick(rows: list[dict], count: int) -> list[dict]:
    """Deterministic, evenly spread pick inside one (split, language) cell."""
    ordered = sorted(
        rows,
        key=lambda row: (
            row.get("source_role") or "",
            row.get("difficulty") or "",
            row["id"],
        ),
    )
    if count >= len(ordered):
        return ordered
    stride = len(ordered) / count
    return [ordered[int(index * stride)] for index in range(count)]


def select_sessions(
    rows,
    train,
    valid,
    *,
    chinese_share: float = 0.70,
    task_oriented_share: float = 0.60,
):
    if train < 1 or valid < 1:
        raise ValueError("need positive train and valid counts")
    zh = round(train * float(chinese_share))
    existing = round(train * float(task_oriented_share))
    cells = {
        (l, r): [
            v
            for v in rows
            if v["split"] == "train" and v["language"] == l and v["source_role"] == r
        ]
        for l in ("zh", "en")
        for r in ("existing", "retention")
    }
    # Enforce the two marginal quotas without assuming independence within cells.
    low = max(
        0,
        zh - len(cells["zh", "retention"]),
        existing - len(cells["en", "existing"]),
        zh + existing - train,
    )
    high = min(
        zh,
        existing,
        len(cells["zh", "existing"]),
        len(cells["en", "retention"]) + zh + existing - train,
    )
    if low > high:
        raise ValueError(
            "insufficient unique sessions for the requested language/role mix"
        )
    both = min(high, max(low, round(zh * existing / train)))
    amounts = [both, zh - both, existing - both, train - zh - existing + both]
    result = [v for cell, n in zip(cells.values(), amounts) if n for v in pick(cell, n)]
    heldout = [
        v for v in rows if v["split"] == "valid" and v["language"] in ("en", "zh")
    ]
    if valid > len(heldout):
        raise ValueError("not enough held-out sessions")
    result += pick(heldout, valid)
    if len({v["id"] for v in result}) != train + valid:
        raise ValueError("duplicate session or split leakage")
    return result


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from duopra import config as config_mod
    from duopra.data import sessions as session_io

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--index", required=True, help="corpus index parquet")
    parser.add_argument("--out", default=None)
    parser.add_argument("--train", type=int, default=None)
    parser.add_argument("--valid", type=int, default=None)
    parser.add_argument("--languages", default="zh,en")
    args = parser.parse_args()

    cfg = config_mod.load(args.config)
    ratios = cfg["data"].get("sample_ratios") or {}
    train_count = int(
        args.train
        if args.train is not None
        else ratios.get("default_train_sessions", 16)
    )
    valid_count = int(
        args.valid
        if args.valid is not None
        else ratios.get("default_valid_sessions", 4)
    )

    index_rows = pq.read_table(args.index).to_pylist()
    languages = [item for item in args.languages.split(",") if item]
    if set(languages) != {"en", "zh"}:
        parser.error("this recipe requires zh and en")
    selected = select_sessions(
        index_rows,
        train_count,
        valid_count,
        chinese_share=float(ratios.get("chinese_share", 0.70)),
        task_oriented_share=float(ratios.get("task_oriented_share", 0.60)),
    )

    out_rows = []
    for row in selected:
        source = pq.ParquetFile(row["parquet"]).read_row_group(row["row_group"])
        record = source.slice(row["row_index"], 1).to_pylist()[0]
        if record["id"] != row["id"]:
            raise ValueError(f"index/source mismatch for {row['id']}")
        assets = [
            asset for asset in record["assets"] if asset.get("id") == "user_stream"
        ]
        if not assets:
            raise ValueError(f"{row['id']} has no user_stream asset")
        units = int(row.get("units") or 0)
        raw_tokens = int(row.get("raw_tokens") or 0)
        length_cost = row.get("length_cost")
        if length_cost is None:
            length_cost = units**2 + raw_tokens * units
        # Keep only what training needs: the gold unit-level trace. Everything
        # else in the source record (provenance, QC, internal paths) is dropped.
        full = json.loads(record["record_json"])
        trimmed = {"trace": full["trace"]}
        if "version" in full:
            trimmed["version"] = full["version"]
        trimmed_json = json.dumps(trimmed, ensure_ascii=False, sort_keys=True)
        out_rows.append(
            {
                "id": row["id"],
                "split": row["split"],
                "language": row["language"],
                "source_role": row.get("source_role") or "existing",
                "group": row.get("group") or row["id"],
                "difficulty": row.get("difficulty") or "legacy",
                "decision": row.get("decision"),
                "scenario": row.get("scenario"),
                "units": units,
                "raw_tokens": raw_tokens,
                "length_cost": float(length_cost),
                "record_sha256": hashlib.sha256(trimmed_json.encode()).hexdigest(),
                "source_record_sha256": row["record_sha256"],
                "record_json": trimmed_json,
                "assets": assets,
            }
        )

    out = Path(args.out or cfg["data"]["sessions"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(out_rows, schema=pa.schema(OUT_FIELDS))
    pq.write_table(table, out, compression="zstd")
    summary = {
        "sessions": len(out_rows),
        "train": sum(row["split"] == "train" for row in out_rows),
        "valid": sum(row["split"] == "valid" for row in out_rows),
        "languages": sorted({row["language"] for row in out_rows}),
        "source_roles": sorted({row["source_role"] for row in out_rows}),
        "units": sum(row["units"] for row in out_rows),
    }
    session_io.write_json_atomic(out.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
