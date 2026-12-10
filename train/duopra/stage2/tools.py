"""Sandbox tool runtime: catalogue, validation, simulated execution, visibility.

The policy is the one the model was trained on: tools are exposed through
`<backend>` observations, an initially visible subset can be extended with the
private `select` action, and a `call` is validated against the tool's JSON
schema before it is executed. Domain tools are simulated — results are derived
from the tool's documented `returns` schema and its example, never from a live
service — and the backend model is exposed as one more tool, `query(task)`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

PROTOCOL_VERSION = "tool-ood"
RESULT_SOURCE = "synthetic_sandbox_not_live_api"
BACKEND_TOOL = "query"
SCHEMA_KEYS = (
    "description",
    "excluded",
    "name",
    "parameters",
    "read_only",
    "returns",
    "version",
)

TOOL_POLICY = (
    "Use your own ability for requests needing no external information. For an external lookup, "
    "call only a suitable currently visible tool. If none is visible, use the private select "
    "operation with the heard user intent. Read the returned schemas: a candidate is not proof that "
    "it can do the task. Call only a matching schema, using arguments from heard user context or "
    "completed tool results. Ask only for genuinely missing required arguments. If no suitable tool "
    "is found, say that the requested lookup cannot currently be completed; do not invent a tool, "
    "result, or substitute a different capability. At most two meaningful discovery queries per "
    "unchanged request. Answer from a tool only after its result arrives. Keep delegate JSON and "
    "backend metadata private and out of speech. Keep receiving user audio during private "
    "generation and honor a new stop or revised request."
)


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    returns: dict
    excluded: str = ""
    version: str = "1"
    read_only: bool = True
    domain: str = ""
    requires_session_authorization: bool = False
    example: dict = field(default_factory=dict)

    def documentation(self) -> dict:
        return {
            "description": self.description,
            "excluded": self.excluded,
            "name": self.name,
            "parameters": self.parameters,
            "read_only": self.read_only,
            "returns": self.returns,
            "version": self.version,
        }

    def terms(self) -> set[str]:
        text = " ".join(
            [self.name.replace(".", " "), self.description, self.excluded, self.domain]
        ).lower()
        return {token for token in re.split(r"[^0-9a-z\u4e00-\u9fff]+", text) if token}


def spec_from_dict(item: dict) -> ToolSpec:
    """Build a spec from a schema dict (registry entry, task tool or environment schema)."""
    return ToolSpec(
        name=item["name"],
        description=item.get("description", ""),
        parameters=item.get("parameters", {}),
        returns=item.get("returns", {}),
        excluded=item.get("excluded", ""),
        version=str(item.get("version", "1")),
        read_only=bool(item.get("read_only", True)),
        domain=item.get("domain", ""),
        requires_session_authorization=bool(
            item.get("requires_session_authorization", False)
        ),
        example=item.get("example", {}) or {},
    )


def load_catalog(path) -> dict[str, ToolSpec]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tools = payload["tools"] if isinstance(payload, dict) else payload
    catalog = {item["name"]: spec_from_dict(item) for item in tools}
    if not catalog:
        raise ValueError("empty tool catalogue")
    return catalog


def catalog_sha256(catalog: dict[str, ToolSpec]) -> str:
    payload = json.dumps(
        [catalog[name].documentation() for name in sorted(catalog)],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# ------------------------------------------------------------------ validation
def validate(value, schema: dict, path: str = "arguments") -> None:
    """Validate against the JSON-schema subset the tool schemas actually use."""
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise ToolError("schema_type", f"{path} must be an object")
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ToolError("schema_required", f"{path}.{key} is required")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    raise ToolError("schema_additional", f"{path}.{key} is not allowed")
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f"{path}.{key}")
        return
    if expected == "array":
        if not isinstance(value, list):
            raise ToolError("schema_type", f"{path} must be an array")
        for index, item in enumerate(value):
            validate(item, schema.get("items", {}), f"{path}[{index}]")
        return
    if expected == "string":
        if not isinstance(value, str):
            raise ToolError("schema_type", f"{path} must be a string")
        if len(value.strip()) < schema.get("minLength", 0):
            raise ToolError("schema_empty", f"{path} cannot be empty")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolError("schema_enum", f"{path} must match a listed value")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            raise ToolError(
                "schema_pattern", f"{path} does not match its documented format"
            )
        if schema.get("format") == "date":
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise ToolError(
                    "invalid_date", f"{path} must be a real YYYY-MM-DD date"
                ) from exc
        return
    if expected == "integer":
        if type(value) is not int:
            raise ToolError("schema_type", f"{path} must be an integer")
    elif expected == "number":
        if type(value) not in (int, float):
            raise ToolError("schema_type", f"{path} must be a number")
    elif expected == "boolean":
        if type(value) is not bool:
            raise ToolError("schema_type", f"{path} must be a boolean")
    if type(value) in (int, float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolError("schema_range", f"{path} is below the allowed range")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolError("schema_range", f"{path} is above the allowed range")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("schema_enum", f"{path} must match a listed value")


# ------------------------------------------------------------------ simulation
class SimulatedExecutor:
    """Deterministic stand-in for a domain tool.

    The result is derived from the tool's `returns` schema and its documented
    example, perturbed by a seed derived from the call itself so that the same
    call always yields the same result inside one episode.
    """

    def __init__(self, catalog: dict[str, ToolSpec], *, seed: int = 641):
        self.catalog = catalog
        self.seed = int(seed)

    def _rng(self, name: str, arguments: dict):
        import random

        payload = json.dumps(
            [name, arguments], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(f"{self.seed}:{payload}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _fill(self, schema: dict, rng, example=None):
        if example is not None and _matches(example, schema):
            return example
        expected = schema.get("type")
        if expected == "object":
            out = {}
            properties = schema.get("properties", {})
            for key in schema.get("required", list(properties)):
                if key in properties:
                    out[key] = self._fill(properties[key], rng)
            return out
        if expected == "array":
            item = schema.get("items", {})
            return [
                self._fill(item, rng) for _ in range(max(1, schema.get("minItems", 1)))
            ]
        if expected == "boolean":
            return bool(rng.getrandbits(1))
        if expected == "integer":
            low = int(schema.get("minimum", 0))
            high = int(schema.get("maximum", low + 9))
            return rng.randint(low, max(low, high))
        if expected == "number":
            low = float(schema.get("minimum", 0.0))
            high = float(schema.get("maximum", low + 1.0))
            return round(rng.uniform(low, max(low, high)), 2)
        if expected == "string":
            if "enum" in schema:
                return schema["enum"][rng.randrange(len(schema["enum"]))]
            if schema.get("format") == "date":
                return (
                    date(2026, 1, 1) + timedelta(days=rng.randrange(0, 365))
                ).isoformat()
            return f"value-{rng.randrange(1000, 9999)}"
        return None

    def execute(self, name: str, arguments: dict) -> dict:
        spec = self.catalog.get(name)
        if spec is None:
            raise ToolError("unknown_tool", f"unknown tool: {name}")
        validate(arguments, spec.parameters)
        rng = self._rng(name, arguments)
        example = (spec.example or {}).get("result")
        result = self._fill(spec.returns, rng, example)
        if spec.returns:
            validate(result, spec.returns, path="result")
        return result


class WorldExecutor:
    """Executor backed by an environment's recorded fixtures.

    Stage-2b tasks run in an isolated world: the tool catalogue is scoped to that
    world and a call only succeeds when the world actually holds a record for
    those arguments. Anything else is reported as an error observation instead of
    being invented.
    """

    def __init__(self, catalog: dict[str, ToolSpec], records: list[dict]):
        self.catalog = catalog
        self.records = list(records)
        self.place_aliases = {}
        for record in self.records:
            for field, value in record["arguments"].items():
                if (
                    not isinstance(value, str)
                    or "district" not in field.casefold()
                    or re.search(r"\d", value)
                ):
                    continue
                full = value.strip().casefold()
                m = re.fullmatch(
                    r"(.+) in (?:shanghai|beijing|hangzhou|nanjing|wuhan|tianjin|guangzhou|shenzhen)",
                    full,
                )
                if m:
                    self.place_aliases.setdefault(
                        (record["tool"], field, m[1]), set()
                    ).add(full)
        self._index = {}
        for record in self.records:
            key = json.dumps(
                [record["tool"], _canonical_arguments(record.get("arguments") or {})],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self._index[key] = record
        self._attempts = {}

    def execute(self, name: str, arguments: dict) -> dict:
        spec = self.catalog.get(name)
        if spec is None:
            raise ToolError("unknown_tool", f"unknown tool: {name}")
        record = self.resolve_record(name, arguments)
        key = json.dumps(
            [name, _canonical_arguments(record["arguments"])], sort_keys=True
        )
        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        if record.get("always_error") or (record.get("fail_first") and attempt == 0):
            raise ToolError(
                "temporary_service_failure",
                "The requested service could not complete this lookup.",
            )
        return record["result"]

    def resolve_record(self, name, arguments):
        spec = self.catalog[name]
        validate(arguments, spec.parameters)
        business = _canonical_arguments(arguments)
        exact = json.dumps(
            [name, business], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        if exact in self._index:
            return self._index[exact]
        properties = spec.parameters.get("properties", {})
        for field, value in list(business.items()):
            if (
                field not in spec.parameters.get("required", [])
                and field in properties
                and (
                    "default" in properties[field]
                    and properties[field]["default"] == arguments[field]
                )
            ):
                del business[field]
                continue
            if isinstance(value, str):
                candidates = self.place_aliases.get((name, field, value), set())
                if len(candidates) == 1:
                    business[field] = next(iter(candidates))
        key = json.dumps(
            [name, business],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if key not in self._index:
            raise ToolError(
                "no_world_record", "this world holds no record for those arguments"
            )
        return self._index[key]


def _canonical_arguments(arguments: dict) -> dict:
    out = {}
    for key, value in sorted(arguments.items()):
        out[key] = value.strip().casefold() if isinstance(value, str) else value
    return out


def _matches(value, schema: dict) -> bool:
    try:
        validate(value, schema)
        return True
    except ToolError:
        return False


# ------------------------------------------------------------------ session
class ToolSession:
    """One episode's view of the tool world."""

    def __init__(
        self,
        catalog: dict[str, ToolSpec],
        *,
        executor: SimulatedExecutor,
        initial_tools: list[str],
        top_k: int = 3,
        max_calls: int = 8,
        backend=None,
        personal_authorized: bool = False,
        session_id: str = "",
        protocol_version: str = PROTOCOL_VERSION,
    ):
        self.catalog = catalog
        self.executor = executor
        self.top_k = int(top_k)
        self.max_calls = int(max_calls)
        self.backend = backend
        self.personal_authorized = bool(personal_authorized)
        self.session_id = session_id
        self.protocol_version = protocol_version
        self.visible: set[str] = set()
        self.calls: list[dict] = []
        self.discovery_queries: list[str] = []
        self.registry_sha256 = catalog_sha256(catalog)
        self.expose(initial_tools)

    # -- visibility ------------------------------------------------------
    def expose(self, names) -> list[str]:
        added = []
        for name in names:
            if name == BACKEND_TOOL or name in self.catalog:
                if name not in self.visible:
                    self.visible.add(name)
                    added.append(name)
        return added

    def _schema_of(self, name: str) -> dict:
        if name == BACKEND_TOOL:
            return {
                "description": "Delegate a self-contained natural-language task to the backend "
                "model, which executes it with its own tools.",
                "excluded": "not for requests you can answer yourself",
                "name": BACKEND_TOOL,
                "parameters": {
                    "type": "object",
                    "properties": {"task": {"type": "string", "minLength": 1}},
                    "required": ["task"],
                    "additionalProperties": False,
                },
                "read_only": True,
                "returns": {"type": "object"},
                "version": "1",
            }
        return self.catalog[name].documentation()

    def tools_observation(self, names: list[str] | None = None) -> str:
        selected = sorted(self.visible if names is None else names)
        payload = {
            "personal_authorized": self.personal_authorized,
            "protocol_version": self.protocol_version,
            "tool_policy": TOOL_POLICY,
            "tools": [self._schema_of(name) for name in selected],
        }
        return (
            "<backend>"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
            + "</backend>"
        )

    # -- actions ---------------------------------------------------------
    def discover(self, query: str, top_k: int | None = None) -> list[str]:
        """Lexical retrieval over the catalogue, restricted to the episode scope."""
        terms = {
            token
            for token in re.split(r"[^0-9a-z\u4e00-\u9fff]+", (query or "").lower())
            if token
        }
        scored = []
        for name, spec in self.catalog.items():
            overlap = len(terms & spec.terms())
            if overlap:
                scored.append((overlap, name))
        scored.sort(key=lambda item: (-item[0], item[1]))
        limit = self.top_k if top_k is None else int(top_k)
        return [name for _, name in scored[:limit]]

    def select(self, query: str) -> dict:
        self.discovery_queries.append(query)
        names = [name for name in self.discover(query) if name not in self.visible]
        self.expose(names)
        return {
            "op": "select",
            "query": query,
            "exposed": names,
            "observation": self.tools_observation(sorted(self.visible)),
        }

    def call(self, name: str, arguments: dict, call_id: str) -> dict:
        if len(self.calls) >= self.max_calls:
            raise ToolError("call_budget", "the episode call budget is exhausted")
        if name not in self.visible:
            raise ToolError("not_visible", f"{name} is not currently visible")
        if name == BACKEND_TOOL:
            if self.backend is None:
                raise ConnectionError("backend unavailable: candidate cannot be scored")
            if hasattr(self.backend, "execute_task"):
                result = self.backend.execute_task(
                    arguments["task"],
                    executor=self.executor,
                    personal_authorized=self.personal_authorized,
                    max_calls=self.max_calls,
                )
            else:
                result = {
                    "backend_answer": self.backend.run(arguments["task"])[
                        "backend_answer"
                    ]
                }
        else:
            spec = self.catalog[name]
            if spec.requires_session_authorization and not self.personal_authorized:
                raise ToolError(
                    "authorization", f"{name} requires session authorization"
                )
            result = self.executor.execute(name, arguments)
        record = {
            "op": "call",
            "tool": name,
            "arguments": arguments,
            "call_id": call_id,
            "result": result,
        }
        if name != BACKEND_TOOL and isinstance(self.executor, WorldExecutor):
            record["resolved_arguments"] = self.executor.resolve_record(
                name, arguments
            )["arguments"]
        self.calls.append(record)
        payload = {
            "call_id": call_id,
            "payload": {
                "registry_sha256": self.registry_sha256,
                "result": result,
                "source": RESULT_SOURCE,
            },
        }
        record["observation"] = (
            "<backend>"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
            + "</backend>"
        )
        return record

    def submit(self, action: dict) -> dict:
        """Dispatch one parsed private action."""
        op = action.get("op")
        if op == "call":
            name = action.get("tool") or action.get("name")
            if not isinstance(name, str) or not isinstance(
                action.get("arguments"), dict
            ):
                raise ToolError(
                    "schema_type", "call requires a tool name and an arguments object"
                )
            if name == BACKEND_TOOL:
                validate(action["arguments"], self._schema_of(name)["parameters"])
        if op == "select" and not isinstance(
            action.get("query") or action.get("intent"), str
        ):
            raise ToolError("schema_type", "select requires a query string")
        if op == "select":
            return self.select(action.get("query") or action.get("intent") or "")
        if op == "call":
            return self.call(
                action.get("tool") or action.get("name") or "",
                action.get("arguments") or {},
                action.get("call_id") or "c1",
            )
        if op == "cancel":
            return {"op": "cancel", "call_id": action.get("call_id")}
        raise ToolError("unknown_op", f"unsupported private action: {op}")
