# pangram-fit, module interface contract (v1)

> Note: this is a working design artifact preserved from development. It refers to
> internal planning docs (`STATUS.md`, `PLAN.md`) that were not included in this
> public snapshot. `SCHEMA.md`, `CONTRACT.md`, and the source remain the source of
> truth for the shipped interface.

This file freezes the public API so modules built in parallel compose without
integration drift. It wins for *signatures*.

## Scope (V1)
GENERIC humanizer/stylizer for ANY text, **not** a personal-style model. No embedded
LLM. The calling agent is the rewriter; this package is its deterministic fitness
function + truth-gate.

## Ground rules
- Package: `src/pangram_fit/` (src layout; import as `pangram_fit`). **Zero runtime
  deps**, stdlib only (notably `urllib`, not `requests`, not `pangram-sdk`).
- Tests: `pytest`, in `tests/`, against `tests/fixtures/probe_*.json`. Offline by
  default (no network in unit tests, stub/monkeypatch the HTTP call).
- Python ≥ 3.9. Use `from __future__ import annotations`.

## Already written, DO NOT MODIFY
- `_envelope.py`: `SCHEMA`, `ExitCode`, `emit`, `ok_envelope`, `err_envelope`
  `read_stdin_text`, and exceptions `PangramFitError / BadUsage / AuthError /
  TransportError / SchemaError / TruthRequired` (each carries `.exit_code`).
- `__init__.py`.

## Wire contract
Every CLI subcommand emits exactly one JSON object via `emit(...)` and returns an
`ExitCode`. Success → `ok_envelope(**fields)`. Failure → `err_envelope(code, msg, **fields)`.
Exit codes: `0` OK · `2` BAD_USAGE · `3` AUTH · `4` TRANSPORT · `5` UNVERIFIED_SCHEMA ·
`6` TRUTH_REQUIRED.

**One human-facing exception:** `--help`/`-h` (and the bare/invalid-subcommand argparse
usage error) prints argparse text to stdout/stderr, not a JSON envelope. This is the single
deliberate carve-out (Codex steelman SHOULD-6: document, don't mangle help into JSON). Every
*data* path, every subcommand that does work, still emits exactly one JSON object; a test
asserts this. Machine callers should never pass `--help`.

---

## `pangram_client.py`, owner: PARSER/CLIENT agent
Build the parser against `tests/fixtures/probe_*.json` and `SCHEMA.md`. Tolerant:
require only `prediction_short`, `fraction_ai`, `windows`; tolerate extra/missing
optional fields and version drift (`version` like `"3.3.2"`).

```python
@dataclass(frozen=True)
class Window:
    text: str; label: str; ai_assistance_score: float; confidence: str
    start_index: int; end_index: int; word_count: int; token_length: int

@dataclass(frozen=True)
class PangramResult:
    raw: dict                 # the untouched response dict
    prediction_short: str     # "AI" | "Human"
    fraction_ai: float
    fraction_ai_assisted: float
    fraction_human: float
    windows: list[Window]
    version: str | None
    @property
    def is_ai(self) -> bool: ...                 # prediction_short == "AI"
    @property
    def experimental_score(self) -> float: ...   # fraction_ai + 0.5*fraction_ai_assisted

def parse_response(data: dict) -> PangramResult: ...
    # raises SchemaError if required fields absent. Missing optional fractions -> 0.0.

class PangramClient:
    def __init__(self, api_key: str, *, endpoint: str = "https://text.api.pangram.com/v3"
                 timeout: float = 45.0): ...
    def score(self, text: str) -> PangramResult: ...
        # POST {"text": text}, header x-api-key. stdlib urllib only.
        # 401 -> AuthError ; network/5xx/timeout -> TransportError ; bad shape -> SchemaError.
```

## `linter.py`, owner: LINTER agent
Advisory ONLY. No aggregate `tell_count` objective. Every hint carries
`gradient_trusted=False` (until eval harness §6.5 proves a rule). Per-rule
disable/config via `config`. Spans are `[start, end]` char offsets into the input.

```python
@dataclass
class Hint:
    tell: str; severity: str            # "low" default
    spans: list[list[int]]; advice: str
    gradient_trusted: bool = False
    def to_dict(self) -> dict: ...

RULES: dict[str, Callable]   # name -> rule fn(text) -> list[span]

def lint(text: str, config: dict | None = None) -> list[Hint]: ...
    # config = {"disabled": ["em_dash_overuse", ...], "severity": {...}}
```
Implement ~11 mechanical rules from `dating-profile-lab/01-research/pangram-sdk.md` §7:
em_dash_overuse, not_just_x_but_y, rule_of_three, linkedin_diction
(delve/tapestry/testament/navigate/journey/realm/elevate/unlock/embark)
empty_intensifiers, hedging_density, connective_glue, generic_positivity
emoji_as_structure, contraction_absence, i_love_stacking. Keep each rule a small
pure function so it is independently testable and configurable.

## `claims_diff.py`, owner: CLAIMS agent
**Generic truth-gate: the SOURCE text is its own allowlist.** A claim present in
`revised` but absent from `source` (and absent from optional `facts`) is unsupported.

```python
def claims_diff(source: str, revised: str, facts: dict | None = None) -> dict: ...
    # returns {
    #   "new_claims": [{"text": str, "type": str, "in_source": bool
    #                   "in_facts": bool, "spans": [[s,e]]}]
    #   "truth_required": bool   # True if any new_claim is unsupported
    # }
```
Detect net-new: proper nouns, numbers, dates/times, quantities, URLs/handles
locations, and first-person episodic predicates. `in_source` is a normalized
containment check (case/whitespace-insensitive; numbers compared by value). `facts`
is optional/additive (V2 personal use); when None, only the source allowlists.

## `ledger.py`, owner: LEDGER agent
JSONL. **Hashes + metrics by default**; full text only with `log_text=True`.

```python
class Ledger:
    def __init__(self, path: str | pathlib.Path): ...
    def append(self, record: dict, *, text: str | None = None, log_text: bool = False) -> dict: ...
        # always stores input_sha256 (of text if given); stores "text" only if log_text.
        # stamps an ISO timestamp from the provided clock arg or time.time() (caller clock).
    def totals(self, run_id: str) -> dict: ...   # {"credits": int, "iters": int}
    def records(self, run_id: str | None = None) -> list[dict]: ...
```

## `eval_harness.py`, §6.5 linter-gradient validation (added 2026-06-26)
**Pure + offline** (stdlib + the offline linter only). Generates the verdict on
which linter rules have earned `gradient_trusted=True`; does NOT itself consume
it (the linter wiring is a deliberate later step). Paid scoring lives in the
`eval` CLI command, which feeds this module `(density, score)` pairs.

```python
RULES_VALIDATED_SCHEMA = "pangram-fit/rules-validated/1"
DEFAULT_MIN_R = 0.3
DEFAULT_MIN_SUPPORT = 3

def rule_densities(text: str, config: dict | None = None) -> dict: ...
    # {rule: hits-per-100-words} for EVERY linter rule (zero-filled).
def correlate_rules(samples: list) -> dict: ...
    # samples: [{"densities": {rule: float}, "score": float}]
    # -> {rule: {"r": float|None, "n", "support", "direction"}}  (Pearson; None if undefined)
def decide_gradient_trust(correlations, min_r=DEFAULT_MIN_R, min_support=DEFAULT_MIN_SUPPORT) -> dict: ...
    # promote iff r is defined, >0, >= min_r AND support >= min_support. -> {rule: {"gradient_trusted", "reason"}}
def build_rules_validated(correlations, decisions, *, n, min_r, min_support, source=None) -> dict: ...
```
A rule earns trust ONLY on a positive correlation (tell density predicts a
higher AI-score) with enough support, the conservative direction.

## `cli.py`, owner: INTEGRATE agent (after the four modules above exist)
`argparse` dispatch. `main(argv=None) -> int`. Subcommands (PLAN.md §5):
`lint`, `score`, `segments`, `claims-diff`, `step`, `envcheck`, `schema-probe`
`auth-probe`, `calibrate`, `eval` (PLAN §6.5 harness, `eval_harness.py`)
`version`. `-` means read stdin via `read_stdin_text()`.
API key from `PANGRAM_API_KEY` env first, then macOS Keychain service
`pangram-fit` fallback (never an arg). Wrap command bodies in
`try/except PangramFitError` → `emit(err_envelope(e.exit_code, str(e)))` →
`return int(e.exit_code)`. `score`/`segments` print `raw` fields first; any
composite only under `experimental_score`. `envcheck` makes NO paid calls and
reports key presence/source without emitting secret material.
