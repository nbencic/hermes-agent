# Provider conformance matrix

Living record of what each provider's API actually accepts, and which recovery
action a structured error body maps to. Code: `agent/provider_conformance.py`.
Consumers: `agent/auxiliary_client.py` (strip-parameter retry) and
`agent/error_classifier.py` (failover reason).

**Rule: no fact without evidence.** A matrix field stays `unknown`/`None` until
something checkable establishes it. `_features()` enforces this at import time
and `tests/agent/test_provider_conformance.py::TestMatrix` enforces it per
entry. Do not fill a field from assumption or from a model's reputation.

## Feature matrix

| Provider | temperature | max_tokens field | thinking | tool calls | streaming usage | image parts |
|---|---|---|---|---|---|---|
| subq | fixed at 1 | max_tokens | always on (low/high/max) | yes | yes | unknown |
| gemini | fixed at 1 | unknown | levels (low/medium/high; MINIMAL rejected) | yes | unknown | yes |
| deepseek | free | max_tokens | effort (reasoning_content echoed) | unknown | unknown | unknown |
| lmstudio | free | max_tokens | none | unknown | unknown | unknown |

Evidence strings live next to each entry in the code (log file + session id,
recorded error body, docs URL, or `probe:` command).

## Recovery actions

Keyed by `(code, param)` first, then `code`, then HTTP status. Anything not in
the table returns `None` and the caller keeps its previous behaviour.

| Provider signal | Action | Basis |
|---|---|---|
| `unsupported_value` + `param=temperature` | strip `temperature` | recorded 400 from SubQ/Gemini ("must be 1") |
| `unsupported_value` + `param=reasoning_effort` | disable reasoning params | recorded 400 from SubQ ("thinking cannot be disabled") |
| `unsupported_parameter` | strip the named param | existing behaviour, now driven by the code |
| `unknown_parameter` | strip the named param | existing behaviour, now driven by the code |
| `rate_limit_exceeded` / HTTP 429 | retry with backoff | recorded 429 from SubQ |
| HTTP 401 | rotate credential | recorded 401 from OpenRouter |
| `model_not_found` | fall back to another model | standard OpenAI-compatible code |
| `context_length_exceeded` | compress context | standard OpenAI-compatible code |

## Logs

Every decided action logs one line:

```
provider-conformance: provider=subq status=400 type='invalid_request_error' code='unsupported_value' param='temperature' action=strip_param param='temperature' basis=...
```

Undecided shapes log at debug (`action=defer(outside table)`). Grep
`provider-conformance:` in `~/.hermes/logs/agent.log` to reconstruct why a call
was retried, stripped or aborted.

## How to extend

1. Capture the real error body (log line, request dump, or a live probe).
2. Add the matrix field and/or action-table entry with an `evidence`/`basis`
   string that a future reader can verify.
3. Add the recorded body as a fixture in `tests/agent/test_provider_conformance.py`.
4. Run `python -m pytest tests/agent/test_provider_conformance.py tests/agent/test_error_classifier.py -q -o 'addopts='`.
