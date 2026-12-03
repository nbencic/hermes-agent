"""A session's model and provider are its own.

Regression tests for the "error from one session is shown in another one"
reports (2026-12-01/02).  A DeepSeek conversation showed Z.AI errors because
its stored row named a model but no provider, and resume paired that model
with the *global default* provider — whatever another chat last made it.
Every path that let a session pick up global state instead of its own is
pinned here: resume, the first-message row stamp, the deferred agent build,
branching, and the rows the agent itself creates.
"""

import json
import threading
import types

import pytest

from tui_gateway import server


class _RowDB:
    def __init__(self, rows=None):
        self.rows = rows or {}
        self.updates = []
        self.created = []

    def get_session(self, sid):
        row = self.rows.get(sid)
        return dict(row) if row else None

    def update_session_meta(self, sid, config_json, model=None):
        self.updates.append((sid, json.loads(config_json), model))

    def create_session(self, key, **kwargs):
        self.created.append((key, kwargs))
        return key


@pytest.fixture(autouse=True)
def _default_is_zai(monkeypatch):
    """The global default is another provider entirely, as in the incident."""
    monkeypatch.setattr(server, "_config_model_target", lambda: ("glm-5.3", "zai"))
    monkeypatch.setattr(server, "_resolve_model", lambda: "glm-5.3")


def _no_catalog(monkeypatch):
    import hermes_cli.models as models

    def _boom(*_a, **_k):
        raise AssertionError("static catalog must not be consulted here")

    monkeypatch.setattr(models, "static_catalog_owner_if_foreign", _boom)


# ── resume: stored model without a provider ─────────────────────────────


def test_resume_takes_provider_from_compression_parent(monkeypatch):
    """The exact incident: a continuation row with a model and nothing else."""
    _no_catalog(monkeypatch)
    db = _RowDB({
        "parent": {"id": "parent", "model": "deepseek-v4-pro", "billing_provider": "deepseek"},
    })
    row = {"id": "child", "model": "deepseek-v4-pro", "parent_session_id": "parent"}

    overrides = server._stored_session_runtime_overrides(row, db=db)

    assert overrides["model_override"]["model"] == "deepseek-v4-pro"
    assert overrides["model_override"]["provider"] == "deepseek"
    assert overrides["provider_override"] == "deepseek"


def test_resume_inherits_explicit_endpoint_from_parent(monkeypatch):
    _no_catalog(monkeypatch)
    db = _RowDB({
        "parent": {
            "id": "parent",
            "model": "local-model",
            "billing_provider": "custom",
            "model_config": json.dumps({
                "model": "local-model",
                "provider": "custom:lm-studio",
                "base_url": "http://127.0.0.1:1234/v1",
                "api_mode": "chat_completions",
            }),
        },
    })
    row = {"id": "child", "model": "local-model", "parent_session_id": "parent"}

    override = server._stored_session_runtime_overrides(row, db=db)["model_override"]

    assert override == {
        "model": "local-model",
        "provider": "custom:lm-studio",
        "base_url": "http://127.0.0.1:1234/v1",
        "api_mode": "chat_completions",
    }


def test_resume_walks_past_provider_less_ancestors(monkeypatch):
    _no_catalog(monkeypatch)
    db = _RowDB({
        "mid": {"id": "mid", "model": "m", "parent_session_id": "root"},
        "root": {"id": "root", "model": "m", "billing_provider": "deepseek"},
    })
    row = {"id": "child", "model": "m", "parent_session_id": "mid"}

    assert server._stored_session_runtime_overrides(row, db=db)["provider_override"] == "deepseek"


def test_lineage_stops_where_the_model_changed(monkeypatch):
    """An ancestor that ran a different model says nothing about this one."""
    import hermes_cli.models as models

    monkeypatch.setattr(models, "static_catalog_owner_if_foreign", lambda *_a: None)
    db = _RowDB({
        "parent": {"id": "parent", "model": "other-model", "billing_provider": "deepseek"},
    })
    row = {"id": "child", "model": "m", "parent_session_id": "parent"}

    overrides = server._stored_session_runtime_overrides(row, db=db)

    assert "provider_override" not in overrides
    assert overrides["model_override"]["provider"] is None


def test_lineage_walk_survives_a_cycle(monkeypatch):
    import hermes_cli.models as models

    monkeypatch.setattr(models, "static_catalog_owner_if_foreign", lambda *_a: None)
    db = _RowDB({
        "a": {"id": "a", "model": "m", "parent_session_id": "b"},
        "b": {"id": "b", "model": "m", "parent_session_id": "a"},
    })

    overrides = server._stored_session_runtime_overrides(db.get_session("a"), db=db)

    assert overrides["model_override"]["provider"] is None


def test_parentless_row_uses_catalog_owner_when_default_is_foreign(monkeypatch):
    import hermes_cli.models as models
    import hermes_cli.runtime_provider as runtime_provider

    seen = {}

    def _owner(model, provider):
        seen["args"] = (model, provider)
        return "deepseek"

    monkeypatch.setattr(models, "static_catalog_owner_if_foreign", _owner)
    monkeypatch.setattr(
        runtime_provider,
        "resolve_runtime_provider",
        lambda **_k: {"provider": "deepseek", "api_key": "sk-test"},
    )

    overrides = server._stored_session_runtime_overrides({"id": "s", "model": "deepseek-v4-pro"})

    assert seen["args"] == ("deepseek-v4-pro", "zai")
    assert overrides["provider_override"] == "deepseek"


def test_catalog_owner_ignored_without_credentials(monkeypatch):
    import hermes_cli.models as models
    import hermes_cli.runtime_provider as runtime_provider

    monkeypatch.setattr(models, "static_catalog_owner_if_foreign", lambda *_a: "deepseek")
    monkeypatch.setattr(
        runtime_provider,
        "resolve_runtime_provider",
        lambda **_k: {"provider": "deepseek", "api_key": ""},
    )

    overrides = server._stored_session_runtime_overrides({"id": "s", "model": "deepseek-v4-pro"})

    assert "provider_override" not in overrides


@pytest.mark.parametrize("bucket", ["custom", "openrouter", "auto"])
def test_catalog_not_consulted_when_row_names_a_billing_bucket(monkeypatch, bucket):
    """A bare bucket still says where the session ran; do not guess past it."""
    _no_catalog(monkeypatch)

    overrides = server._stored_session_runtime_overrides(
        {"id": "s", "model": "deepseek-v4-pro", "billing_provider": bucket}
    )

    assert "provider_override" not in overrides


def test_known_provider_is_never_second_guessed(monkeypatch):
    _no_catalog(monkeypatch)
    db = _RowDB({"parent": {"id": "parent", "model": "m", "billing_provider": "deepseek"}})
    row = {
        "id": "child",
        "model": "m",
        "billing_provider": "anthropic",
        "parent_session_id": "parent",
    }

    assert server._stored_session_runtime_overrides(row, db=db)["provider_override"] == "anthropic"


def test_session_resume_hands_the_db_to_the_restore(monkeypatch):
    """End to end through session.resume: the child resumes on its parent's provider."""
    captured = {}

    class _DB(_RowDB):
        def reopen_session(self, target):
            pass

        def get_messages_as_conversation(self, target, include_ancestors=False):
            return [{"role": "user", "content": "hello"}]

    db = _DB({
        "child": {"id": "child", "model": "deepseek-v4-pro", "parent_session_id": "parent"},
        "parent": {"id": "parent", "model": "deepseek-v4-pro", "billing_provider": "deepseek"},
    })

    def fake_make_agent(sid, key, session_id=None, session_db=None, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(model="deepseek-v4-pro", provider="deepseek")

    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_set_session_context", lambda target: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda tokens: None)
    monkeypatch.setattr(server, "_make_agent", fake_make_agent)
    monkeypatch.setattr(server, "_session_info", lambda agent, *a: {"provider": agent.provider})
    monkeypatch.setattr(
        server,
        "_init_session",
        lambda sid, key, agent, history, cols=80, **_k: server._sessions.__setitem__(
            sid, {"agent": agent, "session_key": key}
        ),
    )
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.resume", "params": {"session_id": "child"}}
        )
        assert "error" not in resp, resp
        assert captured["model_override"]["provider"] == "deepseek"
        assert captured["provider_override"] == "deepseek"
    finally:
        server._sessions.clear()


# ── first-message row stamp ─────────────────────────────────────────────


def test_first_message_row_records_the_pinned_model_not_the_default(monkeypatch):
    db = _RowDB()
    monkeypatch.setattr(server, "_get_db", lambda: db)
    session = {
        "session_key": "k1",
        "model_override": {
            "model": "deepseek-flash",
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-must-not-be-stored",
            "api_mode": "chat_completions",
        },
    }

    server._ensure_session_db_row(session)

    (key, kwargs), = db.created
    assert key == "k1"
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["model_config"] == {
        "model": "deepseek-flash",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "api_mode": "chat_completions",
    }
    assert "sk-must-not-be-stored" not in json.dumps(kwargs)


def test_first_message_row_prefers_the_live_agent(monkeypatch):
    db = _RowDB()
    monkeypatch.setattr(server, "_get_db", lambda: db)
    agent = types.SimpleNamespace(
        model="deepseek-flash", provider="deepseek", base_url="https://api.deepseek.com/v1", api_mode=""
    )

    server._ensure_session_db_row({"session_key": "k1", "agent": agent, "model_override": None})

    (_key, kwargs), = db.created
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["model_config"]["provider"] == "deepseek"


def test_first_message_row_for_unpinned_session_records_default_pair(monkeypatch):
    db = _RowDB()
    monkeypatch.setattr(server, "_get_db", lambda: db)

    server._ensure_session_db_row({"session_key": "k1"})

    (_key, kwargs), = db.created
    assert kwargs["model"] == "glm-5.3"
    assert kwargs["model_config"] == {"model": "glm-5.3", "provider": "zai"}


# ── deferred agent build ────────────────────────────────────────────────


def _stub_build(monkeypatch, make_agent):
    import tools.approval as approval

    monkeypatch.setattr(server, "_make_agent", make_agent)
    monkeypatch.setattr(server, "_SlashWorker", lambda key, model: types.SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(server, "_attach_worker", lambda *_a: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *_r: {})
    monkeypatch.setattr(server, "_probe_config_health", lambda _c: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_start_notification_poller", lambda *_a: None)
    monkeypatch.setattr(server, "_notify_session_boundary", lambda *_a: None)
    monkeypatch.setattr(server, "_emit", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_set_session_context", lambda _k: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda _t: None)
    monkeypatch.setattr(approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(approval, "load_permanent_allowlist", lambda: None)


def test_deferred_build_uses_the_model_pinned_before_the_agent_existed(monkeypatch):
    """New chat → pick a model → first message: the agent must be that model."""
    captured = {}

    def make_agent(sid, key, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(model="deepseek-flash", provider="deepseek")

    _stub_build(monkeypatch, make_agent)
    pin = {"model": "deepseek-flash", "provider": "deepseek", "base_url": None, "api_key": "k", "api_mode": None}
    session = {"session_key": "key1", "agent": None, "agent_ready": threading.Event(), "model_override": pin}
    server._sessions["sid1"] = session
    try:
        server._start_agent_build("sid1", session)
        assert session["agent_ready"].wait(timeout=3.0)
        assert session.get("agent_error") is None
        assert captured["model_override"] == pin
    finally:
        server._sessions.pop("sid1", None)


def test_deferred_build_without_a_pin_uses_defaults(monkeypatch):
    captured = {}

    def make_agent(sid, key, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(model="glm-5.3", provider="zai")

    _stub_build(monkeypatch, make_agent)
    session = {"session_key": "key2", "agent": None, "agent_ready": threading.Event(), "model_override": None}
    server._sessions["sid2"] = session
    try:
        server._start_agent_build("sid2", session)
        assert session["agent_ready"].wait(timeout=3.0)
        assert "model_override" not in captured
    finally:
        server._sessions.pop("sid2", None)


# ── branching ───────────────────────────────────────────────────────────


def test_branch_inherits_the_parents_pinned_model(monkeypatch):
    captured = {}

    class _DB(_RowDB):
        def get_session_title(self, _key):
            return "parent"

        def get_next_title_in_lineage(self, base):
            return f"{base} #2"

        def append_message(self, **_k):
            return None

        def set_session_title(self, _key, _title):
            return None

    db = _DB()
    db.rows["child-key"] = {"id": "child-key", "model": "deepseek-flash", "model_config": '{"_branched_from": "parent-key"}'}

    def make_agent(sid, key, session_id=None, session_db=None, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(
            model="deepseek-flash", provider="deepseek", base_url="", api_mode="", _session_db=db
        )

    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_new_session_key", lambda: "child-key")
    monkeypatch.setattr(server, "_make_agent", make_agent)
    monkeypatch.setattr(server, "_set_session_context", lambda *_a: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda *_a: None)
    monkeypatch.setattr(server, "_session_cwd", lambda _s: "/tmp")
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(
        server,
        "_init_session",
        lambda sid, key, agent, history, cols=80, **_k: server._sessions.__setitem__(
            sid, {"agent": agent, "session_key": key, "model_override": None}
        ),
    )
    pin = {"model": "deepseek-flash", "provider": "deepseek", "base_url": None, "api_mode": None}
    server._sessions["parent-sid"] = {
        "session_key": "parent-key",
        "history": [{"role": "user", "content": "hi"}],
        "history_lock": threading.Lock(),
        "cols": 80,
        "model_override": pin,
        "agent": types.SimpleNamespace(model="deepseek-flash", provider="deepseek"),
    }
    try:
        resp = server.handle_request(
            {"id": "b", "method": "session.branch", "params": {"session_id": "parent-sid"}}
        )
        assert "error" not in resp, resp
        new_sid = resp["result"]["session_id"]

        (key, kwargs), = db.created
        assert key == "child-key"
        assert kwargs["model"] == "deepseek-flash"  # not the global default glm-5.3
        assert kwargs["model_config"] == {"_branched_from": "parent-key"}
        assert captured["model_override"] == pin
        assert server._sessions[new_sid]["model_override"] == pin
        # The branch row records the inherited provider and keeps its marker.
        (sid, config, model), = db.updates
        assert (sid, model) == ("child-key", "deepseek-flash")
        assert config["provider"] == "deepseek"
        assert config["_branched_from"] == "parent-key"
    finally:
        server._sessions.clear()


# ── turn-end reconcile ──────────────────────────────────────────────────


def _live(db, **agent_fields):
    agent = types.SimpleNamespace(
        model="deepseek-flash", provider="deepseek", base_url="", api_mode="",
        reasoning_config=None, service_tier=None, _session_db=db, **agent_fields,
    )
    return {"agent": agent, "session_key": "s1"}


def test_reconcile_repairs_a_row_stamped_with_the_global_default():
    db = _RowDB({"s1": {"id": "s1", "model": "glm-5.3", "billing_provider": "deepseek"}})

    server._reconcile_session_runtime_row(_live(db))

    (sid, config, model), = db.updates
    assert (sid, model) == ("s1", "deepseek-flash")
    assert config["provider"] == "deepseek"


def test_reconcile_writes_nothing_when_row_is_already_right():
    db = _RowDB({
        "s1": {
            "id": "s1",
            "model": "deepseek-flash",
            "model_config": json.dumps({"model": "deepseek-flash", "provider": "deepseek"}),
        }
    })

    server._reconcile_session_runtime_row(_live(db))

    assert db.updates == []


def test_reconcile_skips_a_temporary_fallback_model():
    db = _RowDB({"s1": {"id": "s1", "model": "glm-5.3"}})

    server._reconcile_session_runtime_row(_live(db, _fallback_activated=True))

    assert db.updates == []


# ── rows the agent creates itself ───────────────────────────────────────


def _agent(**fields):
    base = dict(
        model="deepseek-v4-pro", provider="deepseek", base_url="https://api.deepseek.com/v1",
        api_mode="chat_completions", api_key="sk-secret",
        _session_init_model_config={"max_iterations": 60, "reasoning_config": None, "max_tokens": None},
    )
    base.update(fields)
    return types.SimpleNamespace(**base)


def test_agent_row_config_carries_provider_and_no_credentials():
    from agent.agent_runtime_helpers import session_row_model_config

    agent = _agent()
    config = session_row_model_config(agent)

    assert config == {
        "max_iterations": 60, "reasoning_config": None, "max_tokens": None,
        "model": "deepseek-v4-pro", "provider": "deepseek",
        "base_url": "https://api.deepseek.com/v1", "api_mode": "chat_completions",
    }
    assert "sk-secret" not in json.dumps(config)
    # The agent's init config is not mutated.
    assert "provider" not in agent._session_init_model_config


def test_agent_row_config_resolves_named_custom_endpoint(monkeypatch):
    import hermes_cli.runtime_provider as runtime_provider
    from agent.agent_runtime_helpers import session_row_model_config

    monkeypatch.setattr(
        runtime_provider, "find_custom_provider_identity", lambda url: "custom:lm-studio", raising=False
    )

    config = session_row_model_config(_agent(provider="custom", base_url="http://127.0.0.1:1234/v1"))

    assert config["provider"] == "custom:lm-studio"
    assert config["base_url"] == "http://127.0.0.1:1234/v1"


def test_agent_row_config_leaves_unidentified_custom_endpoint_alone(monkeypatch):
    import hermes_cli.runtime_provider as runtime_provider
    from agent.agent_runtime_helpers import session_row_model_config

    monkeypatch.setattr(runtime_provider, "find_custom_provider_identity", lambda url: None, raising=False)
    agent = _agent(provider="custom", base_url="http://127.0.0.1:9/v1")

    assert session_row_model_config(agent) is agent._session_init_model_config


def test_agent_row_config_without_provider_is_the_plain_init_config():
    from agent.agent_runtime_helpers import session_row_model_config

    agent = _agent(provider="")

    assert session_row_model_config(agent) is agent._session_init_model_config


def test_compression_continuation_row_records_the_provider(tmp_path):
    """The real SessionDB path: rotate, then restore the child with no API call made."""
    from agent.agent_runtime_helpers import session_row_model_config
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        agent = _agent()
        db.create_session("parent", source="tui", model=agent.model, model_config=session_row_model_config(agent))
        db.rotate_session_for_compression(
            "parent", "child", source="tui", model=agent.model, model_config=session_row_model_config(agent),
        )

        override = server._stored_session_runtime_overrides(db.get_session("child"), db=db)["model_override"]

        assert override["model"] == "deepseek-v4-pro"
        assert override["provider"] == "deepseek"  # not the global default "zai"
    finally:
        db.close()


def test_legacy_continuation_row_without_provider_resolves_through_real_db(tmp_path):
    """Rows written before this fix: parent has only billing_provider, child has nothing."""
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        db.create_session("parent", source="tui", model="deepseek-v4-pro")
        db._execute_write(
            lambda conn: conn.execute("UPDATE sessions SET billing_provider = 'deepseek' WHERE id = 'parent'")
        )
        db.rotate_session_for_compression("parent", "child", source="tui", model="deepseek-v4-pro")

        override = server._stored_session_runtime_overrides(db.get_session("child"), db=db)["model_override"]

        assert override["provider"] == "deepseek"
    finally:
        db.close()


# ── static catalog helper ───────────────────────────────────────────────


@pytest.fixture()
def catalogs(monkeypatch):
    import hermes_cli.models as models

    monkeypatch.setattr(
        models,
        "_PROVIDER_MODELS",
        {
            "zai": ["glm-a"],
            "deepseek": ["ds-a"],
            "gemini": ["shared"],
            "google-gemini-cli": ["shared"],
            "openrouter": ["ds-a", "agg-only"],
        },
    )
    monkeypatch.setattr(models, "_AGGREGATOR_PROVIDERS", frozenset({"openrouter"}))
    monkeypatch.setattr(models, "_provider_keys", lambda p: {(p or "").strip().lower()} - {""})
    return models


def test_catalog_owner_when_model_is_foreign_to_provider(catalogs):
    assert catalogs.static_catalog_owner_if_foreign("ds-a", "zai") == "deepseek"
    assert catalogs.static_catalog_owner_if_foreign("DS-A", "ZAI") == "deepseek"


@pytest.mark.parametrize(
    "model, provider",
    [
        ("glm-a", "zai"),            # the provider's own model
        ("unknown", "zai"),          # nobody lists it
        ("shared", "zai"),           # two owners: ambiguous
        ("agg-only", "zai"),         # only an aggregator lists it
        ("ds-a", ""),                # no provider to compare against
        ("ds-a", "auto"),
        ("ds-a", "custom"),          # custom endpoints may serve any name
        ("ds-a", "custom:proxy"),
        ("ds-a", "openrouter"),      # aggregators too
        ("", "zai"),
    ],
)
def test_catalog_owner_is_none_without_proof(catalogs, model, provider):
    assert catalogs.static_catalog_owner_if_foreign(model, provider) is None
