"""The Teams and Discord plugin packages register without importing their
adapters (and the SDKs those import at module level).

Their ``__init__`` modules mirror a few small env-only functions from
``adapter.py`` and duplicate ``register()``'s fields. These tests keep the two
copies in step and prove registration stays import-free.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest

from tests.gateway._plugin_adapter_loader import load_plugin_adapter

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLATFORMS = _REPO_ROOT / "plugins" / "platforms"


def _load_package(name: str) -> ModuleType:
    """Import plugins/platforms/<name>/__init__.py the way the plugin loader does."""
    module_name = f"lazy_register_test_{name}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    plugin_dir = _PLATFORMS / name
    spec = importlib.util.spec_from_file_location(
        module_name, plugin_dir / "__init__.py", submodule_search_locations=[str(plugin_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    module.__path__ = [str(plugin_dir)]  # type: ignore[attr-defined]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _Ctx:
    def __init__(self):
        self.kwargs = None

    def register_platform(self, **kwargs):
        self.kwargs = kwargs


def _registered(register) -> dict:
    ctx = _Ctx()
    register(ctx)
    assert ctx.kwargs is not None
    return ctx.kwargs


@pytest.mark.parametrize("name", ["teams", "discord"])
def test_package_register_matches_adapter_register(name):
    light = _registered(_load_package(name).register)
    full = _registered(load_plugin_adapter(name).register)

    assert set(light) == set(full)
    for key, value in full.items():
        if callable(value):
            assert callable(light[key]), key
            assert inspect.iscoroutinefunction(light[key]) == inspect.iscoroutinefunction(value), key
        else:
            assert light[key] == value, key


@pytest.mark.parametrize("name", ["teams", "discord"])
def test_registration_and_config_probes_do_not_import_the_adapter(name, tmp_path):
    """Fresh interpreter: register + the probes the gateway runs at config load
    (check_fn, is_connected, env_enablement_fn) must not import adapter.py when
    the platform is not configured."""
    script = textwrap.dedent(
        f"""
        import importlib.util, os, sys
        for var in list(os.environ):
            if var.startswith(("TEAMS_", "DISCORD_")):
                del os.environ[var]
        plugin_dir = {str(_PLATFORMS / name)!r}
        spec = importlib.util.spec_from_file_location(
            "probe_pkg", plugin_dir + "/__init__.py", submodule_search_locations=[plugin_dir]
        )
        mod = importlib.util.module_from_spec(spec)
        mod.__path__ = [plugin_dir]
        sys.modules["probe_pkg"] = mod
        spec.loader.exec_module(mod)

        class Ctx:
            def register_platform(self, **kw):
                self.kw = kw

        ctx = Ctx()
        mod.register(ctx)
        kw = ctx.kw
        kw["check_fn"]()

        class Cfg:
            enabled = True
            extra = {{}}

        assert kw["is_connected"](Cfg()) is False
        if kw.get("env_enablement_fn"):
            assert kw["env_enablement_fn"]() is None
        heavy = [m for m in sys.modules if m == "probe_pkg.adapter" or m == "discord" or m.startswith("microsoft_teams.apps")]
        print("HEAVY=" + ",".join(heavy))
        """
    )
    env = {"HERMES_HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "PYTHONPATH": str(_REPO_ROOT)}
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=_REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "HEAVY=\n" in out.stdout or out.stdout.strip().endswith("HEAVY="), out.stdout


_TEAMS_ENV_CASES = [
    {},
    {"TEAMS_CLIENT_ID": "id"},
    {"TEAMS_CLIENT_ID": "id", "TEAMS_CLIENT_SECRET": "s", "TEAMS_TENANT_ID": "t"},
    {
        "TEAMS_CLIENT_ID": " id ", "TEAMS_CLIENT_SECRET": "s", "TEAMS_TENANT_ID": "t",
        "TEAMS_PORT": "3978", "TEAMS_SERVICE_URL": "https://example.test/",
        "TEAMS_HOME_CHANNEL": "chan", "TEAMS_HOME_CHANNEL_NAME": "Ops",
    },
    {"TEAMS_CLIENT_ID": "id", "TEAMS_CLIENT_SECRET": "s", "TEAMS_TENANT_ID": "t", "TEAMS_PORT": "abc"},
]


@pytest.mark.parametrize("env", _TEAMS_ENV_CASES)
def test_teams_env_probes_match_adapter(env, monkeypatch):
    for var in ("TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET", "TEAMS_TENANT_ID", "TEAMS_PORT",
                "TEAMS_SERVICE_URL", "TEAMS_HOME_CHANNEL", "TEAMS_HOME_CHANNEL_NAME"):
        monkeypatch.delenv(var, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    light = _load_package("teams")
    full = load_plugin_adapter("teams")

    class Cfg:
        enabled = True
        extra = {"client_id": "x", "client_secret": "y", "tenant_id": "z"} if not env else {}

    assert light._env_enablement() == full._env_enablement()
    assert light.validate_config(Cfg()) == full.validate_config(Cfg())
    assert light.is_connected(Cfg()) == full.is_connected(Cfg())


@pytest.mark.parametrize("token", ["", "  ", "abc"])
def test_discord_is_connected_matches_adapter(token, monkeypatch):
    import hermes_cli.gateway as gateway_mod

    monkeypatch.setattr(gateway_mod, "get_env_value", lambda name: token if name == "DISCORD_BOT_TOKEN" else "")
    assert _load_package("discord")._is_connected(None) == load_plugin_adapter("discord")._is_connected(None)


def test_lazy_wrappers_delegate_to_the_adapter(monkeypatch):
    pkg = _load_package("discord")
    calls = []

    class FakeAdapter:
        @staticmethod
        def _build_adapter(cfg):
            calls.append(("build", cfg))
            return "adapter"

        @staticmethod
        def _apply_yaml_config(yaml_cfg, discord_cfg):
            calls.append(("yaml", discord_cfg))
            return None

        @staticmethod
        async def _standalone_send(*args, **kwargs):
            calls.append(("send", args, kwargs))
            return {"ok": True}

    monkeypatch.setattr(pkg, "_adapter", lambda: FakeAdapter)
    assert pkg._build_adapter("cfg") == "adapter"
    assert pkg._apply_yaml_config({}, {"a": 1}) is None
    assert asyncio.run(pkg._standalone_send("chan", "hi", thread_id=None)) == {"ok": True}
    assert calls == [("build", "cfg"), ("yaml", {"a": 1}), ("send", ("chan", "hi"), {"thread_id": None})]
