"""Microsoft Teams platform plugin.

Registration is kept cheap on purpose. ``adapter.py`` imports the Teams SDK at
module level, which costs about 200 ms, and every Hermes process that runs
plugin discovery (CLI, dashboard, gateway) used to pay it even with Teams not
configured. Here only the hooks that need the SDK import ``adapter`` on first
call; the config probes the gateway runs for every platform at config load
(``check_fn``, ``is_connected``, ``env_enablement_fn``) read env vars only.

``validate_config`` and ``_env_enablement`` mirror the functions of the same
name in ``adapter.py``; tests/gateway/test_platform_plugin_lazy_register.py
keeps the two in step.
"""

from __future__ import annotations

import importlib
import importlib.util
import os

__all__ = ["register"]

_REQUIRED_ENV = ("TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET", "TEAMS_TENANT_ID")


def _adapter():
    return importlib.import_module(".adapter", __name__)


def _sdk_present() -> bool:
    try:
        return (
            importlib.util.find_spec("microsoft_teams.apps") is not None
            and importlib.util.find_spec("aiohttp") is not None
        )
    except (ImportError, ValueError):
        return False


def check_requirements() -> bool:
    # Unconfigured: answer from package metadata without importing the SDK.
    # Configured: defer to the adapter's real import check.
    if not all(os.getenv(name, "").strip() for name in _REQUIRED_ENV):
        return _sdk_present()
    return bool(_adapter().check_requirements())


def validate_config(config) -> bool:
    extra = getattr(config, "extra", {}) or {}
    client_id = os.getenv("TEAMS_CLIENT_ID") or extra.get("client_id", "")
    client_secret = os.getenv("TEAMS_CLIENT_SECRET") or extra.get("client_secret", "")
    tenant_id = os.getenv("TEAMS_TENANT_ID") or extra.get("tenant_id", "")
    return bool(client_id and client_secret and tenant_id)


def is_connected(config) -> bool:
    return validate_config(config)


def _env_enablement() -> dict | None:
    client_id = os.getenv("TEAMS_CLIENT_ID", "").strip()
    client_secret = os.getenv("TEAMS_CLIENT_SECRET", "").strip()
    tenant_id = os.getenv("TEAMS_TENANT_ID", "").strip()
    if not (client_id and client_secret and tenant_id):
        return None
    seed: dict = {
        "client_id": client_id,
        "client_secret": client_secret,
        "tenant_id": tenant_id,
    }
    port = os.getenv("TEAMS_PORT", "").strip()
    if port:
        try:
            seed["port"] = int(port)
        except ValueError:
            pass
    service_url = os.getenv("TEAMS_SERVICE_URL", "").strip()
    if service_url:
        seed["service_url"] = service_url
    home = os.getenv("TEAMS_HOME_CHANNEL", "").strip()
    if home:
        seed["home_channel"] = {
            "chat_id": home,
            "name": os.getenv("TEAMS_HOME_CHANNEL_NAME", "Home"),
        }
    return seed


def _build_adapter(config):
    return _adapter().TeamsAdapter(config)


def interactive_setup() -> None:
    return _adapter().interactive_setup()


async def _standalone_send(*args, **kwargs):
    return await _adapter()._standalone_send(*args, **kwargs)


def register(ctx) -> None:
    """Plugin entry point. Same fields as ``adapter.register``."""
    ctx.register_platform(
        name="teams",
        label="Microsoft Teams",
        adapter_factory=_build_adapter,
        check_fn=check_requirements,
        validate_config=validate_config,
        is_connected=is_connected,
        required_env=list(_REQUIRED_ENV),
        install_hint="pip install microsoft-teams-apps aiohttp",
        setup_fn=interactive_setup,
        env_enablement_fn=_env_enablement,
        cron_deliver_env_var="TEAMS_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send,
        allowed_users_env="TEAMS_ALLOWED_USERS",
        allow_all_env="TEAMS_ALLOW_ALL_USERS",
        max_message_length=28000,
        emoji="💼",
        allow_update_command=True,
        platform_hint=(
            "You are chatting via Microsoft Teams. Teams renders a subset of "
            "markdown — bold (**text**), italic (*text*), and inline code "
            "(`code`) work, but complex tables or raw HTML do not. Keep "
            "responses clear and professional."
        ),
    )
