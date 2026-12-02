"""Discord platform plugin.

Registration is kept cheap on purpose. ``adapter.py`` imports discord.py at
module level (about 70 ms), and every Hermes process that runs plugin
discovery used to pay it even with Discord not configured. Here only the hooks
that need discord.py import ``adapter`` on first call; the probes the gateway
runs for every platform at config load (``check_fn``, ``is_connected``) do not.

``_is_connected`` mirrors the adapter's function of the same name;
tests/gateway/test_platform_plugin_lazy_register.py keeps the two in step.
"""

from __future__ import annotations

import importlib
import importlib.util

__all__ = ["register"]


def _adapter():
    return importlib.import_module(".adapter", __name__)


def _is_connected(config) -> bool:
    # Same lookup as adapter._is_connected: through hermes_cli.gateway at call
    # time, so tests that patch gateway_mod.get_env_value still apply.
    import hermes_cli.gateway as gateway_mod

    return bool((gateway_mod.get_env_value("DISCORD_BOT_TOKEN") or "").strip())


def check_discord_requirements() -> bool:
    # Unconfigured: answer from package metadata, without importing discord.py
    # and without the adapter's lazy auto-install. Configured: defer to the
    # adapter, which keeps its lazy-install behaviour.
    if not _is_connected(None):
        try:
            return importlib.util.find_spec("discord") is not None
        except (ImportError, ValueError):
            return False
    return bool(_adapter().check_discord_requirements())


def _build_adapter(config):
    return _adapter()._build_adapter(config)


def interactive_setup() -> None:
    return _adapter().interactive_setup()


def _apply_yaml_config(yaml_cfg: dict, discord_cfg: dict) -> dict | None:
    # Only called when config.yaml has a discord block.
    return _adapter()._apply_yaml_config(yaml_cfg, discord_cfg)


async def _standalone_send(*args, **kwargs):
    return await _adapter()._standalone_send(*args, **kwargs)


def register(ctx) -> None:
    """Plugin entry point. Same fields as ``adapter.register``."""
    ctx.register_platform(
        name="discord",
        label="Discord",
        adapter_factory=_build_adapter,
        check_fn=check_discord_requirements,
        is_connected=_is_connected,
        required_env=["DISCORD_BOT_TOKEN"],
        install_hint="pip install 'hermes-agent[messaging]'",
        setup_fn=interactive_setup,
        apply_yaml_config_fn=_apply_yaml_config,
        allowed_users_env="DISCORD_ALLOWED_USERS",
        allow_all_env="DISCORD_ALLOW_ALL_USERS",
        cron_deliver_env_var="DISCORD_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send,
        max_message_length=2000,
        emoji="🎮",
        allow_update_command=True,
    )
