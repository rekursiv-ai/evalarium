from __future__ import annotations

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.sagent import tool_args


def test_tool_args_uses_one_native_option_for_all_tools() -> None:
    assert tool_args(iter(("Read", "Bash", "AgentSpawn"))) == (
        "--tools",
        "Read",
        "Bash",
        "AgentSpawn",
    )


@pytest.mark.parametrize("tools", [(), ("",), ("Read", " ")])
def test_tool_args_rejects_invalid_tool_sets(tools: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="at least one non-empty tool name"):
        tool_args(tools)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
