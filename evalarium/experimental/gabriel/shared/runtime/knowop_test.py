from evalarium.experimental.gabriel.shared.runtime.knowop import KnowOpSession


def test_knowop_session_keeps_declared_fields() -> None:
    config = KnowOpSession.Config()
    config.profile = "p"
    config.connection_check = True
    config.session_environment["A"] = "1"

    session = config.make()

    assert session.profile == "p"
    assert session.connection_check
    assert session.session_environment == {"A": "1"}
    assert (session.host, session.placement, session.session_environment_mode) == (
        "",
        "",
        "prompt",
    )
    assert session.shutdown_grace_seconds == 0.0
    assert not session.manage_host


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
