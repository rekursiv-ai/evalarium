import pytest

from evalarium.experimental.gabriel.shared.runtime.sagent import SagentModel


@pytest.mark.parametrize("field", ["model_provider", "model"])
def test_sagent_settings_refuse_empty_names(field: str) -> None:
    config = SagentModel.Config()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match="must not be empty"):
        config.make()


def test_sagent_settings_render_their_set_flags() -> None:
    config = SagentModel.Config()
    config.model_provider = "p"
    config.model = "m"
    config.effort = "high"

    assert config.make().as_cli_args() == (
        "--provider",
        "p",
        "--model",
        "m",
        "--effort",
        "high",
    )
    empty = SagentModel.Config()
    empty.effort = ""
    assert empty.make().as_cli_args() == ()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
