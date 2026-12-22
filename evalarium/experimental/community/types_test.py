from __future__ import annotations

from configgle import Makes

from evalarium.experimental.community.types import ExperimentConfig


class _Survey:
    class Config(Makes["_Survey"], ExperimentConfig):
        questions: int = 3

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, *args: str) -> None:
        del args


def test_nested_config_inherits_the_fields_and_builds_its_own_class():
    survey = _Survey.Config(study_name="s").make()

    assert type(survey) is _Survey
    assert survey.config.study_name == "s"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
