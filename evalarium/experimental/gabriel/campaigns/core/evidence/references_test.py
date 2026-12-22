from __future__ import annotations

import pytest

from evalarium.experimental.gabriel.campaigns.core.evidence.references import (
    FactoryReference,
    NativeReference,
    RepositoryReference,
)


@pytest.mark.parametrize(
    ("owner", "name", "revision", "message"),
    [
        (" ", "n", None, "owner and name must not be empty"),
        ("o", " ", None, "owner and name must not be empty"),
        ("o", "n", " ", "revision must not be empty"),
    ],
)
def test_a_reference_needs_its_identity(
    owner: str,
    name: str,
    revision: str | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        NativeReference(owner=owner, name=name, revision=revision)


def test_a_repository_is_a_reference() -> None:
    reference = RepositoryReference(owner="sagent", name="checkout", revision="abc")

    assert reference.revision == "abc"


@pytest.mark.parametrize("name", ["module:attr", "a.b:c.d"])
def test_a_factory_names_module_and_attribute(name: str) -> None:
    assert FactoryReference(owner="priml", name=name).name == name


@pytest.mark.parametrize(
    "name",
    ["module", ":attr", "module:", "a-b:c", "a:b-c", "a..b:c"],
)
def test_a_factory_name_must_be_module_colon_attribute(name: str) -> None:
    with pytest.raises(ValueError, match="must use module:attribute syntax"):
        FactoryReference(owner="priml", name=name)


def test_a_factory_still_needs_an_owner() -> None:
    with pytest.raises(ValueError, match="owner and name must not be empty"):
        FactoryReference(owner=" ", name="m:a")


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
