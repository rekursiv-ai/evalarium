from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native import (
    WcxbEvaluator,
    WcxbExecutor,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.configs import (
    agentic_research,
    web_knowledge_access,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native import (
    WebMainBenchEvaluator,
    WebMainBenchExecutor,
)
from evalarium.experimental.gabriel.benchmarks.core.benchmark import Panel
from evalarium.experimental.gabriel.benchmarks.core.execution import (
    ManifestCaseProvider,
)


def test_web_knowledge_access_binds_the_webmainbench_panel() -> None:
    config = web_knowledge_access()

    assert (config.name, config.repo) == ("web_knowledge_access", "wesearch")
    panel = config.panels["retrieval/webmainbench"]
    assert isinstance(panel, Panel.Config)
    assert (panel.category, panel.name) == ("retrieval", "webmainbench")
    assert panel.case_manifests
    assert panel.case_manifests[0].name == "cases.json"
    assert isinstance(panel.case_provider, ManifestCaseProvider.Config)
    assert isinstance(panel.executor, WebMainBenchExecutor.Config)
    assert isinstance(panel.evaluator, WebMainBenchEvaluator.Config)


def test_agentic_research_binds_the_wcxb_panel() -> None:
    config = agentic_research()

    assert (config.name, config.repo) == ("agentic_research", "wesearch")
    panel = config.panels["fetch/wcxb"]
    assert isinstance(panel, Panel.Config)
    assert (panel.category, panel.name) == ("fetch", "wcxb")
    assert panel.case_manifests
    assert panel.case_manifests[0].name == "cases.json"
    assert isinstance(panel.case_provider, ManifestCaseProvider.Config)
    assert isinstance(panel.executor, WcxbExecutor.Config)
    assert isinstance(panel.evaluator, WcxbEvaluator.Config)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
