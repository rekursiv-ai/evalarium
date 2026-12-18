# evalarium🧪

[![PyPI version](https://img.shields.io/pypi/v/evalarium.svg)](https://pypi.org/project/evalarium/)
[![CI](https://github.com/rekursiv-ai/evalarium/actions/workflows/package-validation.yml/badge.svg?branch=main)](https://github.com/rekursiv-ai/evalarium/actions/workflows/package-validation.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Discord](https://img.shields.io/discord/1530237005311639592?logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/2GZFPPvCqn)

Evals, benchmarks, and skills for research agents.

## Quick Start

```bash
uv add evalarium
```

See [Install](#install) for additional details.

## Description

`evalarium` -- "a place for evals" -- collects the evals, benchmarks, and
agent skills we use to measure and improve research agents.

## Layout

| Path | Contents |
| --- | --- |
| `evalarium/<name>/` | Mature evals, benchmarks, and skills. |
| `evalarium/experimental/<name>/` | New work, contributed with a low bar for entry. |

Work starts in `experimental/`. When it is stable and documented, it moves to
the package root. Both tiers pass the same checks.

## Install

```bash
uv add evalarium
```

If you're missing `uv`,
- Mac
  ```bash
  brew install uv
  ```
- Linux
  ```bash
  sudo apt install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Or with pip,
```bash
python -m pip install evalarium
```

## Development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run pytest
```

Before opening a pull request, run the same checks CI runs in `package-validation.yml`.
Lint, type checks, and tests all come from `.pre-commit-config.yaml`:

```bash
uv run pre-commit run --all-files --hook-stage pre-commit
uv run pre-commit run --all-files --hook-stage pre-push
uv build
```

## See also

Sibling projects in the [rekursiv-ai](https://github.com/rekursiv-ai) family:

- [sagent](https://github.com/rekursiv-ai/sagent) -- The self-mutating multi-provider coding-agent CLI and typed Python library.
- [trackinizer](https://github.com/rekursiv-ai/trackinizer) -- Centralized agent database for tracking inquiries, work, and the evidence behind conclusions.
- [wesearch](https://github.com/rekursiv-ai/wesearch) -- Web search, resilient page fetch, and scholarly-paper lookup without a browser stack.
- [priml](https://github.com/rekursiv-ai/priml) -- Composable PyTorch building blocks: models, optimizers, losses, and a step-based training loop.
- [configgle](https://github.com/rekursiv-ai/configgle) -- Hierarchical experiment configuration in typed pure-Python dataclasses instead of YAML.
- [madcatter](https://github.com/rekursiv-ai/madcatter) -- Rich-based Markdown renderer for the terminal; ships the `mdcat` CLI.
- [copybarista](https://github.com/rekursiv-ai/copybarista) -- Bidirectional source sync for publishing OSS-ready trees from a monorepo.

## Citing

If you find our work useful, please consider citing:

```bibtex
@misc{rekursivai2026evalarium,
      title={Evalarium - Evals, benchmarks, and skills for research agents.},
      author={rekursiv.ai Community},
      year={2026},
      howpublished={Github},
      url={https://github.com/rekursiv-ai/evalarium},
}
```
