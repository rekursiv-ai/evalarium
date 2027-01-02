# Skill layers

Evalarium uses several skill layers. Each layer has one owner and one job.
A lower layer does not copy a higher layer's instructions.

```text
native repository skills
    Trackinizer, KnowOp, PriML, Configgle, Sagent
        ↓ used by
Evalarium catalog skills
    evalarium
        ↓ used by
campaign procedure
    prompt for one campaign swarm
        ↓ composed by
evaluation
    prompts, collectors, and the campaigns it runs
```

## Layout

```text
skills/
  core/       native catalog, download, and session provision
  catalog/    Evalarium SKILL.md files
```

## 1. Native repository skills

These belong to the other Rekursiv repositories. They teach native tools:
Trax records, KnowOp launch and jobs, PriML experiments, and Configgle configs.

Evalarium catalogs them in [`core/native.py`](core/native.py).
It does not rewrite them.

| Owner | Skills |
| --- | --- |
| Trackinizer | `trax`, `trax-experiment`, `trax-belief`, `trax-issue`, `trax-codechange`, `trax-paper`, `trax-agentsession`, `trax-webresult`, `trax-websearch` |
| KnowOp | `knowop-run`, `agent-tasks`, `knowop-job`, `pr`, `report-status`, `knowop-connect` |
| PriML | `priml`, `bit-for-bit` |
| Configgle | `configgle` |
| Sagent | no native skill registered by Evalarium |

Treekle and WeSearch currently ship no `SKILL.md`.

Sagent's `watch` skill is not in Evalarium's native registry, so Evalarium does
not provision it through `core/provide.py`.

## 2. Evalarium catalog skill

Evalarium has one swarm-facing catalog skill:

| Skill | File | Invoke when |
| --- | --- | --- |
| `evalarium` | [`catalog/evalarium/SKILL.md`](catalog/evalarium/SKILL.md) | Creating a treatment, editing `experiments.py`, launching/comparing configs, reading receipts, or recording results |

It owns the complete Evalarium workflow: treatment authoring, independent
execution, receipt comparison, and Trackinizer recording. It points at native
skills rather than restating Trax, PriML, KnowOp, or Configgle procedure.

## 3. Campaign skills

A campaign ships a campaign `SKILL.md` only when it has a procedure that
is not already a catalog skill or a native skill. The campaign prompt owns
the swarm procedure. Recording uses the `evalarium` skill.

`Campaign.Config.skills` remains available for that campaign procedure.
Launch installs those files with the Evalarium catalog skill and the
evaluation's declared native skills.

## 4. Evaluation skills

An evaluation owns prompts, collectors, and composition. It ships its own
`SKILL.md` only when it has a procedure that is not already a campaign
skill, a catalog skill, or a native skill.

An evaluation composes the campaign prompt and declares the native skills
launch provides to Sagent.

## Launch

`core/native.py` names the native skills Evalarium can provide.
`core/provide.py` copies those files from the evaluation's local checkout
when that checkout is named, otherwise it fetches them from GitHub `main`
into the operator cache, and installs the catalog skill, the evaluation's
declared native skills, and any campaign skill files onto the Sagent load
path.

## Nearby files that are not skills

| File | Role |
| --- | --- |
| `shared/prompts/` | Prompt types, renderer, and shared blocks |
| `campaigns/catalog/<name>/prompts/` | Campaign prompt wording |
| `evals/catalog/<name>/prompts/` | Evaluation prompt wording |

Prompts ride inside a launched run. Skills are loaded when their trigger
matches.

## Ownership rule

- Native repository → native tool skill
- Evalarium → catalog skill
- Campaign → campaign procedure skill
- Evaluation → prompts and measurement, unless a distinct eval procedure
  appears

Do not copy a native skill into a campaign or evaluation. Point at the
owner.
