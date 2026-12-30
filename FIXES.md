# CACTUS — repairs for current dependencies

Upstream: [pnnl/cactus](https://github.com/pnnl/cactus) v0.3.3, BSD 2-Clause,
Copyright Battelle Memorial Institute. Preprint: [arXiv:2405.00972](https://arxiv.org/abs/2405.00972).

This tree is the published package with the things that stopped it installing and
running in late 2026 repaired. **Agent behaviour is unchanged.** Several known
defects in that behaviour were left in place on purpose — they are listed at the
bottom, with the reason.

Verified on Python 3.13 with langchain 1.7.1, langchain-classic 1.1.0,
rdkit 2026.9.3. All ten tools execute; the full reason–act–observe loop runs.

---

## Install

```bash
pip install .                # API models (Gemini, OpenAI, Anthropic)
pip install '.[local]'       # adds transformers + torch for model_type="pipelines"
pip install '.[vllm]'        # adds vllm for model_type="vllm" (Linux + GPU)
```

On Colab:

```python
!pip install -q git+https://github.com/<your-fork>/cactus.git
```

No torch, no vllm and no transformers are installed on the default path.

```python
from cactus.agent import Cactus
Model = Cactus(model_name="gemini-pro", model_type="api")
Model.run("What is the molecular weight of the smiles: CCO ?")
```

Run the offline test suite — no API key, no GPU:

```bash
pytest tests/ -q        # 11 passed
```

---

## What was corrected

### A. Dependency metadata (`pyproject.toml`)

| # | Problem | Fix |
|---|---|---|
| 1 | `torch==2.3.0` — hard pin with no wheels for current Python; this is the error most people hit first | Removed. Nothing in `src/` imports torch |
| 2 | `torchvision==0.18.0` | Removed. Never imported |
| 3 | `torchaudio==2.3.0` | Removed. Never imported |
| 4 | `vllm` a required dependency on Linux | Moved to the `[vllm]` extra. It is a GPU backend the API path never uses |
| 5 | `transformers`, `accelerate` required | Moved to the `[local]` extra. Only `model_type="pipelines"` needs them |
| 6 | `matplotlib`, `seaborn` required | Moved to the `[plots]` extra. Never imported by the package |
| 7 | `scipy` and `numpy` imported by `calculate_similarity.py` but never declared | Added |
| 8 | `langchain>=0.2.1` no longer provides the APIs this code uses | Raised to `>=1.0`, added `langchain-classic>=1.0` |

### B. LangChain 1.x removed the legacy agent API

| # | File | Was | Now |
|---|---|---|---|
| 9 | `agent/cactus.py` | `from langchain.agents import AgentExecutor` | `from langchain_classic.agents import AgentExecutor` |
| 10 | `agent/cactus.py` | `from langchain.agents.mrkl.base import ZeroShotAgent` | `from langchain_classic.agents.mrkl.base import ZeroShotAgent` |
| 11 | `agent/vllm_model_loaders.py` | `from langchain.llms import VLLM` | `from langchain_community.llms import VLLM` |
| 12 | `agent/cactus.py` | `self.agent_executor({...})` — calling an executor directly is deprecated | `self.agent_executor.invoke({...})` |

The sixteen tool modules import `from langchain.tools import BaseTool`, which still
resolves. They were not touched.

### C. Code defects

**13 — `agent/cactus.py`: the `tools=` parameter did nothing.**
`self.tool_names` and `self.agent_executor` were indented inside `if tools is None:`,
so passing your own tools skipped executor construction entirely and `.run()` then
raised `AttributeError`. Both assignments moved out one level.

```python
# before                                  # after
if tools is None:                         if tools is None:
    tools = make_tools()                      tools = make_tools()

    self.tool_names = [...]               self.tool_names = [...]
    self.agent_executor = ...             self.agent_executor = ...
```

**14 — `agent/cactus.py`: unknown model names returned `None`.**
`_load_model` had no final `else`, so an unrecognised name fell through and returned
`None`, which then failed later with an unrelated error. It now raises
`ValueError("Module name: <name>, not found!")` — the message `tests/test_cactus.py`
always expected but could never receive.

**15 — `agent/cactus.py`: model loaders are now imported lazily.**
All four loaders were imported at module level, so `from cactus.agent import Cactus`
pulled in transformers and (on Linux) vllm even when using Gemini. Each loader is now
imported inside the branch that uses it. This is why the default install needs neither.

**16 — `tools/calculate_similarity.py`: `from rdkit.Chem import DataStrucs`.**
Typo for `DataStructs`. The module could not be imported at all. It is not listed in
`tools/__init__.py`, which is the only reason the package worked despite it.

**17 — `tools/calculate_similarity.py`: four classes named `calculate_similarity`.**
Each redefined the previous one, so three of the four were unreachable. Renamed to
`CalculateDiceSimilarityMaccs`, `CalculateJaccardSimilarityMaccs`,
`CalculateJaccardSimilarityDaylight`, `CalculateDiceSimilarityDaylight`.
The module now exposes nine distinct similarity classes instead of six.

**18 — `tools/calculate_similarity.py`: missing Pydantic annotations.**
`name = "..."` and `description = "..."` without type annotations. Pydantic v2, which
LangChain 1.x uses, needs `name: str = "..."`. Every other tool module already did this.

**19 — `tools/calculate_similarity.py`: bare `except:`.**
Eight occurrences, each catching `KeyboardInterrupt` and `SystemExit` along with
everything else. Changed to `except Exception:`.

### D. Tests

**20 — `tests/test_tools.py::test_brenk_filter_success` asserted the wrong type.**
`assert brenk_pass_fail is False` against a tool that returns the sentence
*"Passes, does not trigger the Brenk Filter."* This test fails on the unmodified
upstream repo too. Now asserts on the returned text.

**21 — `tests/test_cactus.py` could never run.**
All four tests instantiated `Cactus()` with its vllm defaults, so each needed a GPU and
a vllm install. `test_cactus_run` also patched `Cactus.agent_executor` as a class
attribute, which it has never been. Rewritten to run offline against a scripted fake
LLM, keeping the original intents: default tools, custom tools, invalid model name,
and `run()`.

**22 — new `tests/test_agent_loop.py`.**
Drives the whole loop with `FakeListLLM`: prompt assembly, the ZeroShotAgent output
parser, tool dispatch, the observation, and the final answer — with no API key. This is
the test to run first on any machine, because it proves the chain works before you spend
a quota call finding out it doesn't.

---

## Deliberately left alone

These are real defects. They are the reason this agent is worth studying, so repairing
them would remove the point.

**`tools/calculate_molwt.py` — the description does not match the implementation.**
The model is told *"calculate the molecular weight of a SMILES string. Units in Dalton"*
and the code returns `Descriptors.ExactMolWt`, the monoisotopic mass. For osimertinib
that is **499.270** where a chemist asking for molecular weight means **499.619**
(verified in RDKit 2026.9.3). No test covers this tool, which is how it survived. Every
other tool's description matches its implementation.

**`agent/prompts.py` — the worked example in `FORMAT_INSTRUCTIONS` states a wrong number.**
The few-shot example that goes into every single run asserts *"The molecular weight of
CCO is 34.0"*. Ethanol is **46.069** average, **46.042** exact — the example is wrong by
26% either way. It sits directly beneath `PREFIX` rule 3, *"You must use the tools to
obtain your answer, do not pull information out of nowhere."*

**`agent/cactus.py` — `handle_parsing_errors=True`.**
The executor silently catches and retries output-parser failures, so the fragility of
matching the model's free text with a regular expression is invisible by default. Set it
to `False` to see what the text contract actually costs.

**`agent/cactus.py` — `temperature=0.7` on all three API loaders.**
Non-determinism in a system whose job is computing molecular properties.

**`agent/tools.py` — seven converters commented out of `make_tools()`.**
`NameToSMILES`, `CasToSMILES`, `ChemblidToSMILES`, `CidToSMILES`, `InchikeyToSMILES`,
`MolecularFormulaToSMILES`, `ZincIDToSMILES` are all disabled, which is why the agent
cannot turn "osimertinib" into a structure and every question must supply a SMILES
string. Uncommenting them takes the tool count from 10 to 17 — and the published
benchmark was run on 10.
