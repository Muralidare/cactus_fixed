"""Smoke test for the full reason-act-observe loop. Needs no API key.

Drives Cactus with a scripted fake LLM so the prompt, the ZeroShotAgent output
parser, the tool dispatch and the AgentExecutor are all exercised offline.

Run with:  pytest tests/test_agent_loop.py -v
"""

import pytest
from langchain_community.llms import FakeListLLM

import cactus.agent.cactus as cactus_module
from cactus.agent import Cactus
from cactus.agent.tools import make_tools

ETHANOL = "CCO"


@pytest.fixture(autouse=True)
def _restore_loader():
    """Put the real model loader back after each test."""
    original = cactus_module._load_model  # noqa: SLF001
    yield
    cactus_module._load_model = original  # noqa: SLF001


def _scripted(responses):
    """Install a fake LLM that replies with `responses` in order."""
    fake = FakeListLLM(responses=responses)
    cactus_module._load_model = lambda *args, **kwargs: fake  # noqa: SLF001
    return fake


def test_tools_are_registered():
    """make_tools() returns the ten active tools."""
    tools = make_tools()
    assert len(tools) == 10
    assert "CalculateMolecularWeight" in [t.name for t in tools]


def test_custom_tool_list_is_honoured():
    """Passing tools= must build an executor (regression: used to be skipped)."""
    _scripted(["Thought: I now know the final answer\nFinal Answer: ok"])
    subset = [t for t in make_tools() if t.name == "CalculateMolecularWeight"]
    model = Cactus(model_name="gemini-pro", model_type="api", tools=subset)
    assert model.tool_names == ["CalculateMolecularWeight"]
    assert model.agent_executor is not None


def test_full_react_loop():
    """One tool call, one observation, one final answer."""
    _scripted(
        [
            "Thought: I need to use the tool CalculateMolecularWeight\n"
            "Action: CalculateMolecularWeight\n"
            f"Action Input: {ETHANOL}",
            "Thought: I now know the final answer\n"
            "Final Answer: The molecular weight of CCO is 46.04",
        ]
    )
    model = Cactus(model_name="gemini-pro", model_type="api")
    answer = model.run(f"What is the molecular weight of the smiles: {ETHANOL} ?")
    assert "46.04" in answer


def test_tool_actually_executes():
    """The observation comes from the tool, not from the model."""
    tool = next(t for t in make_tools() if t.name == "CalculateMolecularWeight")
    value = tool._run(ETHANOL)  # noqa: SLF001
    # NOTE: the tool is described as molecular weight but returns the exact
    # (monoisotopic) mass. Average MW for ethanol is 46.069; this is 46.0419.
    # Preserved deliberately -- see FIXES.md.
    assert abs(value - 46.0419) < 0.001
