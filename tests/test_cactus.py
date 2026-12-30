"""Test the Cactus Agent initialization.

Rewritten to run offline. The original suite instantiated Cactus() with its
vllm defaults, so every test here needed a GPU and a vllm install; and
test_cactus_run patched Cactus.agent_executor as a class attribute, which it
has never been. See FIXES.md.
"""

import pytest
from langchain_community.llms import FakeListLLM

import cactus.agent.cactus as cactus_module
from cactus.agent import Cactus


@pytest.fixture
def fake_llm():
    """Replace the model loader so no API key or GPU is needed."""
    original = cactus_module._load_model  # noqa: SLF001
    fake = FakeListLLM(responses=["Thought: I now know the final answer\nFinal Answer: H2O"])
    cactus_module._load_model = lambda *args, **kwargs: fake  # noqa: SLF001
    yield
    cactus_module._load_model = original  # noqa: SLF001


def test_cactus_init_default_tools(fake_llm):
    """Cactus builds an executor carrying the ten active tools."""
    cactus = Cactus(model_name="gemini-pro", model_type="api")
    assert len(cactus.tool_names) == 10
    assert cactus.agent_executor is not None


def test_cactus_init_custom_tools(fake_llm):
    """A caller-supplied tool list is honoured."""
    from cactus.agent.tools import make_tools

    subset = [t for t in make_tools() if t.name == "CalculateLogP"]
    cactus = Cactus(model_name="gemini-pro", model_type="api", tools=subset)
    assert cactus.tool_names == ["CalculateLogP"]


def test_cactus_init_invalid_model():
    """An unrecognised api model name raises instead of returning None."""
    with pytest.raises(ValueError) as excinfo:
        Cactus(model_name="invalid_model_name", model_type="api")
    assert "Module name: invalid_model_name, not found!" in str(excinfo.value)


def test_cactus_run(fake_llm):
    """run() returns the final answer from the loop."""
    cactus = Cactus(model_name="gemini-pro", model_type="api")
    assert cactus.run("What is the molecular formula of water?") == "H2O"
