"""Unit tests for `from_yaml` overrides on the Chatter family."""

import pytest

from agents7.agents.chatter import Chatter
from agents7.agents.facts import CharacterFact, FactStore
from agents7.agents.guarded import GuardedChatter
from agents7.agents.guarded_scene import GuardedSceneChatter
from agents7.agents.memory import MemoryBackend


class DictMemory(MemoryBackend):
    """A memory backend kept in a dict, standing in for a database."""

    def __init__(self, history: dict[str, list[dict[str, str]]]) -> None:
        self.history = history

    def load(self, conversation_id: str) -> list[dict[str, str]]:
        return list(self.history.get(conversation_id, []))

    def save(
        self, conversation_id: str, messages: list[dict[str, str]]
    ) -> None:
        self.history[conversation_id] = list(messages)

    def clear(self, conversation_id: str) -> None:
        self.history.pop(conversation_id, None)

    def list_conversations(self) -> list[str]:
        return sorted(self.history)


class DictFacts(FactStore):
    """A fact store kept in a dict, standing in for a bucket."""

    def __init__(self, facts: dict[str, list[CharacterFact]]) -> None:
        self.facts = facts

    def load(self, character_id: str) -> list[CharacterFact]:
        return list(self.facts.get(character_id, []))

    def add(self, character_id, facts) -> list[CharacterFact]:
        added = [CharacterFact(text=str(f)) for f in facts]
        self.facts.setdefault(character_id, []).extend(added)
        return added

    def clear(self, character_id: str) -> None:
        self.facts.pop(character_id, None)

    def list_characters(self) -> list[str]:
        return sorted(self.facts)


_STORES = """
memory:
  backend: json
  path: memory/
character_facts:
  path: facts/
  banned_phrases:
    - sin dramas
call_log:
  backend: sqlite
  path: logs/calls.db
"""

_CONFIGS = {
    Chatter: """
name: david
version: 1
engine:
  provider: ollama
  model: qwen3:4b
system_prompt: You are David.
""",
    GuardedChatter: """
name: david
version: 1
engine:
  provider: ollama
  model: qwen3:4b
persona:
  full_name: David Garcia
guard:
  engine:
    provider: ollama
    model: qwen3:4b
""",
    GuardedSceneChatter: """
name: david
version: 1
engine:
  provider: ollama
  model: qwen3:4b
persona:
  full_name: David Garcia
scene:
  setting: A bar in Madrid
guard:
  engine:
    provider: ollama
    model: qwen3:4b
""",
}

_CLASSES = list(_CONFIGS)


@pytest.fixture
def make_config(tmp_path):
    """Write the config for a chatter class, with every store declared."""

    def _make(cls: type) -> str:
        path = tmp_path / "config.yml"
        path.write_text(_CONFIGS[cls] + _STORES, encoding="utf-8")
        return str(path)

    return _make


# ── Store overrides ────────────────────────────────────────


@pytest.mark.parametrize("cls", _CLASSES)
def test_memory_override_loads_history_from_it(cls, make_config):
    history = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Qué tal"},
    ]
    memory = DictMemory({"session-1": history})

    chatter = cls.from_yaml(
        make_config(cls), memory=memory, conversation_id="session-1"
    )

    assert chatter.history == history


@pytest.mark.parametrize("cls", _CLASSES)
def test_overridden_stores_replace_the_declared_ones(cls, make_config):
    memory, facts = DictMemory({}), DictFacts({})

    chatter = cls.from_yaml(make_config(cls), memory=memory, facts=facts)

    assert (chatter.memory, chatter.facts) == (memory, facts)


@pytest.mark.parametrize("cls", _CLASSES)
def test_facts_override_folds_its_facts_into_the_prompt(cls, make_config):
    facts = DictFacts({"david": [CharacterFact(text="Vive en Malasaña")]})

    chatter = cls.from_yaml(make_config(cls), facts=facts)

    assert chatter.character_facts == [CharacterFact(text="Vive en Malasaña")]


@pytest.mark.parametrize("cls", _CLASSES)
def test_facts_override_keeps_the_configured_extractor(cls, make_config):
    chatter = cls.from_yaml(make_config(cls), facts=DictFacts({}))

    assert chatter.fact_extractor is not None
    assert chatter.banned_fact_phrases == ("sin dramas",)


@pytest.mark.parametrize("cls", _CLASSES)
def test_call_logger_none_turns_the_declared_log_off(cls, make_config):
    chatter = cls.from_yaml(make_config(cls), call_logger=None)

    assert chatter.call_logger is None


@pytest.mark.parametrize("cls", _CLASSES)
def test_declared_stores_still_built_without_overrides(cls, make_config):
    chatter = cls.from_yaml(make_config(cls))

    assert chatter.memory is not None
    assert chatter.facts is not None
    assert chatter.call_logger is not None


# ── Other overrides ────────────────────────────────────────


@pytest.mark.parametrize("cls", _CLASSES)
def test_plain_setting_override_wins_over_the_config(cls, make_config):
    chatter = cls.from_yaml(make_config(cls), temperature=0.1)

    assert chatter.temperature == 0.1


@pytest.mark.parametrize("cls", _CLASSES)
def test_unknown_override_is_rejected(cls, make_config):
    with pytest.raises(TypeError):
        cls.from_yaml(make_config(cls), no_such_setting=1)
