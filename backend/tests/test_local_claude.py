import json
from types import SimpleNamespace

import pytest

from app.config import Config
from app.services.graph_builder import GraphBuilderService
from app.services.zep_entity_reader import ZepEntityReader
from app.services.zep_tools import ZepToolsService
from app.utils import claude_cli, local_graph


def test_local_source_and_activity_survive_a_new_client(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setattr(Config, "GRAPH_MEMORY", "local")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(local_graph, "_extract", lambda ontology, group: {
        "entities": [
            {"name": "Ada", "type": "Person", "summary": "Ada proposes a seed swap."},
            {"name": "Ben", "type": "Person", "summary": "Ben brings seeds."},
        ],
        "relations": [{"source": "Ada", "target": "Ben", "type": "INVITES", "fact": "Ada invites Ben."}],
    })

    builder = GraphBuilderService()
    graph_id = builder.create_graph("Seed swap")
    builder.set_ontology(graph_id, {
        "entity_types": [{"name": "Person"}], "edge_types": [{"name": "INVITES"}],
    })
    submission = builder.add_text_batches(graph_id, ["Ada invites Ben."])
    assert len(builder._wait_for_batch(submission)) == 1
    assert builder.get_graph_data(graph_id)["edge_count"] == 1

    activity = "[2026-01-01] [reddit round 1] Ada: Posted a tomato photo."
    builder.client.graph.add(graph_id=graph_id, type="text", data=activity,
                             metadata={"source": "mirofish_simulation"})

    reader = ZepEntityReader()
    entities = reader.filter_defined_entities(graph_id, enrich_with_edges=True)
    assert {node.name for node in entities.entities} == {"Ada", "Ben"}
    assert ZepToolsService().search_graph(graph_id, "tomato").facts == [activity]
    assert ZepToolsService().search_graph(graph_id, "invites").facts == ["Ada invites Ben."]

    builder.delete_graph(graph_id)
    with pytest.raises(local_graph.NotFoundError):
        GraphBuilderService().get_graph_data(graph_id)


def test_cli_uses_stdin_and_disables_host_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setattr(Config, "CLAUDE_CLI_PATH", "/path/to/claude")
    monkeypatch.setattr(claude_cli.shutil, "which", lambda path: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ignored")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "ignored")
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[1] == "auth":
            return SimpleNamespace(returncode=0, stdout=json.dumps({
                "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
            }))
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "subtype": "success", "result": "READY",
        }))

    monkeypatch.setattr(claude_cli.subprocess, "run", run)
    response = claude_cli.complete([{"role": "user", "content": "synthetic input"}])
    args, kwargs = calls[1]
    assert response.choices[0].message.content == "READY"
    assert "synthetic input" in kwargs["input"]
    assert all("synthetic input" not in arg for arg in args)
    assert args[args.index("--tools") + 1] == ""
    assert {"--restricted", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert "ANTHROPIC_API_KEY" not in kwargs["env"]
    assert "ANTHROPIC_BASE_URL" not in kwargs["env"]
    assert not kwargs.get("shell", False)


@pytest.mark.parametrize(("name", "arguments"), [
    ("create_post", '{"content":"Tomato seed swap"}'),
    ("Bash", '{"command":"whoami"}'),
    ("create_post", '{"content":123}'),
])
def test_virtual_actions_validate_name_and_arguments(monkeypatch, name, arguments):
    tool = {
        "type": "function",
        "function": {"name": "create_post", "parameters": {
            "type": "object", "properties": {"content": {"type": "string"}},
            "required": ["content"], "additionalProperties": False,
        }},
    }
    monkeypatch.setattr(claude_cli, "_run", lambda messages, schema: {
        "text": "", "calls": [{"name": name, "arguments": arguments}],
    })
    if name == "create_post" and "Tomato" in arguments:
        response = claude_cli.complete([], tools=[tool])
        assert response.choices[0].message.tool_calls[0].function.name == "create_post"
    else:
        with pytest.raises(claude_cli.ClaudeCLIError, match="invalid MiroFish virtual actions"):
            claude_cli.complete([], tools=[tool])
