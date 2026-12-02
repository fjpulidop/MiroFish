"""Run a synthetic, one-round MiroFish simulation with the macOS Claude subscription."""

import io
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from app.config import Config


def wait_for(read, key, success, label):
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        status = read()
        if status[key] in success:
            return status
        if status[key] in {"failed", "error", "stopped"}:
            raise RuntimeError(f"{label} failed: {status.get('error') or status}")
        time.sleep(2)
    raise TimeoutError(f"{label} timed out.")


def main():
    if Config.LLM_PROVIDER != "claude_cli" or Config.GRAPH_MEMORY != "local":
        raise RuntimeError("Set LLM_PROVIDER=claude_cli and GRAPH_MEMORY=local.")
    if errors := Config.validate():
        raise RuntimeError(", ".join(errors))
    client = create_app().test_client()

    def request(method, path, **kwargs):
        response = client.open(path, method=method, headers={"Accept-Language": "en"}, **kwargs)
        payload = response.get_json()
        if response.status_code >= 400 or not payload["success"]:
            raise RuntimeError(f"{path}: {payload.get('error') or payload}")
        return payload["data"]

    def post(path, **body):
        return request("POST", path, json=body)

    def get(path):
        return request("GET", path)

    def task(task_id, label):
        return wait_for(lambda: get(f"/api/graph/task/{task_id}"), "status", {"completed"}, label)

    project = request("POST", "/api/graph/ontology/generate", data={
        "project_name": "Synthetic library seed swap",
        "simulation_requirement": (
            "Predict how two fictional residents will discuss a library seed swap. "
            "Use only Ada Moss and Ben Reed as participants. Write a short report in English."
        ),
        "files": (io.BytesIO(
            b"Ada Moss proposes a Saturday seed swap. Ben Reed supports Ada Moss's seed swap "
            b"and volunteers to bring tomato seeds. Ada Moss asks Ben Reed to label the seeds."
        ), "seed-swap.txt"),
    })
    print(f"Project: {project['project_id']}", flush=True)
    built = task(post("/api/graph/build", project_id=project["project_id"])["task_id"], "graph")
    graph_id = built["result"]["graph_id"]
    graph = get(f"/api/graph/data/{graph_id}")
    if graph["node_count"] < 2 or not graph["edge_count"]:
        raise RuntimeError("The synthetic graph needs two entities and a relationship.")
    print(f"Graph: {graph_id} ({graph['node_count']} nodes, {graph['edge_count']} edges)", flush=True)

    simulation = post("/api/simulation/create", project_id=project["project_id"])
    sim_id = simulation["simulation_id"]
    print(f"Simulation: {sim_id}", flush=True)
    task(post("/api/simulation/prepare", simulation_id=sim_id, parallel_profile_count=1)["task_id"], "preparation")
    sim_dir = Path(Config.OASIS_SIMULATION_DATA_DIR) / sim_id
    config_path = sim_dir / "simulation_config.json"
    config = json.loads(config_path.read_text())
    # The simulation clock starts at midnight. Exercise one real virtual action
    # even if the generated preferences would leave all agents asleep then.
    config["time_config"].update(agents_per_hour_min=1, agents_per_hour_max=1,
                                 peak_hours=[], off_peak_hours=[])
    for index, agent in enumerate(config["agent_configs"]):
        agent.update(active_hours=[0], activity_level=1 if index == 0 else 0)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    post("/api/simulation/start", simulation_id=sim_id, platform="reddit", max_rounds=1,
         enable_graph_memory_update=True)
    def read_run():
        run = get(f"/api/simulation/{sim_id}/run-status")
        if run.get("reddit_completed") and run["runner_status"] == "running":
            run["runner_status"] = "round_done"
        return run

    run = wait_for(read_run, "runner_status", {"round_done", "completed"}, "OASIS round")
    if run["runner_status"] == "round_done":
        post("/api/simulation/close-env", simulation_id=sim_id, timeout=60)
    run = wait_for(lambda: get(f"/api/simulation/{sim_id}/run-status"),
                   "runner_status", {"completed"}, "local activity ingestion")
    if not run["reddit_actions_count"]:
        raise RuntimeError("OASIS recorded no activity.")
    from app.services.zep_tools import ZepToolsService

    activity = ZepToolsService().search_graph(graph_id, "round reddit", scope="edges")
    if not any("[reddit round 1]" in fact for fact in activity.facts):
        raise RuntimeError("The report search could not retrieve a first-round simulation action.")
    print(f"Reddit actions: {run['reddit_actions_count']}; activity is searchable", flush=True)
    report = post("/api/report/generate", simulation_id=sim_id)
    task(report["task_id"], "report")
    path = Path(Config.UPLOAD_FOLDER) / "reports" / report["report_id"] / "full_report.md"
    if not path.read_text().strip():
        raise RuntimeError("The completed report is empty.")
    print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
