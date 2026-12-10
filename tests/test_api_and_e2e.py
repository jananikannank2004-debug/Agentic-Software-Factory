"""FastAPI integration tests (all endpoints + SSE + isolated end-to-end todo CLI run)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from app.tools.test_runner import run_pytest


class TestAPIEndpointsAndE2E:
    async def test_health_and_project_crud_errors(self, mock_factory_app) -> None:
        app = mock_factory_app
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
                health = await client.get("/api/health")
                assert health.status_code == 200
                body = health.json()
                assert body["status"] == "ok"
                assert body["database"] == "ok"
                assert [p["name"] for p in body["providers"]] == ["groq", "gemini", "openrouter", "ollama"]
                by_name = {p["name"]: p["model"] for p in body["providers"]}
                cfg = app.state.settings
                assert by_name == {
                    "groq": cfg.groq_model,
                    "gemini": cfg.gemini_model,
                    "openrouter": cfg.openrouter_model,
                    "ollama": cfg.ollama_model,
                }

                missing_proj = await client.get("/api/projects/nonexistent")
                assert missing_proj.status_code == 404

                missing_run = await client.get("/api/runs/nonexistent")
                assert missing_run.status_code == 404

    async def test_frontend_root_and_openapi_routes(self, mock_factory_app) -> None:
        app = mock_factory_app
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
                root_resp = await client.get("/")
                assert root_resp.status_code == 200
                assert "text/html" in root_resp.headers.get("content-type", "")

                health_resp = await client.get("/api/health")
                assert health_resp.status_code == 200

                docs_resp = await client.get("/docs")
                assert docs_resp.status_code == 200

                openapi_resp = await client.get("/openapi.json")
                assert openapi_resp.status_code == 200
                paths = openapi_resp.json()["paths"]
                for expected in (
                    "/api/health",
                    "/api/projects",
                    "/api/projects/{project_id}",
                    "/api/projects/{project_id}/runs",
                    "/api/runs/{run_id}",
                    "/api/runs/{run_id}/stream",
                    "/api/runs/{run_id}/artifacts",
                    "/api/runs/{run_id}/artifacts/{file_path}",
                ):
                    assert expected in paths

    async def test_e2e_todo_cli_pipeline_sse_and_artifacts(self, mock_factory_app) -> None:
        app = mock_factory_app
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
                # 1. Create project
                create_resp = await client.post(
                    "/api/projects",
                    json={"name": "Todo CLI", "idea": "a CLI todo app in Python with JSON persistence"},
                )
                assert create_resp.status_code == 201
                project = create_resp.json()
                project_id = project["id"]

                listed = await client.get("/api/projects")
                assert listed.status_code == 200
                assert any(p["id"] == project_id for p in listed.json())

                detail = await client.get(f"/api/projects/{project_id}")
                assert detail.status_code == 200

                # 2. Start background run
                run_resp = await client.post(f"/api/projects/{project_id}/runs")
                assert run_resp.status_code == 202
                run_id = run_resp.json()["id"]

                # 3. Poll until pipeline finishes (bounded timeout)
                run_status = None
                for _ in range(240):
                    r = await client.get(f"/api/runs/{run_id}")
                    assert r.status_code == 200
                    run_status = r.json()
                    if run_status["status"] in ("completed", "failed"):
                        break
                    await asyncio.sleep(0.05)

                assert run_status is not None
                assert run_status["status"] == "completed", run_status.get("error_message")

                # 4. Stream SSE events cleanly and verify termination after run_finished
                seen_lines: list[str] = []
                async with client.stream("GET", f"/api/runs/{run_id}/stream") as sse_resp:
                    assert sse_resp.status_code == 200
                    async for line in sse_resp.aiter_lines():
                        if line:
                            seen_lines.append(line)
                        if len(seen_lines) >= 200:
                            break
                sse_text = "\n".join(seen_lines)
                assert "event: run_started" in sse_text
                assert "event: tool_call" in sse_text
                assert "event: run_finished" in sse_text

                # 5. List & download generated artifacts + block path traversal
                art_resp = await client.get(f"/api/runs/{run_id}/artifacts")
                assert art_resp.status_code == 200
                paths = {a["path"] for a in art_resp.json()["artifacts"]}
                assert {"docs/REQUIREMENTS.md", "docs/DESIGN.md", "models.py", "cli.py", "tests/test_acceptance.py", "docs/REVIEW.md", "README.md"}.issubset(paths)

                dl_resp = await client.get(f"/api/runs/{run_id}/artifacts/cli.py")
                assert dl_resp.status_code == 200
                assert "class TodoApp" in dl_resp.text

                traversal_resp = await client.get(f"/api/runs/{run_id}/artifacts/..%2F..%2Fapp%2Fmain.py")
                assert traversal_resp.status_code in (400, 404)

                # 6. Execute pytest directly inside generated workspace to confirm runnable code!
                ws_dir = Path(run_status["workspace_path"])
                test_res = await run_pytest(ws_dir)
                assert test_res.all_passed is True
                assert test_res.passed == 2
