"""Unit tests for sandboxed file tools, allowlisted shell tool, and pytest runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.tools import file_tools, shell_tool, test_runner


class TestFileToolsAndSandbox:
    async def test_path_traversal_and_outside_absolute_blocked(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "secret.txt"
        outside.write_text("secret", encoding="utf-8")

        with pytest.raises(file_tools.PathSandboxError):
            file_tools.resolve_sandbox_path(ws, "../secret.txt")
        with pytest.raises(file_tools.PathSandboxError):
            file_tools.resolve_sandbox_path(ws, str(outside))
        with pytest.raises(file_tools.PathSandboxError):
            file_tools.resolve_sandbox_path(ws, "a\x00b.py")

    async def test_write_read_patch_and_list(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()

        write_msg = await file_tools.write_file(ws, "pkg/app.py", "def greet():\n    return 'hi'\n")
        assert "OK: Wrote" in write_msg

        read_msg = await file_tools.read_file(ws, "pkg/app.py")
        assert "return 'hi'" in read_msg

        patch_msg = await file_tools.patch_file(ws, "pkg/app.py", "return 'hi'", "return 'hello'")
        assert "OK: Patched" in patch_msg
        assert "hello" in (ws / "pkg" / "app.py").read_text(encoding="utf-8")

        listed = await file_tools.list_files(ws)
        assert "pkg/" in listed
        assert "app.py" in listed

    async def test_grep_search_finds_matches(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        await file_tools.write_file(ws, "mod.py", "def add(x, y):\n    return x + y\n")
        out = await file_tools.grep_search(ws, "def add", file_glob="*.py")
        assert "mod.py:1:" in out


class TestAllowlistedShellTool:
    async def test_blocks_unallowlisted_binaries_and_chaining(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()

        res1 = await shell_tool.run_shell(ws, "curl https://example.com")
        assert "Command blocked" in res1

        res2 = await shell_tool.run_shell(ws, "python -c \"print(1)\" && echo pwn")
        assert "Command blocked" in res2

        res3 = await shell_tool.run_shell(ws, "python ../../escape.py")
        assert "Command blocked" in res3

    async def test_runs_allowlisted_python_and_enforces_timeout(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()

        ok = await shell_tool.run_shell(ws, "python -c \"print('hello-ok')\"")
        assert ok.startswith("OK (exit code 0)")
        assert "hello-ok" in ok

        (ws / "slow.py").write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
        timed_out = await shell_tool.run_shell(ws, "python slow.py", timeout=1)
        assert "timed out" in timed_out.lower()


class TestScopedTestRunner:
    async def test_discovers_and_runs_multiple_test_modules_only_in_workspace(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        (ws / "tests").mkdir(parents=True)
        (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (ws / "tests" / "test_a.py").write_text(
            "from calc import add\n\ndef test_add_pos():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        (ws / "tests" / "test_b.py").write_text(
            "from calc import add\n\nclass TestCalc:\n    def test_zero(self):\n        assert add(0, 0) == 0\n",
            encoding="utf-8",
        )

        # Sibling unrelated directory outside workspace must never execute
        sibling = tmp_path / "other_project"
        sibling.mkdir()
        (sibling / "test_boom.py").write_text("def test_fail():\n    assert False\n", encoding="utf-8")

        res = await test_runner.run_pytest(ws)
        assert res.all_passed is True
        assert res.passed == 2
        assert res.failed == 0
        assert res.total == 2
        assert res.test_files == ["tests/test_a.py", "tests/test_b.py"]
        assert "test_boom" not in res.output
