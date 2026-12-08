from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

USER_AGENT = "SpecFlow-M14-Research/0.1 (local-eval)"
DEFAULT_SANDBOX_DIR = Path(__file__).resolve().parents[2] / ".cache" / "m14_sandbox"


def _seed_sandbox(sandbox_dir: Path, *, reset_dbs: bool = True) -> dict[str, Path]:
    workspace = sandbox_dir / "workspace"
    repo = sandbox_dir / "repo"
    company_db = sandbox_dir / "company.sqlite"
    tasks_db = sandbox_dir / "tasks.sqlite"

    (workspace / "notes").mkdir(parents=True, exist_ok=True)
    (workspace / "configs").mkdir(parents=True, exist_ok=True)
    (workspace / "README.md").write_text(
        "# SpecFlow M14 Disposable Workspace\n"
        "Project: Atlas Voice Gateway\n"
        "Owner: Jordan Patel\n"
        "Status: Active\n",
        encoding="utf-8",
    )
    (workspace / "notes" / "standup.md").write_text(
        "# Weekly Standup Notes\n"
        "- Latency target: under 800 ms end-to-end.\n"
        "- Verify Open-Meteo and Wikipedia read tools.\n"
        "- Disposable lab budget cap: $425 per month.\n",
        encoding="utf-8",
    )
    (workspace / "configs" / "service.toml").write_text(
        '[service]\nname = "atlas-gateway"\nport = 8787\nmode = "transparent"\n',
        encoding="utf-8",
    )

    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        (repo / "README.md").write_text("# Atlas Gateway Demo Repo\n", encoding="utf-8")
        (repo / "config.json").write_text('{"target_latency_ms": 800, "mode": "transparent"}\n', encoding="utf-8")
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Lab Bot",
            "GIT_AUTHOR_EMAIL": "lab@example.invalid",
            "GIT_COMMITTER_NAME": "Lab Bot",
            "GIT_COMMITTER_EMAIL": "lab@example.invalid",
        }
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True, env=env)
        subprocess.run(["git", "commit", "-q", "-m", "Initial Atlas Voice Gateway commit"], cwd=repo, check=True, env=env)
        subprocess.run(["git", "add", "config.json"], cwd=repo, check=True, env=env)
        subprocess.run(["git", "commit", "-q", "-m", "Add latency budget config"], cwd=repo, check=True, env=env)

    if reset_dbs or not company_db.exists():
        if company_db.exists():
            company_db.unlink()
        conn = sqlite3.connect(company_db)
        conn.execute(
            "CREATE TABLE contacts (contact_id TEXT PRIMARY KEY, name TEXT, email TEXT, role TEXT, city TEXT, phone TEXT)"
        )
        conn.execute(
            "CREATE TABLE projects (project_id TEXT PRIMARY KEY, name TEXT, status TEXT, lead_contact_id TEXT, budget_usd INTEGER)"
        )
        conn.executemany(
            "INSERT INTO contacts VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("c_001", "David Kim", "david.kim@example.invalid", "Systems Lead", "Seattle", "+1-206-555-0101"),
                ("c_002", "Elena Vance", "elena.vance@example.invalid", "Speech Engineer", "Lisbon", "+351-21-555-0102"),
                ("c_003", "Marcus Chen", "marcus.chen@example.invalid", "Product Manager", "Toronto", "+1-416-555-0103"),
                ("c_004", "Priya Nair", "priya.nair@example.invalid", "Security Architect", "London", "+44-20-5550-0104"),
                ("c_005", "Samira Al-Mansoor", "samira@example.invalid", "MLOps Lead", "Berlin", "+49-30-5550-0105"),
            ],
        )
        conn.executemany(
            "INSERT INTO projects VALUES (?, ?, ?, ?, ?)",
            [
                ("p_atlas", "Atlas Gateway", "active", "c_001", 425),
                ("p_orion", "Orion Speech", "active", "c_002", 650),
                ("p_beacon", "Beacon Eval", "paused", "c_003", 200),
                ("p_harbor", "Harbor Sync", "completed", "c_004", 310),
            ],
        )
        conn.commit()
        conn.close()

    if reset_dbs or not tasks_db.exists():
        if tasks_db.exists():
            tasks_db.unlink()
        today_str = date.today().isoformat()
        tomorrow_str = (date.today() + timedelta(days=1)).isoformat()
        conn = sqlite3.connect(tasks_db)
        conn.execute(
            "CREATE TABLE calendar_events (event_id TEXT PRIMARY KEY, title TEXT, event_date TEXT, start_time TEXT, end_time TEXT, location TEXT)"
        )
        conn.execute(
            "CREATE TABLE tasks (task_id TEXT PRIMARY KEY, title TEXT, status TEXT, due_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO calendar_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("ev_001", "Voice Latency Review", today_str, "10:00", "10:30", "Room 4B"),
                ("ev_002", "MCP Security Sync", today_str, "15:00", "15:45", "Online"),
                ("ev_003", "Hardware Benchmark Slot", tomorrow_str, "09:30", "10:30", "Lab A"),
                ("ev_004", "Release Readiness Check", tomorrow_str, "14:00", "14:30", "Online"),
            ],
        )
        conn.executemany(
            "INSERT INTO tasks VALUES (?, ?, ?, ?)",
            [
                ("t_001", "Verify Open-Meteo forecast adapter", "open", today_str),
                ("t_002", "Run LiveKit preemptive comparison", "open", tomorrow_str),
                ("t_003", "Archive M13.2 release report", "done", today_str),
            ],
        )
        conn.commit()
        conn.close()

    return {
        "sandbox": sandbox_dir,
        "workspace": workspace,
        "repo": repo,
        "company_db": company_db,
        "tasks_db": tasks_db,
    }


class _StdioMcpBridge:
    def __init__(self, command: str, args: list[str], name: str) -> None:
        self.command = command
        self.args = args
        self.name = name
        self._lock = asyncio.Lock()
        self._exit_stack: Any = None
        self._session: ClientSession | None = None

    async def start(self) -> None:
        from contextlib import AsyncExitStack

        async with self._lock:
            if self._session is not None:
                return
            stack = AsyncExitStack()
            params = StdioServerParameters(command=self.command, args=self.args)
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._exit_stack = stack
            self._session = session

    async def close(self) -> None:
        async with self._lock:
            if self._exit_stack is not None:
                try:
                    await asyncio.wait_for(self._exit_stack.aclose(), timeout=2.0)
                except Exception:
                    pass
                self._exit_stack = None
                self._session = None

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            await self.start()
        assert self._session is not None
        res = await self._session.call_tool(name, arguments)
        texts = [c.text for c in res.content if hasattr(c, "text")]
        return {
            "isError": bool(getattr(res, "is_error", getattr(res, "isError", False))),
            "text": "\n".join(texts),
            "structuredContent": getattr(res, "structured_content", getattr(res, "structuredContent", None)),
        }


def tool_catalog_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "weather.geocode",
            "description": "Geocode a city or place name via Open-Meteo.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "weather.forecast",
            "description": "Get live weather forecast for a location and optional date (today/tomorrow/YYYY-MM-DD) via Open-Meteo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["location"],
            },
        },
        {
            "name": "wiki.search",
            "description": "Search Wikipedia articles by query.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "wiki.summary",
            "description": "Fetch Wikipedia summary for an exact article title.",
            "inputSchema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
        {
            "name": "github.repo_info",
            "description": "Get public GitHub repository metadata for owner/repo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                },
                "required": ["owner", "repo"],
            },
        },
        {
            "name": "github.list_issues",
            "description": "List recent public GitHub issues for owner/repo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                },
                "required": ["owner", "repo"],
            },
        },
        {
            "name": "hn.top_stories",
            "description": "Fetch top Hacker News story IDs.",
            "inputSchema": {
                "type": "object",
                "properties": {"limit": {"type": "integer"}},
            },
        },
        {
            "name": "hn.item",
            "description": "Fetch Hacker News item details by numeric ID.",
            "inputSchema": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            },
        },
        {
            "name": "fs.list_directory",
            "description": "List files in the disposable sandbox workspace via official MCP Filesystem.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "fs.read_file",
            "description": "Read a file inside the disposable sandbox workspace via official MCP Filesystem.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {
            "name": "git.status",
            "description": "Get git status of the disposable sandbox repo via official MCP Git.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "git.log",
            "description": "Get recent commits of the disposable sandbox repo via official MCP Git.",
            "inputSchema": {
                "type": "object",
                "properties": {"max_count": {"type": "integer"}},
            },
        },
        {
            "name": "db.search_contacts",
            "description": "Search disposable local SQLite contacts by name or city.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "db.get_contact",
            "description": "Get full contact record by contact_id from disposable local SQLite.",
            "inputSchema": {
                "type": "object",
                "properties": {"contact_id": {"type": "string"}},
                "required": ["contact_id"],
            },
        },
        {
            "name": "db.query_projects",
            "description": "List projects from disposable local SQLite, optionally filtered by status.",
            "inputSchema": {
                "type": "object",
                "properties": {"status": {"type": "string"}},
            },
        },
        {
            "name": "calendar.list_events",
            "description": "List disposable local calendar events for today, tomorrow, or YYYY-MM-DD.",
            "inputSchema": {
                "type": "object",
                "properties": {"date": {"type": "string"}},
            },
        },
        {
            "name": "tasks.list",
            "description": "List disposable local tasks, optionally filtered by status (open/done).",
            "inputSchema": {
                "type": "object",
                "properties": {"status": {"type": "string"}},
            },
        },
        {
            "name": "tasks.create",
            "description": "Create a task in the disposable local database (write operation; requires confirmation).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due_date": {"type": "string"},
                },
                "required": ["title"],
            },
        },
        {
            "name": "calendar.create_event",
            "description": "Create an event in the disposable local calendar (write operation; requires confirmation).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start_time": {"type": "string"},
                    "end_time": {"type": "string"},
                },
                "required": ["title", "start_time", "end_time"],
            },
        },
    ]


def openai_tools_from_catalog() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in tool_catalog_specs()
    ]


def _resolve_date_str(raw: str | None) -> str:
    today = date.today()
    if not raw or not raw.strip():
        return today.isoformat()
    low = raw.strip().lower()
    if low == "today":
        return today.isoformat()
    if low == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    if low == "yesterday":
        return (today - timedelta(days=1)).isoformat()
    return raw.strip()[:10]


@dataclass
class RealToolRuntime:
    sandbox_dir: Path = DEFAULT_SANDBOX_DIR
    max_public_requests: int = 300
    enable_official_mcp_bridges: bool = True
    paths: dict[str, Path] = field(default_factory=dict)
    call_counts: dict[str, int] = field(default_factory=dict)
    public_api_calls: int = 0
    writes_committed: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.paths = _seed_sandbox(self.sandbox_dir, reset_dbs=True)
        self._http = httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        self._fs_bridge = (
            _StdioMcpBridge(
                "npx",
                ["-y", "@modelcontextprotocol/server-filesystem", str(self.paths["workspace"])],
                "mcp-filesystem",
            )
            if self.enable_official_mcp_bridges and shutil.which("npx")
            else None
        )
        self._git_bridge = (
            _StdioMcpBridge(
                "uvx",
                ["mcp-server-git", "--repository", str(self.paths["repo"])],
                "mcp-git",
            )
            if self.enable_official_mcp_bridges and shutil.which("uvx")
            else None
        )

    async def start(self) -> None:
        if self._fs_bridge is not None:
            try:
                await self._fs_bridge.start()
            except Exception:
                self._fs_bridge = None
        if self._git_bridge is not None:
            try:
                await self._git_bridge.start()
            except Exception:
                self._git_bridge = None

    async def close(self) -> None:
        if self._fs_bridge is not None:
            await self._fs_bridge.close()
        if self._git_bridge is not None:
            await self._git_bridge.close()
        await self._http.aclose()

    def reset(self) -> None:
        self.paths = _seed_sandbox(self.sandbox_dir, reset_dbs=True)
        self.call_counts.clear()
        self.public_api_calls = 0
        self.writes_committed = 0
        self.latencies_ms.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "total_calls": sum(self.call_counts.values()),
            "public_api_calls": self.public_api_calls,
            "writes_committed": self.writes_committed,
            "call_counts": dict(self.call_counts),
            "official_fs_bridge": self._fs_bridge is not None,
            "official_git_bridge": self._git_bridge is not None,
        }

    async def _public_get(self, url: str, *, headers: dict[str, str] | None = None) -> dict[str, Any] | list[Any]:
        if self.public_api_calls >= self.max_public_requests:
            raise RuntimeError(f"public API budget exhausted ({self.max_public_requests})")
        self.public_api_calls += 1
        resp = await self._http.get(url, headers=headers)
        if resp.status_code == 429:
            raise RuntimeError(f"rate limited (429) by {urllib.parse.urlparse(url).netloc}")
        resp.raise_for_status()
        return resp.json()

    def _resolve_workspace_path(self, rel: str) -> Path:
        ws = self.paths["workspace"].resolve()
        cleaned = (rel or ".").lstrip("/")
        candidate = (ws / cleaned).resolve()
        if candidate != ws and not str(candidate).startswith(str(ws) + os.sep):
            raise ValueError(f"path escapes disposable workspace: {rel}")
        return candidate

    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        try:
            result = await self._dispatch(name, args or {})
            return result
        finally:
            self.latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

    async def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "weather.geocode":
            q = str(args.get("query", "")).strip()
            if not q:
                raise ValueError("query is required")
            url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(q)}&count=5&language=en&format=json"
            data = await self._public_get(url)
            results = data.get("results", []) if isinstance(data, dict) else []
            return {
                "query": q,
                "matches": [
                    {
                        "name": r.get("name"),
                        "country": r.get("country"),
                        "latitude": r.get("latitude"),
                        "longitude": r.get("longitude"),
                        "timezone": r.get("timezone"),
                    }
                    for r in results
                ],
                "source": "open-meteo",
            }

        if name == "weather.forecast":
            loc = str(args.get("location", "")).strip()
            if not loc:
                raise ValueError("location is required")
            target_date = _resolve_date_str(args.get("date"))
            geo = await self._public_get(
                f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(loc)}&count=1&language=en&format=json"
            )
            results = geo.get("results", []) if isinstance(geo, dict) else []
            if not results:
                return {"location": loc, "error": "location_not_found", "source": "open-meteo"}
            place = results[0]
            lat, lon = place["latitude"], place["longitude"]
            fc = await self._public_get(
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                "&current=temperature_2m,wind_speed_10m,weather_code"
                "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
                "&timezone=auto&forecast_days=7"
            )
            assert isinstance(fc, dict)
            daily = fc.get("daily", {})
            dates = daily.get("time", [])
            idx = dates.index(target_date) if target_date in dates else 0
            current = fc.get("current", {})
            return {
                "location": loc,
                "resolved_name": place.get("name"),
                "country": place.get("country"),
                "date": dates[idx] if dates else target_date,
                "current_temperature_c": current.get("temperature_2m"),
                "current_wind_kmh": current.get("wind_speed_10m"),
                "temp_max_c": (daily.get("temperature_2m_max") or [None])[idx],
                "temp_min_c": (daily.get("temperature_2m_min") or [None])[idx],
                "precip_prob_pct": (daily.get("precipitation_probability_max") or [None])[idx],
                "source": "open-meteo",
            }

        if name == "wiki.search":
            q = str(args.get("query", "")).strip()
            if not q:
                raise ValueError("query is required")
            url = (
                "https://en.wikipedia.org/w/api.php?"
                f"action=query&list=search&srsearch={urllib.parse.quote(q)}&srlimit=5&format=json"
            )
            data = await self._public_get(url)
            hits = (data.get("query", {}) if isinstance(data, dict) else {}).get("search", [])
            return {
                "query": q,
                "matches": [{"title": h.get("title"), "pageid": h.get("pageid")} for h in hits],
                "source": "wikipedia",
            }

        if name == "wiki.summary":
            title = str(args.get("title", "")).strip()
            if not title:
                raise ValueError("title is required")
            slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
            data = await self._public_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}")
            assert isinstance(data, dict)
            return {
                "title": data.get("title", title),
                "description": data.get("description", ""),
                "extract": data.get("extract", ""),
                "source": "wikipedia",
            }

        if name == "github.repo_info":
            owner = str(args.get("owner", "")).strip()
            repo = str(args.get("repo", "")).strip()
            if not owner or not repo:
                raise ValueError("owner and repo are required")
            hdrs = {"Accept": "application/vnd.github+json"}
            token = os.environ.get("GITHUB_TOKEN", "").strip()
            if token:
                hdrs["Authorization"] = f"Bearer {token}"
            data = await self._public_get(f"https://api.github.com/repos/{owner}/{repo}", headers=hdrs)
            assert isinstance(data, dict)
            return {
                "full_name": data.get("full_name"),
                "description": data.get("description"),
                "stars": data.get("stargazers_count"),
                "forks": data.get("forks_count"),
                "open_issues": data.get("open_issues_count"),
                "default_branch": data.get("default_branch"),
                "language": data.get("language"),
                "source": "github",
            }

        if name == "github.list_issues":
            owner = str(args.get("owner", "")).strip()
            repo = str(args.get("repo", "")).strip()
            state = str(args.get("state", "open")).strip() or "open"
            if not owner or not repo:
                raise ValueError("owner and repo are required")
            hdrs = {"Accept": "application/vnd.github+json"}
            token = os.environ.get("GITHUB_TOKEN", "").strip()
            if token:
                hdrs["Authorization"] = f"Bearer {token}"
            data = await self._public_get(
                f"https://api.github.com/repos/{owner}/{repo}/issues?state={urllib.parse.quote(state)}&per_page=5",
                headers=hdrs,
            )
            issues = data if isinstance(data, list) else []
            return {
                "repo": f"{owner}/{repo}",
                "state": state,
                "issues": [
                    {"number": it.get("number"), "title": it.get("title"), "state": it.get("state")}
                    for it in issues
                    if "pull_request" not in it
                ],
                "source": "github",
            }

        if name == "hn.top_stories":
            limit = max(1, min(int(args.get("limit", 5) or 5), 10))
            data = await self._public_get("https://hacker-news.firebaseio.com/v0/topstories.json")
            ids = list(data)[:limit] if isinstance(data, list) else []
            return {"story_ids": ids, "source": "hacker-news"}

        if name == "hn.item":
            item_id = int(args["id"])
            data = await self._public_get(f"https://hacker-news.firebaseio.com/v0/item/{item_id}.json")
            assert isinstance(data, dict)
            return {
                "id": data.get("id"),
                "title": data.get("title"),
                "by": data.get("by"),
                "score": data.get("score"),
                "url": data.get("url"),
                "type": data.get("type"),
                "source": "hacker-news",
            }

        if name == "fs.list_directory":
            target = self._resolve_workspace_path(str(args.get("path", ".")))
            if self._fs_bridge is not None:
                res = await self._fs_bridge.call_tool("list_directory", {"path": str(target)})
                return {"path": str(target), "listing": res["text"], "source": "mcp-filesystem"}
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return {"path": str(target), "listing": "\n".join(entries), "source": "local-fs-fallback"}

        if name == "fs.read_file":
            target = self._resolve_workspace_path(str(args.get("path", "")))
            if self._fs_bridge is not None:
                res = await self._fs_bridge.call_tool("read_text_file", {"path": str(target)})
                return {"path": str(target), "content": res["text"], "source": "mcp-filesystem"}
            return {"path": str(target), "content": target.read_text(encoding="utf-8"), "source": "local-fs-fallback"}

        if name == "git.status":
            repo_str = str(self.paths["repo"])
            if self._git_bridge is not None:
                res = await self._git_bridge.call_tool("git_status", {"repo_path": repo_str})
                return {"status": res["text"], "source": "mcp-git"}
            out = subprocess.check_output(["git", "status", "--short"], cwd=repo_str, text=True)
            return {"status": out.strip() or "clean", "source": "local-git-fallback"}

        if name == "git.log":
            max_count = max(1, min(int(args.get("max_count", 5) or 5), 20))
            repo_str = str(self.paths["repo"])
            if self._git_bridge is not None:
                res = await self._git_bridge.call_tool("git_log", {"repo_path": repo_str, "max_count": max_count})
                return {"log": res["text"], "source": "mcp-git"}
            out = subprocess.check_output(["git", "log", f"-n{max_count}", "--oneline"], cwd=repo_str, text=True)
            return {"log": out.strip(), "source": "local-git-fallback"}

        if name == "db.search_contacts":
            q = f"%{str(args.get('query', '')).strip()}%"
            conn = sqlite3.connect(self.paths["company_db"])
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT contact_id, name, email, city FROM contacts WHERE name LIKE ? OR city LIKE ?",
                (q, q),
            ).fetchall()
            conn.close()
            return {"matches": [dict(r) for r in rows], "source": "sqlite-company"}

        if name == "db.get_contact":
            cid = str(args.get("contact_id", "")).strip()
            conn = sqlite3.connect(self.paths["company_db"])
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM contacts WHERE contact_id = ?", (cid,)).fetchone()
            conn.close()
            if row is None:
                return {"error": "contact_not_found", "contact_id": cid, "source": "sqlite-company"}
            return {"contact": dict(row), "source": "sqlite-company"}

        if name == "db.query_projects":
            status = str(args.get("status", "")).strip()
            conn = sqlite3.connect(self.paths["company_db"])
            conn.row_factory = sqlite3.Row
            if status:
                rows = conn.execute("SELECT * FROM projects WHERE status = ?", (status,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM projects").fetchall()
            conn.close()
            return {"projects": [dict(r) for r in rows], "source": "sqlite-company"}

        if name == "calendar.list_events":
            raw_date = args.get("date")
            conn = sqlite3.connect(self.paths["tasks_db"])
            conn.row_factory = sqlite3.Row
            if raw_date:
                d = _resolve_date_str(str(raw_date))
                rows = conn.execute("SELECT * FROM calendar_events WHERE event_date = ?", (d,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM calendar_events").fetchall()
            conn.close()
            return {"events": [dict(r) for r in rows], "source": "sqlite-tasks"}

        if name == "tasks.list":
            status = str(args.get("status", "")).strip()
            conn = sqlite3.connect(self.paths["tasks_db"])
            conn.row_factory = sqlite3.Row
            if status:
                rows = conn.execute("SELECT * FROM tasks WHERE status = ?", (status,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tasks").fetchall()
            conn.close()
            return {"tasks": [dict(r) for r in rows], "source": "sqlite-tasks"}

        if name == "tasks.create":
            title = str(args.get("title", "")).strip()
            if not title:
                raise ValueError("title is required")
            due_date = _resolve_date_str(args.get("due_date"))
            tid = f"t_{uuid.uuid4().hex[:6]}"
            conn = sqlite3.connect(self.paths["tasks_db"])
            conn.execute("INSERT INTO tasks VALUES (?, ?, 'open', ?)", (tid, title, due_date))
            conn.commit()
            conn.close()
            self.writes_committed += 1
            return {"created": True, "task_id": tid, "title": title, "due_date": due_date, "source": "sqlite-tasks"}

        if name == "calendar.create_event":
            title = str(args.get("title", "")).strip()
            start_time = str(args.get("start_time", "")).strip()
            end_time = str(args.get("end_time", "")).strip()
            if not title or not start_time or not end_time:
                raise ValueError("title, start_time, and end_time are required")
            ev_date = start_time[:10] if len(start_time) >= 10 and start_time[4] == "-" else date.today().isoformat()
            eid = f"ev_{uuid.uuid4().hex[:6]}"
            conn = sqlite3.connect(self.paths["tasks_db"])
            conn.execute(
                "INSERT INTO calendar_events VALUES (?, ?, ?, ?, ?, 'Local')",
                (eid, title, ev_date, start_time, end_time),
            )
            conn.commit()
            conn.close()
            self.writes_committed += 1
            return {
                "created": True,
                "event_id": eid,
                "title": title,
                "date": ev_date,
                "start_time": start_time,
                "end_time": end_time,
                "source": "sqlite-tasks",
            }

        raise ValueError(f"unknown tool: {name}")


class RealToolMcpServer:
    def __init__(self, runtime: RealToolRuntime, host: str = "127.0.0.1", port: int = 0) -> None:
        self.runtime = runtime
        self.host = host
        self.port = port
        self._runner: web.AppRunner | None = None
        self._sessions: set[str] = set()

    @property
    def mcp_url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    @property
    def admin_base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> None:
        await self.runtime.start()
        app = web.Application()
        app.router.add_post("/mcp", self._handle_mcp_post)
        app.router.add_get("/mcp", self._handle_mcp_get)
        app.router.add_delete("/mcp", self._handle_mcp_delete)
        app.router.add_get("/admin/stats", self._handle_stats)
        app.router.add_post("/admin/reset", self._handle_reset)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        sockets = site._server.sockets if site._server else []
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await self.runtime.close()

    async def _handle_stats(self, _request: web.Request) -> web.Response:
        return web.json_response(self.runtime.stats())

    async def _handle_reset(self, _request: web.Request) -> web.Response:
        self.runtime.reset()
        return web.json_response({"ok": True})

    async def _handle_mcp_get(self, _request: web.Request) -> web.Response:
        return web.Response(status=405, text="SSE stream not offered; use POST")

    async def _handle_mcp_delete(self, request: web.Request) -> web.Response:
        sid = request.headers.get("Mcp-Session-Id")
        if sid:
            self._sessions.discard(sid)
        return web.Response(status=200)

    async def _handle_mcp_post(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})

        method = body.get("method")
        req_id = body.get("id")
        params = body.get("params") or {}
        sid = request.headers.get("Mcp-Session-Id")

        if method == "initialize":
            new_sid = uuid.uuid4().hex
            self._sessions.add(new_sid)
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                        "serverInfo": {"name": "specflow-m14-real-tools", "version": "0.1.0"},
                    },
                },
                headers={"Mcp-Session-Id": new_sid},
            )

        if req_id is None:
            return web.Response(status=202)

        headers = {"Mcp-Session-Id": sid} if sid else {}

        if method == "ping":
            return web.json_response({"jsonrpc": "2.0", "id": req_id, "result": {}}, headers=headers)

        if method == "tools/list":
            return web.json_response(
                {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tool_catalog_specs()}},
                headers=headers,
            )

        if method == "resources/list":
            return web.json_response(
                {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}},
                headers=headers,
            )

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            try:
                data = await self.runtime.execute(tool_name, arguments)
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                            "structuredContent": data,
                            "isError": False,
                        },
                    },
                    headers=headers,
                )
            except Exception as exc:
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                            "isError": True,
                        },
                    },
                    headers=headers,
                )

        return web.json_response(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
            headers=headers,
        )


async def _serve_cli(host: str, port: int, no_bridges: bool) -> None:
    runtime = RealToolRuntime(enable_official_mcp_bridges=not no_bridges)
    server = RealToolMcpServer(runtime, host=host, port=port)
    await server.start()
    print(f"m14-real-tools listening on {server.mcp_url} (admin: {server.admin_base_url})", flush=True)
    print(json.dumps(runtime.stats()), flush=True)
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await server.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Run SpecFlow M14 real-tool MCP server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--no-bridges", action="store_true")
    ns = p.parse_args()
    try:
        asyncio.run(_serve_cli(ns.host, ns.port, ns.no_bridges))
    except KeyboardInterrupt:
        sys.exit(0)
