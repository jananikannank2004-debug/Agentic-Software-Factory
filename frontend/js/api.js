/**
 * API client and SSE EventSource wrapper for Agentic Software Factory.
 * Every endpoint uses relative `/api/...` paths served from the same FastAPI origin.
 */

const JSON_HEADERS = { "Content-Type": "application/json" };

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      } else if (body && Array.isArray(body.detail)) {
        detail = body.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
      }
    } catch {
      // Ignore JSON parse errors on non-JSON error bodies
    }
    throw new Error(detail);
  }
  return response.json();
}

/** GET /api/health -> HealthResponse */
export function fetchHealth() {
  return requestJson("/api/health");
}

/** GET /api/projects -> ProjectRead[] */
export function fetchProjects() {
  return requestJson("/api/projects");
}

/** POST /api/projects -> ProjectRead (201) */
export function createProject(name, idea) {
  return requestJson("/api/projects", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ name, idea }),
  });
}

/** GET /api/projects/{project_id} -> ProjectDetail (includes runs) */
export function fetchProjectDetail(projectId) {
  return requestJson(`/api/projects/${encodeURIComponent(projectId)}`);
}

/** POST /api/projects/{project_id}/runs -> RunRead (202) */
export function startProjectRun(projectId) {
  return requestJson(`/api/projects/${encodeURIComponent(projectId)}/runs`, {
    method: "POST",
  });
}

/** GET /api/runs/{run_id} -> RunRead */
export function fetchRunStatus(runId) {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}`);
}

/** GET /api/runs/{run_id}/artifacts -> ArtifactListResponse */
export function fetchRunArtifacts(runId) {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}/artifacts`);
}

/** Build URL for GET /api/runs/{run_id}/artifacts/{file_path} */
export function getArtifactDownloadUrl(runId, filePath) {
  const encodedPath = filePath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  return `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodedPath}`;
}

/** GET /api/runs/{run_id}/artifacts/{file_path} -> raw text */
export async function fetchArtifactText(runId, filePath) {
  const response = await fetch(getArtifactDownloadUrl(runId, filePath));
  if (!response.ok) {
    throw new Error(`Failed loading ${filePath}: ${response.status}`);
  }
  return response.text();
}

const STREAM_EVENT_TYPES = [
  "run_started",
  "started",
  "tool_call",
  "output",
  "finished",
  "error",
  "run_finished",
  "run_failed",
];

const TERMINAL_TYPES = new Set(["run_finished", "run_failed"]);

/**
 * Subscribe to GET /api/runs/{run_id}/stream via EventSource.
 *
 * Why: The backend persists events in SQLite and replays them on reconnect before
 * streaming live events, ending after `run_finished` or `run_failed`. Closing the
 * EventSource on terminal events prevents the browser from auto-reconnecting forever.
 */
export function openRunStream(
  runId,
  { onEvent, onConnectionState, onError } = {},
) {
  const url = `/api/runs/${encodeURIComponent(runId)}/stream`;
  const source = new EventSource(url);
  let closed = false;

  const close = () => {
    if (closed) return;
    closed = true;
    source.close();
  };

  source.onopen = () => {
    if (!closed && onConnectionState) {
      onConnectionState("connected");
    }
  };

  source.onerror = () => {
    if (closed) return;
    // EventSource automatically retries while readyState === CONNECTING.
    if (source.readyState === EventSource.CLOSED) {
      if (onConnectionState) onConnectionState("closed");
      if (onError) onError(new Error("Event stream closed unexpectedly."));
    } else if (onConnectionState) {
      onConnectionState("reconnecting");
    }
  };

  for (const eventName of STREAM_EVENT_TYPES) {
    source.addEventListener(eventName, (rawEvent) => {
      if (closed) return;
      let parsed;
      try {
        parsed = JSON.parse(rawEvent.data);
      } catch {
        parsed = {
          run_id: runId,
          stage: "pipeline",
          event_type: eventName,
          data: { raw: rawEvent.data },
          timestamp: new Date().toISOString(),
        };
      }
      if (onEvent) onEvent(parsed);
      if (TERMINAL_TYPES.has(eventName) || TERMINAL_TYPES.has(parsed.event_type)) {
        close();
        if (onConnectionState) onConnectionState("closed");
      }
    });
  }

  return { close };
}
