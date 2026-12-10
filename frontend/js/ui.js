/**
 * Pure DOM rendering helpers for Agentic Software Factory.
 * Security rule: Untrusted LLM output (logs, markdown, code) is either assigned
 * via `.textContent` or sanitized through DOMPurify before writing `.innerHTML`.
 */

import { PIPELINE_STAGES } from "./state.js";

function formatTime(iso) {
  if (!iso) return "--:--:--";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "--:--:--";
  return d.toLocaleTimeString();
}

function formatDuration(run) {
  if (!run?.created_at) return "—";
  const start = new Date(run.created_at).getTime();
  const end = run.completed_at ? new Date(run.completed_at).getTime() : Date.now();
  if (Number.isNaN(start) || Number.isNaN(end)) return "—";
  const secs = Math.max(0, Math.round((end - start) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  return `${mins}m ${secs % 60}s`;
}

function getTestSummary(run) {
  const outputs = run?.stage_outputs || {};
  const dbg = outputs.debugger;
  const tst = outputs.tester;
  // Prefer final Debugger counts whenever debugger recorded test results; otherwise fall back to Tester.
  const source =
    dbg && typeof dbg === "object" && (typeof dbg.total === "number" && (dbg.total > 0 || !tst))
      ? dbg
      : tst;
  if (!source || typeof source !== "object") return { text: "Pending", tone: "" };
  const passed = source.passed ?? 0;
  const total = source.total ?? 0;
  if (source.all_passed) {
    return { text: `PASS (${passed}/${total})`, tone: "ok" };
  }
  const hasWarn =
    source.status === "done_with_warnings" ||
    run?.status === "completed_with_warnings" ||
    (source.status === "running" && total > 0);
  if (hasWarn) {
    return { text: `WARN (${passed}/${total})`, tone: "warn" };
  }
  return { text: `FAIL (${passed}/${total})`, tone: "fail" };
}

export function renderHealth(container, health) {
  container.replaceChildren();
  if (!health) {
    const pill = document.createElement("span");
    pill.className = "health-pill";
    pill.textContent = "Backend unreachable";
    container.appendChild(pill);
    return;
  }

  for (const prov of health.providers || []) {
    const pill = document.createElement("span");
    pill.className = "health-pill";
    pill.title = `${prov.name}: ${prov.model}`;

    const dot = document.createElement("span");
    dot.className = `dot ${prov.configured ? "ok" : "off"}`;
    pill.appendChild(dot);

    const text = document.createElement("span");
    text.textContent = `${prov.name}: ${prov.configured ? "ready" : "off"}`;
    pill.appendChild(text);
    container.appendChild(pill);
  }
}

export function renderProjectsList(container, projects, selectedId, loading, onSelect) {
  container.replaceChildren();
  if (loading && !projects.length) {
    const el = document.createElement("div");
    el.className = "empty-state";
    el.textContent = "Loading projects...";
    container.appendChild(el);
    return;
  }
  if (!projects.length) {
    const el = document.createElement("div");
    el.className = "empty-state";
    el.textContent = "No projects yet. Click + New Project.";
    container.appendChild(el);
    return;
  }

  for (const proj of projects) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `project-item ${proj.id === selectedId ? "active" : ""}`;
    btn.setAttribute("role", "listitem");
    if (proj.id === selectedId) btn.setAttribute("aria-current", "true");
    btn.addEventListener("click", () => onSelect(proj.id));

    const nameEl = document.createElement("span");
    nameEl.className = "project-item-name";
    nameEl.textContent = proj.name;

    const ideaEl = document.createElement("span");
    ideaEl.className = "project-item-idea";
    ideaEl.textContent = proj.idea;

    btn.append(nameEl, ideaEl);
    container.appendChild(btn);
  }
}

export function renderRunsList(container, runs, currentRunId, onSelectRun) {
  container.replaceChildren();
  if (!runs || !runs.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No runs yet. Click Start Run to execute the pipeline.";
    container.appendChild(empty);
    return;
  }

  for (const run of runs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `run-chip ${run.id === currentRunId ? "active" : ""}`;
    btn.addEventListener("click", () => onSelectRun(run.id));

    const idSpan = document.createElement("span");
    idSpan.textContent = `#${run.id}`;

    const badge = document.createElement("span");
    badge.className = `badge badge-${run.status}`;
    badge.textContent = run.status;

    btn.append(idSpan, badge);
    container.appendChild(btn);
  }
}

export function renderRunSummary(container, run) {
  container.replaceChildren();
  if (!run) return;

  const grid = document.createElement("div");
  grid.className = "summary-grid";

  const testSummary = getTestSummary(run);
  const statusTone =
    run.status === "completed_with_warnings"
      ? "warn"
      : run.status === "failed"
        ? "fail"
        : run.status === "completed"
          ? "ok"
          : "";

  const metrics = [
    ["Run ID", run.id, ""],
    ["Status", run.status.toUpperCase().replaceAll("_", " "), statusTone],
    ["Current Stage", (run.current_stage || "—").replaceAll("_", " "), statusTone],
    ["Duration", formatDuration(run), ""],
    ["Test Result", testSummary.text, testSummary.tone],
  ];

  for (const [label, value, tone] of metrics) {
    const box = document.createElement("div");
    box.className = tone ? `summary-metric ${tone}` : "summary-metric";

    const lbl = document.createElement("span");
    lbl.className = "summary-metric-label";
    lbl.textContent = label;

    const val = document.createElement("span");
    val.className = "summary-metric-value";
    val.textContent = value;

    box.append(lbl, val);
    grid.appendChild(box);
  }
  container.appendChild(grid);

  if (run.status === "completed_with_warnings" && run.error_message) {
    const banner = document.createElement("div");
    banner.className = "warning-banner";
    banner.setAttribute("role", "status");
    banner.textContent = `Completed with warnings: ${run.error_message}`;
    container.appendChild(banner);
  } else if (run.status === "failed" && run.error_message) {
    const banner = document.createElement("div");
    banner.className = "failure-banner";
    banner.setAttribute("role", "alert");
    banner.textContent = `Failure reason: ${run.error_message}`;
    container.appendChild(banner);
  }
}

export function renderStepper(container, stages) {
  container.replaceChildren();
  for (const meta of PIPELINE_STAGES) {
    const st = stages[meta.key];
    const card = document.createElement("article");
    card.className = `stage-card ${st.status}`;

    const title = document.createElement("div");
    title.className = "stage-title";
    title.textContent = meta.label;

    const role = document.createElement("div");
    role.className = "stage-role";
    role.textContent = meta.role;

    const badge = document.createElement("span");
    badge.className = `badge badge-${st.status}`;
    badge.textContent = st.status;

    card.append(title, role, badge);

    if (meta.key === "debugger" && st.debuggerAttempt > 0) {
      const attemptEl = document.createElement("div");
      attemptEl.className = "stage-attempt";
      attemptEl.textContent = `attempt ${st.debuggerAttempt}/${st.maxDebugLoops}`;
      card.appendChild(attemptEl);
    }

    if (st.summary) {
      card.title = st.summary;
    }

    container.appendChild(card);
  }
}

export function renderStreamPill(pill, streamStatus) {
  pill.className = `stream-pill ${streamStatus}`;
  const labels = {
    idle: "Idle",
    connecting: "Connecting...",
    connected: "Live SSE",
    reconnecting: "Reconnecting...",
    closed: "Stream Complete",
  };
  pill.textContent = labels[streamStatus] || streamStatus;
}

export function renderEventLog(container, events, agentFilter, autoScroll) {
  container.replaceChildren();
  const filtered =
    agentFilter === "all" ? events : events.filter((ev) => ev.stage === agentFilter);

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "Waiting for pipeline events...";
    container.appendChild(empty);
    return;
  }

  for (const ev of filtered) {
    const row = document.createElement("div");
    row.className = `log-row ev-${ev.event_type}`;

    const meta = document.createElement("div");
    meta.className = "log-meta";

    const time = document.createElement("span");
    time.className = "log-time";
    time.textContent = `[${formatTime(ev.timestamp)}]`;

    const agent = document.createElement("span");
    agent.className = "log-agent";
    agent.textContent = ev.stage;

    const type = document.createElement("span");
    type.className = `log-type type-${ev.event_type}`;
    type.textContent = ev.event_type;

    const msg = document.createElement("span");
    if (ev.event_type === "tool_call") {
      msg.textContent = `-> ${ev.data?.tool || "tool"}`;
    } else if (ev.data?.summary) {
      msg.textContent = ev.data.summary;
    } else if (ev.data?.error) {
      msg.textContent = ev.data.error;
    } else if (ev.data?.model) {
      msg.textContent = `${ev.data.provider || ""} (${ev.data.model})${ev.data.cached ? " [cached]" : ""}`;
    }

    meta.append(time, agent, type, msg);
    row.appendChild(meta);

    if (ev.data && Object.keys(ev.data).length > 0) {
      const details = document.createElement("details");
      details.className = "log-details";
      const summary = document.createElement("summary");
      summary.textContent = "details";
      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(ev.data, null, 2);
      details.append(summary, pre);
      row.appendChild(details);
    }

    container.appendChild(row);
  }

  if (autoScroll) {
    container.scrollTop = container.scrollHeight;
  }
}

export function renderArtifactTree(container, artifacts, selectedPath, onSelect) {
  container.replaceChildren();
  if (!artifacts.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No generated files yet.";
    container.appendChild(empty);
    return;
  }

  for (const art of artifacts) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `artifact-item ${art.path === selectedPath ? "active" : ""}`;
    btn.setAttribute("role", "listitem");
    btn.textContent = art.path;
    btn.title = `${art.size_bytes} bytes (${art.stage})`;
    btn.addEventListener("click", () => onSelect(art.path));
    container.appendChild(btn);
  }
}

/**
 * Render an artifact safely in the preview pane:
 * - `.md` -> Marked + DOMPurify sanitization + Mermaid diagrams
 * - code -> Highlight.js via textContent (never raw innerHTML)
 */
export async function renderArtifactPreview(container, path, content, loading) {
  container.replaceChildren();
  if (loading) {
    const el = document.createElement("div");
    el.className = "empty-state";
    el.textContent = "Loading file...";
    container.appendChild(el);
    return;
  }
  if (!path || content === null || content === undefined) {
    const el = document.createElement("div");
    el.className = "empty-state";
    el.textContent = "Select a generated file to preview.";
    container.appendChild(el);
    return;
  }

  if (path.endsWith(".md") && window.marked && window.DOMPurify) {
    const wrap = document.createElement("div");
    wrap.className = "markdown-body";
    const rawHtml = window.marked.parse(content, { breaks: true, gfm: true });
    // Sanitize all LLM-generated markdown HTML to block XSS before touching innerHTML.
    wrap.innerHTML = window.DOMPurify.sanitize(rawHtml);

    // Highlight standard code fences cleanly
    if (window.hljs) {
      for (const block of wrap.querySelectorAll("pre code")) {
        if (!block.classList.contains("language-mermaid")) {
          window.hljs.highlightElement(block);
        }
      }
    }

    // Render ```mermaid blocks into sanitized inline SVGs
    const mermaidBlocks = Array.from(wrap.querySelectorAll("pre code.language-mermaid"));
    if (mermaidBlocks.length && window.mermaid) {
      window.mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "strict" });
      for (let i = 0; i < mermaidBlocks.length; i += 1) {
        const codeEl = mermaidBlocks[i];
        const diagramSrc = codeEl.textContent || "";
        const pre = codeEl.parentElement;
        const box = document.createElement("div");
        box.className = "mermaid-box";
        try {
          const { svg } = await window.mermaid.render(`mmd_${Date.now()}_${i}`, diagramSrc);
          box.innerHTML = window.DOMPurify.sanitize(svg, {
            USE_PROFILES: { svg: true, svgFilters: true },
          });
        } catch {
          const fallbackPre = document.createElement("pre");
          fallbackPre.textContent = diagramSrc;
          box.appendChild(fallbackPre);
        }
        pre?.replaceWith(box);
      }
    }

    container.appendChild(wrap);
    return;
  }

  const pre = document.createElement("pre");
  const code = document.createElement("code");
  const ext = path.split(".").pop()?.toLowerCase() || "";
  if (ext === "py") code.className = "language-python";
  else if (ext === "json") code.className = "language-json";
  else if (ext === "yaml" || ext === "yml") code.className = "language-yaml";
  code.textContent = content;
  pre.appendChild(code);
  container.appendChild(pre);

  if (window.hljs) {
    try {
      window.hljs.highlightElement(code);
    } catch {
      // Fallback safely to unstyled monospace text already set via textContent
    }
  }
}

export function renderToasts(container, toasts, onDismiss) {
  container.replaceChildren();
  for (const toast of toasts) {
    const el = document.createElement("div");
    el.className = `toast ${toast.level}`;
    el.textContent = toast.message;
    el.addEventListener("click", () => onDismiss(toast.id));
    container.appendChild(el);
  }
}

/** Build an uncompressed POSIX USTAR `.tar` Blob so users can download all workspace files without deps. */
export function buildTarBlob(files) {
  const encoder = new TextEncoder();
  const blocks = [];

  for (const file of files) {
    const nameBytes = encoder.encode(file.path).slice(0, 100);
    const dataBytes = encoder.encode(file.content || "");
    const header = new Uint8Array(512);
    header.set(nameBytes, 0);

    const writeOctal = (val, offset, length) => {
      const str = val.toString(8).padStart(length - 1, "0") + "\0";
      header.set(encoder.encode(str).slice(0, length), offset);
    };

    writeOctal(0o644, 100, 8);
    writeOctal(0, 108, 8);
    writeOctal(0, 116, 8);
    writeOctal(dataBytes.length, 124, 12);
    writeOctal(Math.floor(Date.now() / 1000), 136, 12);
    header.fill(32, 148, 156); // checksum field spaces before computing
    header[156] = 48; // '0' regular file
    header.set(encoder.encode("ustar\0"), 257);
    header.set(encoder.encode("00"), 263);

    let sum = 0;
    for (let i = 0; i < 512; i += 1) sum += header[i];
    const chk = sum.toString(8).padStart(6, "0") + "\0 ";
    header.set(encoder.encode(chk), 148);

    blocks.push(header);
    blocks.push(dataBytes);
    const rem = dataBytes.length % 512;
    if (rem !== 0) {
      blocks.push(new Uint8Array(512 - rem));
    }
  }

  // Two 512-byte zero blocks terminate a tar archive
  blocks.push(new Uint8Array(1024));
  return new Blob(blocks, { type: "application/x-tar" });
}
