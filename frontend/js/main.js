/**
 * Main controller wiring DOM interactions, URL state restoration, SSE streams, and polling.
 */

import {
  createProject,
  fetchArtifactText,
  fetchHealth,
  fetchProjectDetail,
  fetchProjects,
  fetchRunArtifacts,
  fetchRunStatus,
  getArtifactDownloadUrl,
  openRunStream,
  startProjectRun,
} from "./api.js";
import { store } from "./state.js";
import {
  buildTarBlob,
  renderArtifactPreview,
  renderArtifactTree,
  renderEventLog,
  renderHealth,
  renderProjectsList,
  renderRunSummary,
  renderRunsList,
  renderStepper,
  renderStreamPill,
  renderToasts,
} from "./ui.js";

const EXAMPLE_IDEAS = {
  todo: {
    name: "CLI Todo Manager",
    idea: "Build a modular Python CLI todo app with add, list, complete, delete commands, JSON persistence, input validation, and pytest unit tests.",
  },
  shortener: {
    name: "URL Shortener API",
    idea: "Build a lightweight URL shortener service in Python with short-code generation, SQLite/JSON storage, hit counters, validation, and pytest tests.",
  },
  expense: {
    name: "Expense Tracker CLI",
    idea: "Build a Python expense tracker CLI supporting add expense, category summaries, monthly filtering, CSV export, and pytest coverage.",
  },
};

let activeStream = null;
let durationTimer = null;

function syncUrlParams(projectId, runId) {
  const params = new URLSearchParams();
  if (projectId) params.set("project", projectId);
  if (runId) params.set("run", runId);
  const query = params.toString();
  const nextUrl = query ? `?${query}` : window.location.pathname;
  window.history.replaceState({}, "", nextUrl);
}

function closeActiveStream() {
  if (activeStream) {
    activeStream.close();
    activeStream = null;
  }
}

async function refreshHealth() {
  try {
    const health = await fetchHealth();
    store.patch({ health });
  } catch {
    store.patch({ health: null });
  }
}

async function loadArtifacts(runId) {
  try {
    const res = await fetchRunArtifacts(runId);
    const artifacts = res.artifacts || [];
    const currentSel = store.state.selectedArtifactPath;
    store.patch({ artifacts });
    if (artifacts.length && !currentSel) {
      await selectArtifact(artifacts[0].path);
    }
  } catch (err) {
    store.addToast(`Failed loading artifacts: ${err.message}`, "error");
  }
}

async function selectArtifact(path) {
  const run = store.state.currentRun;
  if (!run) return;
  const cached = store.state.artifacts.find((a) => a.path === path);
  if (cached && typeof cached.content === "string") {
    store.patch({
      selectedArtifactPath: path,
      selectedArtifactContent: cached.content,
      loadingArtifact: false,
    });
    return;
  }
  store.patch({ selectedArtifactPath: path, loadingArtifact: true });
  try {
    const text = await fetchArtifactText(run.id, path);
    store.patch({ selectedArtifactContent: text, loadingArtifact: false });
  } catch (err) {
    store.patch({ loadingArtifact: false });
    store.addToast(err.message, "error");
  }
}

async function connectStreamForRun(runId) {
  closeActiveStream();
  store.patch({ streamStatus: "connecting" });

  activeStream = openRunStream(runId, {
    onConnectionState: (status) => {
      store.patch({ streamStatus: status });
    },
    onEvent: async (ev) => {
      store.pushEvent(ev);
      if (ev.event_type === "output" || ev.event_type === "finished") {
        // Refresh run status + artifacts incrementally as stages finish
        try {
          const updatedRun = await fetchRunStatus(runId);
          store.setCurrentRun(updatedRun);
          await loadArtifacts(runId);
        } catch {
          // Non-fatal background sync
        }
      }
      if (ev.event_type === "run_finished" || ev.event_type === "run_failed") {
        try {
          const finalRun = await fetchRunStatus(runId);
          store.setCurrentRun(finalRun);
          await loadArtifacts(runId);
          if (store.state.selectedProject) {
            const detail = await fetchProjectDetail(store.state.selectedProject.id);
            store.patch({ selectedProject: detail });
          }
        } catch {
          // Ignore post-close refresh error
        }
      }
    },
    onError: () => {
      store.addToast("SSE connection closed before completion.", "error");
    },
  });
}

async function selectRun(runId) {
  closeActiveStream();
  try {
    const run = await fetchRunStatus(runId);
    store.setCurrentRun(run);
    syncUrlParams(run.project_id, run.id);
    await loadArtifacts(runId);
    await connectStreamForRun(runId);
  } catch (err) {
    store.addToast(`Failed loading run: ${err.message}`, "error");
  }
}

async function selectProject(projectId, preferredRunId = null) {
  closeActiveStream();
  try {
    const detail = await fetchProjectDetail(projectId);
    store.patch({
      selectedProject: detail,
      showNewProjectForm: false,
    });
    const runs = detail.runs || [];
    const targetRun =
      (preferredRunId && runs.find((r) => r.id === preferredRunId)) ||
      runs.find((r) => r.status === "running" || r.status === "pending") ||
      runs[0] ||
      null;

    if (targetRun) {
      await selectRun(targetRun.id);
    } else {
      store.setCurrentRun(null);
      syncUrlParams(detail.id, null);
    }
  } catch (err) {
    store.addToast(`Failed loading project: ${err.message}`, "error");
  }
}

async function loadProjectsAndRestore() {
  store.patch({ loadingProjects: true });
  try {
    const projects = await fetchProjects();
    store.patch({ projects, loadingProjects: false });

    const params = new URLSearchParams(window.location.search);
    const paramProj = params.get("project");
    const paramRun = params.get("run");

    const targetProj =
      (paramProj && projects.find((p) => p.id === paramProj)) || projects[0] || null;
    if (targetProj) {
      await selectProject(targetProj.id, paramRun);
    }
  } catch (err) {
    store.patch({ loadingProjects: false });
    store.addToast(`Failed loading projects: ${err.message}`, "error");
  }
}

function wireDom() {
  const healthBar = document.getElementById("health-bar");
  const projectsList = document.getElementById("projects-list");
  const newProjectSec = document.getElementById("new-project-section");
  const emptyHero = document.getElementById("empty-project-state");
  const projectDetailSec = document.getElementById("project-detail-section");
  const projectTitle = document.getElementById("project-title");
  const projectIdeaText = document.getElementById("project-idea-text");
  const projectMeta = document.getElementById("project-meta");
  const runsList = document.getElementById("runs-list");
  const runPanel = document.getElementById("run-panel");
  const runSummaryCard = document.getElementById("run-summary-card");
  const stepperEl = document.getElementById("pipeline-stepper");
  const streamPill = document.getElementById("stream-status-pill");
  const eventLogEl = document.getElementById("event-log-container");
  const agentFilterEl = document.getElementById("agent-filter");
  const toggleScrollBtn = document.getElementById("btn-toggle-scroll");
  const artifactTreeEl = document.getElementById("artifact-tree");
  const artifactPreviewEl = document.getElementById("artifact-preview");
  const copyBtn = document.getElementById("btn-copy-artifact");
  const downloadBtn = document.getElementById("btn-download-artifact");
  const downloadAllBtn = document.getElementById("btn-download-all");
  const toastEl = document.getElementById("toast-container");

  const btnNewProject = document.getElementById("btn-new-project");
  const btnCancelProject = document.getElementById("btn-cancel-project");
  const formEl = document.getElementById("new-project-form");
  const nameInput = document.getElementById("project-name-input");
  const ideaInput = document.getElementById("project-idea-input");
  const formError = document.getElementById("form-error");
  const btnSubmitProject = document.getElementById("btn-submit-project");
  const btnStartRun = document.getElementById("btn-start-run");

  let lastPreviewKey = "";

  store.subscribe((s) => {
    renderHealth(healthBar, s.health);
    renderProjectsList(projectsList, s.projects, s.selectedProject?.id, s.loadingProjects, (id) => {
      selectProject(id);
    });
    renderToasts(toastEl, s.toasts, (id) => store.dismissToast(id));

    newProjectSec.classList.toggle("hidden", !s.showNewProjectForm);
    const showDetail = !s.showNewProjectForm && Boolean(s.selectedProject);
    projectDetailSec.classList.toggle("hidden", !showDetail);
    emptyHero.classList.toggle("hidden", s.showNewProjectForm || Boolean(s.selectedProject));

    if (s.selectedProject) {
      projectTitle.textContent = s.selectedProject.name;
      projectIdeaText.textContent = s.selectedProject.idea;
      projectMeta.textContent = `Project ID: ${s.selectedProject.id} • Created ${new Date(s.selectedProject.created_at).toLocaleString()}`;
      renderRunsList(runsList, s.selectedProject.runs || [], s.currentRun?.id, (rid) => {
        selectRun(rid);
      });
    }

    const showRun = showDetail && Boolean(s.currentRun);
    runPanel.classList.toggle("hidden", !showRun);
    if (showRun) {
      renderRunSummary(runSummaryCard, s.currentRun);
      renderStepper(stepperEl, s.stages);
      renderStreamPill(streamPill, s.streamStatus);
      renderEventLog(eventLogEl, s.events, s.agentFilter, s.autoScroll);
      renderArtifactTree(artifactTreeEl, s.artifacts, s.selectedArtifactPath, (path) => {
        selectArtifact(path);
      });

      const hasFile = Boolean(s.selectedArtifactPath && s.selectedArtifactContent !== null);
      copyBtn.disabled = !hasFile;
      downloadBtn.disabled = !hasFile;
      downloadAllBtn.disabled = !s.artifacts.length;

      const previewKey = `${s.selectedArtifactPath || ""}|${s.loadingArtifact}|${(s.selectedArtifactContent || "").length}`;
      if (previewKey !== lastPreviewKey) {
        lastPreviewKey = previewKey;
        renderArtifactPreview(
          artifactPreviewEl,
          s.selectedArtifactPath,
          s.selectedArtifactContent,
          s.loadingArtifact,
        );
      }
    }
  });

  btnNewProject.addEventListener("click", () => {
    formError.classList.add("hidden");
    store.patch({ showNewProjectForm: true });
    nameInput.focus();
  });

  btnCancelProject.addEventListener("click", () => {
    store.patch({ showNewProjectForm: false });
  });

  for (const chip of document.querySelectorAll("[data-example]")) {
    chip.addEventListener("click", () => {
      const ex = EXAMPLE_IDEAS[chip.dataset.example];
      if (ex) {
        nameInput.value = ex.name;
        ideaInput.value = ex.idea;
        formError.classList.add("hidden");
      }
    });
  }

  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = nameInput.value.trim();
    const idea = ideaInput.value.trim();
    if (!name) {
      formError.textContent = "Project name is required.";
      formError.classList.remove("hidden");
      return;
    }
    if (idea.length < 3) {
      formError.textContent = "Please describe your idea (at least 3 characters).";
      formError.classList.remove("hidden");
      return;
    }

    formError.classList.add("hidden");
    btnSubmitProject.disabled = true;
    try {
      const created = await createProject(name, idea);
      formEl.reset();
      const projects = await fetchProjects();
      store.patch({ projects, showNewProjectForm: false });
      store.addToast(`Created project '${created.name}'.`, "success");
      await selectProject(created.id);
    } catch (err) {
      formError.textContent = err.message;
      formError.classList.remove("hidden");
    } finally {
      btnSubmitProject.disabled = false;
    }
  });

  btnStartRun.addEventListener("click", async () => {
    const proj = store.state.selectedProject;
    if (!proj) return;
    btnStartRun.disabled = true;
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    btnStartRun.replaceChildren(spinner, document.createTextNode(" Starting..."));
    try {
      const run = await startProjectRun(proj.id);
      const detail = await fetchProjectDetail(proj.id);
      store.patch({ selectedProject: detail });
      await selectRun(run.id);
    } catch (err) {
      store.addToast(`Failed starting run: ${err.message}`, "error");
    } finally {
      btnStartRun.disabled = false;
      btnStartRun.textContent = "▶ Start Run";
    }
  });

  agentFilterEl.addEventListener("change", () => {
    store.patch({ agentFilter: agentFilterEl.value });
  });

  toggleScrollBtn.addEventListener("click", () => {
    const next = !store.state.autoScroll;
    toggleScrollBtn.textContent = next ? "Pause Scroll" : "Resume Scroll";
    store.patch({ autoScroll: next });
  });

  copyBtn.addEventListener("click", async () => {
    const text = store.state.selectedArtifactContent;
    if (text == null) return;
    try {
      await navigator.clipboard.writeText(text);
      store.addToast(`Copied ${store.state.selectedArtifactPath}`, "success");
    } catch {
      store.addToast("Clipboard permission denied.", "error");
    }
  });

  downloadBtn.addEventListener("click", () => {
    const run = store.state.currentRun;
    const path = store.state.selectedArtifactPath;
    if (!run || !path) return;
    const a = document.createElement("a");
    a.href = getArtifactDownloadUrl(run.id, path);
    a.download = path.split("/").pop() || "artifact.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
  });

  downloadAllBtn.addEventListener("click", async () => {
    const run = store.state.currentRun;
    const artifacts = store.state.artifacts;
    if (!run || !artifacts.length) return;
    try {
      const resolved = await Promise.all(
        artifacts.map(async (art) => ({
          path: art.path,
          content:
            typeof art.content === "string"
              ? art.content
              : await fetchArtifactText(run.id, art.path),
        })),
      );
      const blob = buildTarBlob(resolved);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `run_${run.id}_artifacts.tar`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      store.addToast(`Failed packaging artifacts: ${err.message}`, "error");
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  wireDom();
  await refreshHealth();
  setInterval(refreshHealth, 30000);
  await loadProjectsAndRestore();

  // Keep elapsed duration ticker live while a run is active
  durationTimer = setInterval(() => {
    const r = store.state.currentRun;
    if (r && (r.status === "running" || r.status === "pending")) {
      renderRunSummary(document.getElementById("run-summary-card"), r);
    }
  }, 1000);
});
