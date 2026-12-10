/**
 * In-memory reactive store for dashboard state (no localStorage).
 * State is synced from FastAPI responses and URL search params (`?project=...&run=...`).
 */

export const PIPELINE_STAGES = [
  { key: "requirements", label: "Requirements", role: "Analyst" },
  { key: "architect", label: "Architect", role: "Designer" },
  { key: "coder", label: "Coder", role: "Developer" },
  { key: "tester", label: "Tester", role: "QA" },
  { key: "debugger", label: "Debugger", role: "Repair" },
  { key: "reviewer", label: "Reviewer", role: "Audit" },
  { key: "docs", label: "Docs", role: "Writer" },
];

const STAGE_KEYS = new Set(PIPELINE_STAGES.map((s) => s.key));

function createInitialStages() {
  const stages = {};
  for (const s of PIPELINE_STAGES) {
    stages[s.key] = {
      status: "pending", // pending | running | done | failed
      summary: "",
      debuggerAttempt: 0,
      maxDebugLoops: 5,
    };
  }
  return stages;
}

class DashboardStore {
  constructor() {
    this.listeners = new Set();
    this.state = {
      health: null,
      projects: [],
      loadingProjects: false,
      selectedProject: null,
      showNewProjectForm: false,
      currentRun: null,
      stages: createInitialStages(),
      events: [],
      seenEventKeys: new Set(),
      streamStatus: "idle", // idle | connecting | connected | reconnecting | closed
      agentFilter: "all",
      autoScroll: true,
      artifacts: [],
      selectedArtifactPath: null,
      selectedArtifactContent: null,
      loadingArtifact: false,
      toasts: [],
    };
  }

  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  notify() {
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }

  patch(partial) {
    Object.assign(this.state, partial);
    this.notify();
  }

  addToast(message, level = "error") {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    this.state.toasts = [...this.state.toasts, { id, message, level }];
    this.notify();
    setTimeout(() => this.dismissToast(id), 5000);
  }

  dismissToast(id) {
    const next = this.state.toasts.filter((t) => t.id !== id);
    if (next.length !== this.state.toasts.length) {
      this.state.toasts = next;
      this.notify();
    }
  }

  /** Reset run-scoped UI state when switching to a different run. */
  setCurrentRun(run) {
    const isSameRun = this.state.currentRun && run && this.state.currentRun.id === run.id;
    this.state.currentRun = run;

    if (!isSameRun) {
      this.state.stages = createInitialStages();
      this.state.events = [];
      this.state.seenEventKeys = new Set();
      this.state.artifacts = [];
      this.state.selectedArtifactPath = null;
      this.state.selectedArtifactContent = null;
      this.state.streamStatus = "idle";
    }

    if (run) {
      this._reconcileStagesFromRun(run);
    }
    this.notify();
  }

  /** Synchronize stepper cards with `RunRead` (`status`, `current_stage`, `stage_outputs`). */
  _reconcileStagesFromRun(run) {
    const stages = this.state.stages;
    const outputs = run.stage_outputs || {};
    const cur = run.current_stage;
    const curIdx = PIPELINE_STAGES.findIndex((s) => s.key === cur);

    for (let i = 0; i < PIPELINE_STAGES.length; i += 1) {
      const key = PIPELINE_STAGES[i].key;
      const out = outputs[key];
      if (out && typeof out === "object") {
        stages[key].status = out.status === "done_with_warnings" ? "done_with_warnings" : "done";
        if (out.summary) stages[key].summary = out.summary;
        if (key === "debugger" && typeof out.loops_used === "number") {
          stages[key].debuggerAttempt = Math.max(stages[key].debuggerAttempt, out.loops_used);
        }
      } else if (run.status === "failed" && key === cur) {
        stages[key].status = "failed";
      } else if (run.status === "running" && key === cur) {
        stages[key].status = "running";
      } else if (run.status === "completed" || run.status === "completed_with_warnings") {
        stages[key].status = "done";
      } else if (curIdx > i && stages[key].status === "pending") {
        stages[key].status = "done";
      }
    }
  }

  /** Append one SSE `PipelineEvent` without duplicating replayed history. */
  pushEvent(ev) {
    const key = `${ev.timestamp || ""}|${ev.stage || ""}|${ev.event_type || ""}|${JSON.stringify(ev.data || {})}`;
    if (this.state.seenEventKeys.has(key)) {
      return false;
    }
    this.state.seenEventKeys.add(key);
    this.state.events = [...this.state.events, ev];

    const stage = ev.stage;
    if (STAGE_KEYS.has(stage)) {
      const card = this.state.stages[stage];
      if (ev.event_type === "started") {
        card.status = "running";
        if (stage === "debugger") {
          card.debuggerAttempt += 1;
        }
      } else if (ev.event_type === "output") {
        if (ev.data?.output?.summary) card.summary = ev.data.output.summary;
        if (ev.data?.output?.status === "done_with_warnings") {
          card.status = "done_with_warnings";
        }
      } else if (ev.event_type === "finished") {
        card.status = ev.data?.status === "done_with_warnings" ? "done_with_warnings" : "done";
        if (ev.data?.summary) card.summary = ev.data.summary;
      } else if (ev.event_type === "error") {
        card.status = "failed";
        if (ev.data?.error) card.summary = ev.data.error;
      }
    }

    // Reflect terminal pipeline events directly on currentRun in memory
    if (this.state.currentRun) {
      if (ev.event_type === "run_finished") {
        const finalStatus = ev.data?.status || "completed";
        this.state.currentRun = {
          ...this.state.currentRun,
          status: finalStatus,
          current_stage: finalStatus,
          error_message: ev.data?.warning || this.state.currentRun.error_message,
        };
      } else if (ev.event_type === "run_failed") {
        this.state.currentRun = {
          ...this.state.currentRun,
          status: "failed",
          error_message: ev.data?.error || this.state.currentRun.error_message,
        };
      }
    }

    this.notify();
    return true;
  }
}

export const store = new DashboardStore();
