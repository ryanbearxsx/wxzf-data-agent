const timeline = document.getElementById("timeline");
const roleSelect = document.getElementById("roleSelect");
const queryInput = document.getElementById("queryInput");
const currentRunEl = document.getElementById("currentRunId");
let sessionId = "sess_ui_" + Math.random().toString(16).slice(2, 8);
let lastRunId = null;

async function refreshHealth() {
  const res = await fetch("/api/v1/health");
  const data = await res.json();
  document.getElementById("healthBadge").textContent =
    `语义层 ${data.active_semantic_version} | ${data.llm_mode.toUpperCase()} | ${data.sandbox_mode}`;
  document.getElementById("activeSemVer").textContent = data.active_semantic_version;
}

function appendCard(title, bodyHtml, cls = "") {
  const div = document.createElement("div");
  div.className = `evt-card ${cls}`.trim();
  div.innerHTML = `<strong>${title}</strong><div>${bodyHtml}</div>`;
  timeline.appendChild(div);
  timeline.scrollTop = timeline.scrollHeight;
  return div;
}

async function consumeSseResponse(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const frames = buf.split("\n\n");
    buf = frames.pop() || "";

    for (const frame of frames) {
      const lines = frame.split("\n");
      const evtLine = lines.find((l) => l.startsWith("event:"));
      const dataLine = lines.find((l) => l.startsWith("data:"));
      if (!evtLine || !dataLine) continue;
      const evtName = evtLine.slice(6).trim();
      const parsed = JSON.parse(dataLine.slice(5).trim());
      lastRunId = parsed.run_id;
      currentRunEl.textContent = lastRunId;
      renderEvent(evtName, parsed.payload || {});
    }
  }
  if (lastRunId) await loadTrace(lastRunId);
}

function renderEvent(evtName, p) {
  if (evtName === "routing") {
    appendCard(
      `入口路由：${p.intent}（置信度 ${p.confidence}）`,
      p.reason,
      p.rejected ? "danger" : ""
    );
  } else if (evtName === "tool_call") {
    appendCard(`调用工具：${p.tool_name}`, `<pre>${JSON.stringify(p.arguments, null, 2)}</pre>`);
  } else if (evtName === "guard_decision") {
    const blocked = p.status === "BLOCKED";
    appendCard(
      `SQL 护栏审计：${p.status}`,
      `动作: ${(p.guard_actions || []).join(", ") || "ALLOW"} | 行数: ${p.row_count || 0}` +
        (p.error_message ? `<br/>原因: ${p.error_message}` : ""),
      blocked ? "danger" : ""
    );
  } else if (evtName === "subagent_progress") {
    appendCard(
      `并行 Sub-Agent [${p.branch_id}]：${p.status}`,
      p.summary || p.hypothesis || ""
    );
  } else if (evtName === "self_correct") {
    appendCard("结构化自纠错", JSON.stringify(p), "warn");
  } else if (evtName === "approval_required") {
    const card = appendCard(
      `等待人工审批（ticket=${p.ticket_id}）`,
      `预估扫描行数: ${p.estimated_rows}<pre>${p.rewritten_sql || ""}</pre>
       <div style="margin-top:8px;display:flex;gap:8px;">
         <button class="mini-btn" data-approve="1">批准并继续执行</button>
         <button class="mini-btn warn" data-approve="0">驳回</button>
       </div>`,
      "warn"
    );
    card.querySelectorAll("button[data-approve]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const approve = btn.dataset.approve === "1";
        const r = await fetch(`/api/v1/approvals/${p.ticket_id}/decide`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approve, approver_id: "ui_reviewer", comment: "控制台审批" }),
        });
        await consumeSseResponse(r);
      });
    });
  } else if (evtName === "final_answer") {
    const ev = p.evidence || {};
    const card = appendCard(
      `最终答复（${p.status}）`,
      `<p>${p.answer}</p>
       <div class="muted">句柄: ${(ev.active_handles || []).join(", ") || "无"} | 血缘: ${(ev.lineage_tables || []).join(", ") || "无"}</div>
       ${(ev.executed_sqls || []).length ? `<pre>${ev.executed_sqls.join("\n\n")}</pre>` : ""}
       <div style="margin-top:8px;">
         <button class="mini-btn warn" id="fb_${p.run_id}">点踩记录分歧</button>
       </div>`,
      p.status === "REJECTED" ? "danger" : ""
    );
    const fbBtn = card.querySelector(`#fb_${p.run_id}`);
    fbBtn?.addEventListener("click", async () => {
      await fetch("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_id: p.run_id,
          category: "semantic_metric_gap",
          human_fix: "控制台人工点踩记录待优化样本",
        }),
      });
      fbBtn.textContent = "已记入分歧台账";
      fbBtn.disabled = true;
      await loadRsiLedger();
    });
  } else if (evtName === "error") {
    appendCard("运行告警", JSON.stringify(p), "danger");
  }
}

async function sendQuery(query) {
  const userMsg = document.createElement("div");
  userMsg.className = "msg-user";
  userMsg.textContent = `[${roleSelect.value}] ${query}`;
  timeline.appendChild(userMsg);

  const res = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-User-Id": "ui_" + roleSelect.value,
      "X-User-Role": roleSelect.value,
    },
    body: JSON.stringify({ query, session_id: sessionId, user_role: roleSelect.value }),
  });
  await consumeSseResponse(res);
}

async function loadTrace(runId) {
  const res = await fetch(`/api/v1/runs/${runId}`);
  if (!res.ok) return;
  const data = await res.json();
  const list = document.getElementById("traceList");
  const traces = data.traces || [];
  const maxMs = Math.max(1, ...traces.map((t) => t.latency_ms || 1));
  list.innerHTML = traces
    .map(
      (t) => `
      <div class="evt-card">
        <div><strong>Step ${t.step_index} | ${t.component}</strong> (${t.tool_name || "-"}) — ${t.latency_ms}ms ${t.guard_action ? `[${t.guard_action}]` : ""}</div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, (t.latency_ms / maxMs) * 100)}%"></div></div>
      </div>`
    )
    .join("");
}

async function loadCatalog() {
  const res = await fetch("/api/v1/semantic/catalog");
  const data = await res.json();
  document.getElementById("activeSemVer").textContent = data.active_version;
  document.getElementById("catalogView").innerHTML = `
    <div class="evt-card"><strong>物理与逻辑表（共 ${data.tables.length} 张）</strong><div>${data.tables.slice(0, 8).map((t) => `${t.table_name}(${t.layer})`).join(", ")} ...</div></div>
    <div class="evt-card"><strong>血缘边（${data.lineage.length} 条）</strong><pre>${data.lineage.slice(0, 8).map((e) => `${e.source_table} -> ${e.target_table}`).join("\n")}</pre></div>
  `;
}

async function loadRsiLedger() {
  const res = await fetch("/api/v1/rsi/ledger");
  const data = await res.json();
  document.getElementById("rsiLedgerOutput").innerHTML =
    `<div class="evt-card"><strong>分歧台账 (${data.divergences.length})</strong><pre>${JSON.stringify(data.divergences.slice(0, 5), null, 2)}</pre></div>` +
    `<div class="evt-card"><strong>SIM 账本 (${data.sim_ledger.length})</strong><pre>${JSON.stringify(data.sim_ledger.slice(0, 5), null, 2)}</pre></div>`;
}

document.getElementById("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = queryInput.value.trim();
  if (!q) return;
  queryInput.value = "";
  await sendQuery(q);
});

document.querySelectorAll(".quick-prompts button").forEach((btn) => {
  btn.addEventListener("click", () => sendQuery(btn.dataset.q));
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab, .tab-body").forEach((el) => el.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(tab.dataset.tab).classList.add("active");
  });
});

document.getElementById("refreshTraceBtn").addEventListener("click", () => lastRunId && loadTrace(lastRunId));
document.getElementById("loadCatalogBtn").addEventListener("click", loadCatalog);
document.getElementById("rollbackSemBtn").addEventListener("click", async () => {
  const r = await fetch("/api/v1/semantic/rollback", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-User-Role": "engineer" },
    body: JSON.stringify({}),
  });
  if (r.ok) { await refreshHealth(); await loadCatalog(); }
});
document.getElementById("runEvalBtn").addEventListener("click", async () => {
  document.getElementById("evalOutput").innerHTML = `<div class="evt-card">正在运行 G1~G4 四组消融 50 题评测...</div>`;
  const r = await fetch("/api/v1/evals/run", { method: "POST" });
  const data = await r.json();
  document.getElementById("evalOutput").innerHTML = `<div class="evt-card"><strong>G1~G4 消融结果</strong><pre>${JSON.stringify(data, null, 2)}</pre></div>`;
});
document.getElementById("runRsiBtn").addEventListener("click", async () => {
  await fetch("/api/v1/rsi/run", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-User-Role": "engineer" },
    body: JSON.stringify({}),
  });
  await loadRsiLedger();
});

refreshHealth();
loadCatalog();
loadRsiLedger();
