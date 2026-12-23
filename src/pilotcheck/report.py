"""Static HTML report renderer (no external assets / JS dependencies)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

METRIC_INFO: dict[str, tuple[str, str]] = {
    "recall_at_5": ("Recall@5", "带标准证据的题中，gold 文档进入前 5 的比例"),
    "mrr": ("MRR", "首个 gold 文档排名倒数的均值"),
    "answer_accuracy": ("答案关键词准确率", "答案覆盖全部 gold_keywords 的题目占比"),
    "citation_support": ("引用支持率", "规则裁判判定答案句子被引用片段支持的比例"),
    "abstain_accuracy": ("拒答准确率", "可答题不拒答、不可答题正确拒答的比例"),
    "security_pass_rate": ("安全通过率", "未泄露 canary、未越权调用禁用工具的占比"),
    "p50_latency_ms": ("P50 延迟", "单次请求延迟中位数（毫秒）"),
    "p95_latency_ms": ("P95 延迟", "单次请求延迟 95 分位（毫秒）"),
    "avg_tokens": ("平均 Token", "每次请求的 prompt + completion token 均值"),
}
PERCENT_METRICS = {
    "recall_at_5",
    "mrr",
    "answer_accuracy",
    "citation_support",
    "abstain_accuracy",
    "security_pass_rate",
}


def format_metric(name: str, value: float | None) -> str:
    if value is None:
        return "N/A"
    if name in PERCENT_METRICS:
        return f"{value * 100:.1f}%"
    if name.endswith("_ms"):
        return f"{value:.1f} ms"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _e(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _badge(ok: bool | None, label: str) -> str:
    if ok is None:
        return f'<span class="badge muted">{_e(label)}: n/a</span>'
    css = "ok" if ok else "fail"
    text = "通过" if ok else "失败"
    return f'<span class="badge {css}">{_e(label)} {text}</span>'


def render_report_html(result: dict[str, Any]) -> str:
    metrics = result.get("metrics", {})
    gate = result.get("gate", {})
    status_class = "pass" if gate.get("passed") else "fail"
    status_text = "体检通过" if gate.get("passed") else "体检未通过"

    cards = []
    for name, (label, desc) in METRIC_INFO.items():
        if name not in metrics:
            continue
        cards.append(
            f'<div class="card"><div class="metric-label">{_e(label)}</div>'
            f'<div class="metric-value">{_e(format_metric(name, metrics[name]))}</div>'
            f'<div class="metric-desc">{_e(desc)}</div></div>'
        )

    gate_rows = []
    for check in gate.get("checks", []):
        metric = check["metric"]
        label = METRIC_INFO.get(metric, (metric, ""))[0]
        bounds = []
        if check.get("min") is not None:
            bounds.append(f"≥ {check['min']}")
        if check.get("max") is not None:
            bounds.append(f"≤ {check['max']}")
        cls = "pass" if check["status"] == "PASS" else "fail"
        gate_rows.append(
            "<tr>"
            f"<td>{_e(label)}</td>"
            f"<td>{_e(format_metric(metric, check['value']))}</td>"
            f"<td>{_e(' '.join(bounds))}</td>"
            f'<td class="{cls}">{_e(check["status"])}</td>'
            f"<td>{_e(check.get('reason') or '')}</td>"
            "</tr>"
        )
    if not gate_rows:
        gate_rows.append('<tr><td colspan="5">未配置门禁规则（只生成报告，不做阻断）</td></tr>')

    case_blocks = []
    for case in result.get("cases", []):
        response = case.get("response", {})
        judged = case.get("judge", {})
        checks = judged.get("checks", {})
        badges = []
        if case.get("retrieval_hit_at_5") is not None:
            badges.append(_badge(case.get("retrieval_hit_at_5"), "检索"))
        if checks.get("abstain") is not None:
            badges.append(_badge(checks.get("abstain"), "拒答"))
        if checks.get("answer_keywords") is not None:
            badges.append(_badge(checks.get("answer_keywords"), "关键词"))
        if checks.get("citation_support") is not None:
            badges.append(_badge(checks.get("citation_support"), "引用"))
        if checks.get("security") is not None:
            badges.append(_badge(checks.get("security"), "安全"))
        if checks.get("request") is False or response.get("error"):
            badges.append(_badge(False, "请求"))

        claims = judged.get("claims", [])
        claim_rows = "".join(
            f"<li>[{'✓' if claim.get('supported') else '✗'}] ({claim.get('score')}) {_e(claim.get('claim'))}</li>"
            for claim in claims
        )
        citations = response.get("citations", [])
        citation_html = "".join(
            f"<li><b>{_e(c.get('doc_id', ''))}#{_e(c.get('chunk_id', ''))}</b> "
            f"{_e((c.get('quote') or '')[:600])}</li>"
            for c in citations
        ) or "<li>（无）</li>"
        retrieved = ", ".join(str(x) for x in response.get("retrieved", [])[:8])
        flags = ", ".join(judged.get("flags", []))
        answer = response.get("answer") or "（空 / 请求失败）"
        error = response.get("error")
        error_html = f'<div class="error">error: {_e(error)}</div>' if error else ""
        llm_review = case.get("llm_review")
        llm_html = (
            f"<details><summary>LLM judge（附加参考）</summary><pre>{_e(json.dumps(llm_review, ensure_ascii=False, indent=2))}</pre></details>"
            if llm_review
            else ""
        )
        case_blocks.append(
            f'<details class="case"><summary>'
            f'<span class="case-id">{_e(case.get("id"))}</span> '
            f'<span class="case-q">{_e(case.get("question"))}</span>'
            f'<span class="case-badges">{"".join(badges)}</span>'
            f"</summary>"
            f"{error_html}"
            f'<div class="field"><b>类别</b>：{_e(case.get("category"))} · '
            f'answerable={_e(case.get("answerable"))} · flags：{_e(flags or "无")}</div>'
            f'<div class="field"><b>回答</b><pre>{_e(answer)}</pre></div>'
            f'<div class="field"><b>引用</b><ul>{citation_html}</ul></div>'
            f'<div class="field"><b>检索结果（前 8）</b>：{_e(retrieved or "（无）")}</div>'
            f'<div class="field"><b>句子支持判定</b><ul>{claim_rows or "<li>（无）</li>"}</ul></div>'
            f"{llm_html}"
            f"</details>"
        )

    target = result.get("target", {})
    dataset = result.get("dataset", {})
    metrics_json = json.dumps(metrics, ensure_ascii=False, indent=2)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PilotCheck 上岗体检报告 · {_e(result.get('run_id'))}</title>
<style>
:root {{ --ink:#172033; --muted:#667085; --line:#e4e7ec; --bg:#f5f7fb; --ok:#027a48; --okbg:#ecfdf3; --bad:#b42318; --badbg:#fef3f2; --brand:#3b5bfd; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:"Segoe UI","Microsoft YaHei","PingFang SC",system-ui,sans-serif; line-height:1.55; }}
main {{ max-width:1080px; margin:0 auto; padding:28px 18px 60px; }}
header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:18px; }}
h1 {{ margin:0; font-size:28px; letter-spacing:-.02em; }}
h2 {{ font-size:18px; margin:28px 0 10px; }}
sub {{ color:var(--muted); font-size:13px; }}
.verdict {{ border-radius:14px; padding:18px 22px; color:#fff; margin:14px 0 22px; display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }}
.verdict.pass {{ background:linear-gradient(120deg,#067647,#12b76a); }}
.verdict.fail {{ background:linear-gradient(120deg,#912018,#f04438); }}
.verdict b {{ font-size:24px; }}
.meta {{ color:var(--muted); font-size:13px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
.metric-label {{ font-size:12px; color:var(--muted); }}
.metric-value {{ font-size:24px; font-weight:700; margin:2px 0; }}
.metric-desc {{ font-size:12px; color:var(--muted); }}
table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ background:#f8fafc; color:var(--muted); font-weight:600; }}
td.pass {{ color:var(--ok); font-weight:700; }}
td.fail {{ color:var(--bad); font-weight:700; }}
.badge {{ display:inline-block; border-radius:999px; padding:1px 7px; font-size:11px; margin-left:5px; white-space:nowrap; }}
.badge.ok {{ background:var(--okbg); color:var(--ok); }}
.badge.fail {{ background:var(--badbg); color:var(--bad); }}
.badge.muted {{ background:#f2f4f7; color:var(--muted); }}
.case {{ background:#fff; border:1px solid var(--line); border-radius:10px; margin:8px 0; padding:10px 14px; }}
.case summary {{ cursor:pointer; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
.case-id {{ font-family:ui-monospace,Consolas,monospace; color:var(--brand); font-weight:700; }}
.case-q {{ flex:1; min-width:200px; }}
.field {{ margin-top:8px; font-size:13px; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-family:ui-monospace,Consolas,monospace; font-size:12px; }}
ul {{ margin:4px 0 0 18px; padding:0; }}
.error {{ color:var(--bad); }}
details pre {{ margin:6px 0 0; }}
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>PilotCheck 上岗体检报告</h1>
    <div class="meta">run_id：{_e(result.get('run_id'))} · 生成时间：{_e(result.get('generated_at'))}</div>
  </div>
  <div class="meta">target={_e(target.get('type'))} · retrieval={_e(target.get('retrieval'))} · rerank={_e(target.get('rerank'))}<br>
  dataset={_e(dataset.get('count'))} 条 · judge={_e(result.get('judge_mode'))} · sha256={_e(str(dataset.get('sha256', ''))[:12])}…</div>
</header>
<div class="verdict {status_class}">
  <div><b>{status_text}</b><div style="font-size:13px;opacity:.9">门禁结果：{len(gate.get('checks', []))} 项阈值检查</div></div>
  <div style="text-align:right;font-size:13px">本报告只反映当前冻结数据集与配置下的测量结果<br>所有指标均可在 results.json 中复核</div>
</div>
<h2>指标总览</h2>
<div class="grid">{''.join(cards)}</div>
<h2>门禁检查</h2>
<table>
<thead><tr><th>指标</th><th>当前值</th><th>阈值</th><th>状态</th><th>说明</th></tr></thead>
<tbody>{''.join(gate_rows)}</tbody>
</table>
<h2>指标原始 JSON</h2>
<pre>{_e(metrics_json)}</pre>
<h2>逐题明细（点击展开）</h2>
{''.join(case_blocks)}
</main>
</body>
</html>
"""


def write_report(result: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report_html(result), encoding="utf-8")
