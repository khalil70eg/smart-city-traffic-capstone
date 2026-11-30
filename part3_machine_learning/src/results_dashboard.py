"""Build a self-contained, interactive HTML dashboard from Part 3 reports and result tables."""
import base64
import csv
import html
import json
import logging
import re
from pathlib import Path
from typing import Dict, List

from . import config
from .logging_config import setup_logging

logger = logging.getLogger(__name__)

TABLE_FILES = {
    "regression": "task1_regression_metrics.csv",
    "classification": "task1_classification_metrics.csv",
    "sequence": "task3_sequence_model_metrics.csv",
    "clusters": "task2_kmeans_cluster_profiles.csv",
    "rules": "task2_association_rules_top.csv",
    "recommendations": "task5_example_recommendations.csv",
    "versions": "task6_model_versions.csv",
    "coverage": "task7_coverage_by_year.csv",
    "regression_slices": "task7_regression_error_by_slice.csv",
    "classification_slices": "task7_classification_by_slice.csv",
    "shap": "task3_shap_importance.csv",
    "feature_psi": "task6_feature_psi.csv",
}

IMAGE_FILES = {
    "regression": "task1_regression_actual_vs_predicted.png",
    "classification": "task1_classification_roc_confusion.png",
    "clusters": "task2_kmeans_clusters_pca.png",
    "k_selection": "task2_kmeans_k_selection.png",
    "lstm": "task3_lstm_training_and_predictions.png",
    "shap": "task3_shap_summary.png",
    "shap_bar": "task3_shap_bar.png",
    "recommendations": "task5_hourly_profiles.png",
    "drift": "task6_drift_psi.png",
    "fairness": "task7_mae_by_hour.png",
}

IMAGE_TITLES = {
    "task1_regression_actual_vs_predicted.png": "Task 1 · Regression: actual vs predicted",
    "task1_classification_roc_confusion.png": "Task 1 · Classification: ROC and confusion matrix",
    "task2_kmeans_clusters_pca.png": "Task 2 · K-means clusters (PCA projection)",
    "task2_kmeans_k_selection.png": "Task 2 · K-means k selection",
    "task3_lstm_training_and_predictions.png": "Task 3 · LSTM training and predictions",
    "task3_shap_bar.png": "Task 3 · SHAP feature importance",
    "task3_shap_summary.png": "Task 3 · SHAP summary",
    "task5_hourly_profiles.png": "Task 5 · Predicted hourly traffic profiles",
    "task6_drift_psi.png": "Task 6 · Feature drift (PSI)",
    "task7_mae_by_hour.png": "Task 7 · Regression MAE by hour",
}


def _read_csv(name: str) -> List[Dict[str, str]]:
    path = config.TABLES_DIR / name
    if not path.exists():
        logger.warning("Dashboard data table is missing: %s", path)
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> Dict:
    if not path.exists():
        logger.warning("Dashboard JSON source is missing: %s", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _image_data(name: str) -> str:
    path = config.FIGURES_DIR / name
    if not path.exists():
        logger.warning("Dashboard figure is missing: %s", path)
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


def _inline_markdown(text: str) -> str:
    safe = html.escape(text)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"\*(.+?)\*", r"<em>\1</em>", safe)
    return safe


def _markdown_to_html(markdown: str) -> str:
    """Render the report subset used here (headings, paragraphs, lists, and pipe tables) safely."""
    lines = markdown.splitlines()
    result: List[str] = []
    paragraph: List[str] = []
    table_rows: List[List[str]] = []
    in_list = False

    def flush_paragraph() -> None:
        if paragraph:
            result.append("<p>" + " ".join(_inline_markdown(line.strip()) for line in paragraph) + "</p>")
            paragraph.clear()

    def flush_table() -> None:
        if not table_rows:
            return
        rows = [row for row in table_rows if not all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in row)]
        if rows:
            result.append("<div class='report-table-wrap'><table class='report-table'><thead><tr>")
            result.extend("<th>" + _inline_markdown(cell.strip()) + "</th>" for cell in rows[0])
            result.append("</tr></thead><tbody>")
            for row in rows[1:]:
                result.append("<tr>")
                result.extend("<td>" + _inline_markdown(cell.strip()) + "</td>" for cell in row)
                result.append("</tr>")
            result.append("</tbody></table></div>")
        table_rows.clear()

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            result.append("</ul>")
            in_list = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            close_list()
            table_rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
            continue
        flush_table()
        if stripped.startswith("#"):
            flush_paragraph()
            close_list()
            level = min(len(stripped) - len(stripped.lstrip("#")), 4)
            title = stripped[level:].strip()
            result.append(f"<h{level}>{_inline_markdown(title)}</h{level}>")
        elif stripped.startswith("- ") or stripped.startswith("* "):
            flush_paragraph()
            if not in_list:
                result.append("<ul>")
                in_list = True
            result.append("<li>" + _inline_markdown(stripped[2:]) + "</li>")
        elif stripped in ("---", "***"):
            flush_paragraph()
            close_list()
            result.append("<hr>")
        elif not stripped:
            flush_paragraph()
            close_list()
        else:
            close_list()
            paragraph.append(stripped)
    flush_paragraph()
    close_list()
    flush_table()
    return "\n".join(result)


def dashboard_data() -> Dict:
    """Load every dashboard source and embed available report text/figures."""
    tables = {key: _read_csv(filename) for key, filename in TABLE_FILES.items()}
    monitoring = _read_json(config.REPORTS_DIR / "monitoring_report.json")
    model_card = _read_json(config.MODELS_DIR / "model_card.json")
    reports = {}
    for key, filename in (("capstone", "capstone_report.md"), ("fairness", "bias_fairness_report.md"),
                          ("versions", "model_versions.md")):
        path = config.REPORTS_DIR / filename
        reports[key] = _markdown_to_html(path.read_text(encoding="utf-8")) if path.exists() else "<p>Report not found.</p>"
    images = {key: _image_data(filename) for key, filename in IMAGE_FILES.items()}
    figures = [
        {"filename": path.name, "title": IMAGE_TITLES.get(path.name, path.stem.replace("_", " ").title()),
         "src": _image_data(path.name)}
        for path in sorted(config.FIGURES_DIR.glob("*.png"))
    ]
    return {"tables": tables, "monitoring": monitoring, "model_card": model_card, "reports": reports,
            "images": images, "figures": figures}


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>I-94 Traffic Intelligence | Results Dashboard</title>
<style>
:root{--ink:#172b4d;--muted:#60718a;--navy:#102a43;--blue:#2875b9;--cyan:#2bb3c0;--paper:#f4f7fb;--card:#fff;--line:#dce5ef;--green:#14804a;--red:#bd3340;--amber:#ad6a00;--shadow:0 6px 20px #16324f12}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 "Segoe UI",Arial,sans-serif}
.top{background:linear-gradient(115deg,#102a43,#176c94 70%,#1b9c9b);color:white;padding:28px max(24px,calc((100vw - 1320px)/2));}
.top h1{font-size:clamp(25px,3vw,38px);margin:0 0 4px;letter-spacing:-.4px}.top p{margin:5px 0;color:#d9edf7}.eyebrow{text-transform:uppercase;letter-spacing:1.6px;font-size:11px;font-weight:700;color:#9be2e4}
.layout{max-width:1320px;margin:auto;padding:20px 24px 48px}.nav{display:flex;gap:7px;overflow-x:auto;border-bottom:1px solid var(--line);margin:0 0 22px;padding-bottom:10px}
.nav button,.button{border:0;border-radius:8px;padding:10px 15px;background:#e8eef5;color:#354b65;font-weight:650;cursor:pointer;white-space:nowrap}
.nav button.active,.button.primary{background:var(--navy);color:white}.nav button:hover,.button:hover{filter:brightness(.96)}
.panel{display:none}.panel.active{display:block}.grid{display:grid;gap:16px}.kpis{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:18px}.two{grid-template-columns:repeat(2,minmax(0,1fr))}.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:18px;box-shadow:var(--shadow);min-width:0}.card h2,.card h3{margin:0 0 12px;color:var(--navy)}.card h2{font-size:19px}.card h3{font-size:15px}
.kpi-label{font-size:12px;color:var(--muted);font-weight:650;text-transform:uppercase;letter-spacing:.5px}.kpi-value{font-size:29px;font-weight:750;margin:4px 0;color:var(--navy)}.kpi-note{font-size:12px;color:var(--muted)}
.status{display:inline-flex;padding:5px 10px;border-radius:999px;font-weight:750;font-size:12px}.pass{background:#e2f5e9;color:#12643d}.alert{background:#fde8e8;color:#a1212d}.watch{background:#fff2d6;color:#815200}
.banner{border-left:4px solid #d89c25;background:#fff8e9;padding:14px 16px;border-radius:7px;margin:12px 0 18px}.banner strong{color:#684900}
.muted{color:var(--muted)}.small{font-size:12px}.chart{width:100%;height:280px;display:block}.chart.tall{height:340px}.chart-label{font-size:12px;color:var(--muted)}
.toolbar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0 14px}.toolbar label{font-size:12px;font-weight:700;color:var(--muted)}select,input{font:inherit;border:1px solid var(--line);border-radius:7px;padding:8px 10px;color:var(--ink);background:white}input{min-width:180px}
.table-wrap{overflow:auto;max-height:520px;border:1px solid var(--line);border-radius:9px}table{border-collapse:collapse;width:100%;background:white;font-size:13px}th,td{padding:9px 10px;border-bottom:1px solid #e8edf3;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#edf3f8;color:#253f5a;z-index:1;cursor:pointer;white-space:nowrap}tbody tr:hover{background:#f4f9fd}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;background:#edf3f8;font-size:11px}.tabs-note{font-size:13px;color:var(--muted);margin:0 0 14px}
.figure{width:100%;height:auto;border-radius:8px;border:1px solid var(--line);background:white}.image-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.image-card h3{margin-bottom:10px}
.rec-message{background:#edf8fb;border-left:4px solid var(--cyan);padding:14px;border-radius:8px;margin:12px 0;font-size:16px}
.report-list{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0 18px}.report-list a{background:#edf3f8;border-radius:8px;padding:9px 13px;text-decoration:none;color:#175885;font-weight:650}
details.report{margin:12px 0;background:white;border:1px solid var(--line);border-radius:10px;padding:0 16px;box-shadow:var(--shadow)}details.report summary{cursor:pointer;padding:15px 0;font-weight:750;color:var(--navy)}details.report[open] summary{border-bottom:1px solid var(--line)}
.report-content{padding:6px 0 18px;max-height:75vh;overflow:auto}.report-content h1,.report-content h2,.report-content h3{color:var(--navy);margin-top:22px}.report-content p{margin:9px 0}.report-content ul{padding-left:24px}.report-table-wrap{overflow:auto;margin:10px 0}.report-table{font-size:12px;min-width:600px}.report-table th{position:static}.report-content hr{border:0;border-top:1px solid var(--line);margin:22px 0}
.footer{margin-top:22px;color:var(--muted);font-size:12px;text-align:center}.empty{padding:22px;color:var(--muted);text-align:center}
@media(max-width:850px){.kpis{grid-template-columns:repeat(2,1fr)}.two,.three,.image-grid{grid-template-columns:1fr}.layout{padding:16px}.top{padding:22px 18px}}
@media(max-width:480px){.kpis{grid-template-columns:1fr 1fr}.kpi-value{font-size:23px}.nav button{padding:9px 11px}}
</style>
</head>
<body>
<header class="top">
  <div class="eyebrow">Smart City Mobility · Capstone Part 3</div>
  <h1>I-94 Traffic Intelligence</h1>
  <p>Interactive view of model performance, traffic patterns, recommendations, monitoring and responsible AI.</p>
  <p class="small" id="generated"></p>
</header>
<main class="layout">
  <nav class="nav" aria-label="Dashboard sections">
    <button class="active" data-tab="overview">Overview</button><button data-tab="models">Model results</button>
    <button data-tab="patterns">Traffic patterns</button><button data-tab="recommendations">Recommendations</button>
    <button data-tab="monitoring">Monitoring</button><button data-tab="fairness">Fairness</button>
    <button data-tab="figures">All figures</button><button data-tab="reports">Reports</button>
  </nav>

  <section class="panel active" id="overview">
    <div class="grid kpis" id="kpis"></div>
    <div class="banner"><strong>Important:</strong> no real accident dataset was available or sourced. The “high risk” classifier uses a proxy label derived from congestion and weather; it is not an accident prediction. Do not use it for safety-critical decisions.</div>
    <div class="grid two">
      <article class="card"><h2>Regression model comparison</h2><canvas class="chart" id="overviewRegression"></canvas></article>
      <article class="card"><h2>Monitoring at a glance</h2><div id="monitorSummary"></div><p class="small muted">The real hold-out year sets system status; simulated drift batches are alerting drills.</p></article>
    </div>
    <div class="card" style="margin-top:16px"><h2>What this project demonstrates</h2><p>Supervised traffic-volume and proxy classification models; K-means clustering and association rules; an LSTM with SHAP on a comparable tree model; MLflow tracking and model versions; timing recommendations; FastAPI serving; and feature/error drift monitoring.</p><p class="muted small">Use the tabs above to filter and inspect each result. Full methodology and caveats are in Reports.</p></div>
  </section>

  <section class="panel" id="models">
    <div class="grid three kpis" id="modelKpis"></div>
    <div class="grid two">
      <article class="card"><h2>Regression · MAE (lower is better)</h2><canvas class="chart" id="regressionChart"></canvas></article>
      <article class="card"><h2>Proxy classification · F1 and ROC AUC</h2><canvas class="chart" id="classificationChart"></canvas></article>
    </div>
    <div class="grid two" style="margin-top:16px">
      <article class="card"><h2>Next-hour sequence prediction</h2><canvas class="chart" id="sequenceChart"></canvas></article>
      <article class="card"><h2>SHAP: strongest feature drivers</h2><canvas class="chart" id="shapChart"></canvas></article>
    </div>
    <div class="image-grid" style="margin-top:16px" id="modelImages"></div>
    <article class="card" style="margin-top:16px"><h2>Registered model versions</h2><div class="table-wrap" id="versionsTable"></div></article>
  </section>

  <section class="panel" id="patterns">
    <div class="grid two">
      <article class="card"><h2>Traffic condition clusters</h2><p class="tabs-note">Cluster mean volumes are descriptive segments, not accident groups.</p><canvas class="chart tall" id="clusterChart"></canvas></article>
      <article class="card"><h2>K-means cluster profiles</h2><div class="table-wrap" id="clustersTable"></div></article>
    </div>
    <article class="card" style="margin-top:16px"><h2>Association rules by congestion category</h2><div class="toolbar"><label for="ruleCategory">Outcome</label><select id="ruleCategory"><option value="">All categories</option></select><input id="ruleSearch" type="search" placeholder="Search rules or conditions"></div><div class="table-wrap" id="rulesTable"></div></article>
  </section>

  <section class="panel" id="recommendations">
    <div class="card"><h2>Explore travel timing</h2><p class="tabs-note">One corridor: recommendations are for travel timing, not route choice. Prediction target is traffic volume, not journey time.</p>
      <div class="toolbar"><label for="recDay">Day type</label><select id="recDay"></select><label for="recWeather">Weather</label><select id="recWeather"></select><label for="recMonth">Month</label><select id="recMonth"></select></div>
      <div id="recommendationDetail"></div><canvas class="chart" id="recommendationChart"></canvas>
      <h3>Example scenarios</h3><div class="table-wrap" id="recommendationsTable"></div>
    </div>
    <div class="image-grid" style="margin-top:16px" id="recommendationImages"></div>
  </section>

  <section class="panel" id="monitoring">
    <div class="grid kpis" id="monitorKpis"></div>
    <div class="banner"><strong>Alert rule:</strong> MAE ≥ 1.25× validation reference, or at least two monitored features with PSI ≥ 0.25. One shifted feature is a watch item.</div>
    <div class="grid two"><article class="card"><h2>Monitoring batches</h2><div class="table-wrap" id="monitorTable"></div></article>
    <article class="card"><h2>Feature drift (PSI)</h2><div class="table-wrap" id="psiTable"></div></article></div>
    <div class="image-grid" style="margin-top:16px" id="monitorImages"></div>
  </section>

  <section class="panel" id="fairness">
    <div class="grid two"><article class="card"><h2>Data coverage by year</h2><canvas class="chart" id="coverageChart"></canvas><div class="table-wrap" id="coverageTable"></div></article>
    <article class="card"><h2>Regression error by slice</h2><div class="toolbar"><label for="sliceType">Slice by</label><select id="sliceType"></select></div><div class="table-wrap" id="regSliceTable"></div></article></div>
    <article class="card" style="margin-top:16px"><h2>Proxy classification by slice</h2><div class="toolbar"><label for="classSliceType">Slice by</label><select id="classSliceType"></select></div><div class="table-wrap" id="classSliceTable"></div></article>
    <div class="banner"><strong>Fairness caveat:</strong> the dataset has no individual demographics, and the proxy label is structurally zero for clear/cloudy weather and night hours. Slice metrics show where this model performs unevenly; they cannot establish person-level fairness or real accident safety.</div>
    <div class="image-grid" id="fairnessImages"></div>
  </section>

  <section class="panel" id="figures">
    <article class="card"><h2>All generated figures</h2><p class="tabs-note">This gallery is populated from every PNG in <code>outputs/figures/</code>. Regenerate the dashboard after a pipeline run to include newly created figures.</p><div class="image-grid" id="allFigures"></div></article>
  </section>

  <section class="panel" id="reports">
    <article class="card"><h2>Reports and documentation</h2><p>Reports are also embedded below for quick reading. Use the links to open the original Markdown files.</p>
      <div class="report-list"><a href="../reports/capstone_report.md">Final capstone report ↗</a><a href="../reports/bias_fairness_report.md">Bias &amp; fairness report ↗</a><a href="../reports/model_versions.md">Model versions ↗</a><a href="../reports/monitoring_report.json">Monitoring JSON ↗</a><a href="../README.md">Project README ↗</a></div>
    </article>
    <details class="report"><summary>Final capstone report · methodology and findings</summary><article class="report-content">__CAPSTONE_REPORT__</article></details>
    <details class="report"><summary>Bias, fairness, governance and sustainability</summary><article class="report-content">__FAIRNESS_REPORT__</article></details>
    <details class="report"><summary>Model versions and validation scores</summary><article class="report-content">__VERSIONS_REPORT__</article></details>
  </section>
  <footer class="footer">Generated from the local Part 3 artifacts · self-contained HTML · no external chart libraries or network calls</footer>
</main>
<script id="dashboard-data" type="application/json">__DASHBOARD_DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("dashboard-data").textContent);
const T=D.tables||{}, M=D.monitoring||{}, CARD=D.model_card||{};
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=x=>{const n=Number(x);return Number.isFinite(n)?n:0};
const fmt=(x,d=1)=>Number.isFinite(Number(x))?Number(x).toLocaleString(undefined,{maximumFractionDigits:d}):"—";
const statusClass=s=>String(s||"").startsWith("PASS")?"pass":String(s||"").startsWith("ALERT")?"alert":"watch";
function table(rows,columns,opts={}){if(!rows||!rows.length)return "<div class='empty'>No result data found. Run <code>python run_all.py</code> first.</div>";
 const body=rows.map(r=>"<tr>"+columns.map(c=>{let v=r[c.key];if(c.render)v=c.render(v,r);else if(c.number&&v!==""&&v!==null)v=fmt(v,c.digits??2);return "<td>"+(v??"")+"</td>"}).join("")+"</tr>").join("");
 return "<table><thead><tr>"+columns.map(c=>"<th>"+esc(c.label)+"</th>").join("")+"</tr></thead><tbody>"+body+"</tbody></table>"}
function setTable(id,rows,cols){document.getElementById(id).innerHTML=table(rows,cols)}
function imageCard(key,title){const src=D.images?.[key];return src?"<article class='card image-card'><h3>"+esc(title)+"</h3><img class='figure' src='"+src+"' alt='"+esc(title)+"'></article>":""}
function canvasChart(id,labels,sets,opts={}){const canvas=document.getElementById(id);if(!canvas)return;const ctx=canvas.getContext("2d");const rect=canvas.getBoundingClientRect();const ratio=window.devicePixelRatio||1;canvas.width=Math.max(300,rect.width)*ratio;canvas.height=Math.max(220,rect.height)*ratio;ctx.scale(ratio,ratio);
 if(rect.width===0)return;
 const w=canvas.width/ratio,h=canvas.height/ratio,p={l:58,r:18,t:22,b:58};ctx.clearRect(0,0,w,h);ctx.font="12px Segoe UI, Arial";ctx.fillStyle="#60718a";ctx.strokeStyle="#dce5ef";
 let max=Math.max(1,...sets.flatMap(s=>s.values.map(v=>Number(v)||0)));if(opts.max)max=opts.max;const ticks=4;
 for(let i=0;i<=ticks;i++){const y=p.t+(h-p.t-p.b)*i/ticks;ctx.beginPath();ctx.moveTo(p.l,y);ctx.lineTo(w-p.r,y);ctx.stroke();ctx.fillText(fmt(max*(1-i/ticks),opts.digits??0),4,y+4)}
 const plotW=w-p.l-p.r,plotH=h-p.t-p.b,group=plotW/Math.max(1,labels.length),bw=Math.min(34,group/(sets.length+1));
 labels.forEach((label,i)=>{sets.forEach((s,j)=>{const v=Math.max(0,Number(s.values[i])||0),bh=(v/max)*plotH,x=p.l+i*group+group/2+(j-(sets.length-1)/2)*bw-bw/2,y=p.t+plotH-bh;ctx.fillStyle=s.color||"#2875b9";ctx.fillRect(x,y,bw,bh);ctx.fillStyle="#52657d";ctx.save();ctx.translate(x+bw/2,h-p.b+13);ctx.rotate(-Math.PI/5);ctx.textAlign="right";ctx.fillText(String(label).slice(0,24),0,0);ctx.restore();});
 });
 let lx=p.l;sets.forEach(s=>{ctx.fillStyle=s.color||"#2875b9";ctx.fillRect(lx,h-12,9,9);ctx.fillStyle="#52657d";ctx.fillText(s.name,lx+13,h-4);lx+=ctx.measureText(s.name).width+34;});
 canvas.title=opts.title||"Bar chart. Hover is not required; exact values are available in the tables.";
}
function redrawVisibleCharts(){
 const visible=id=>{const el=document.getElementById(id);return el&&el.getBoundingClientRect().width>0};
 const reg=T.regression||[],cl=T.classification||[],seq=T.sequence||[];
 if(visible("overviewRegression"))canvasChart("overviewRegression",reg.map(r=>r.model),[{name:"MAE",values:reg.map(r=>num(r.mae)),color:"#2875b9"}],{digits:0});
 if(visible("regressionChart"))canvasChart("regressionChart",reg.map(r=>r.model),[{name:"MAE",values:reg.map(r=>num(r.mae)),color:"#2875b9"}],{digits:0});
 if(visible("classificationChart"))canvasChart("classificationChart",cl.map(r=>r.model),[{name:"F1",values:cl.map(r=>num(r.f1)),color:"#2875b9"},{name:"ROC AUC",values:cl.map(r=>num(r.roc_auc)),color:"#2bb3c0"}],{max:1,digits:1});
 if(visible("sequenceChart"))canvasChart("sequenceChart",seq.map(r=>r.model),[{name:"MAE",values:seq.map(r=>num(r.mae)),color:"#7156a5"}],{digits:0});
 if(visible("shapChart")){const shap=(T.shap||[]).slice(0,8).reverse();canvasChart("shapChart",shap.map(r=>r.feature),[{name:"Mean |SHAP|",values:shap.map(r=>num(r.mean_abs_shap)),color:"#2e927d"}],{digits:0})}
 if(visible("clusterChart")){const clusters=T.clusters||[];canvasChart("clusterChart",clusters.map(r=>"C"+r.cluster),[{name:"Mean volume/hour",values:clusters.map(r=>num(r.mean_volume)),color:"#e18748"}],{digits:0})}
 if(visible("coverageChart")){const coverage=T.coverage||[];canvasChart("coverageChart",coverage.map(r=>r.year),[{name:"Missing hours %",values:coverage.map(r=>num(r.missing_hours_pct)),color:"#c87346"}],{max:100,digits:0})}
 if(visible("recommendationChart")){const rows=T.recommendations||[];const ds=document.getElementById("recDay"),ws=document.getElementById("recWeather"),ms=document.getElementById("recMonth");const row=rows.find(r=>r.day_type===ds.value&&r.weather===ws.value&&String(r.month)===String(ms.value))||rows.find(r=>r.day_type===ds.value&&r.weather===ws.value)||rows[0];if(row)canvasChart("recommendationChart",["Recommended window"],[{name:"Predicted volume",values:[num(row.predicted_volume)],color:"#2bb3c0"},{name:"Historical hourly mean",values:[num(row.historical_mean_volume)],color:"#7187a0"}],{digits:0})}
}
function populateSelect(id,values,labels){const s=document.getElementById(id);if(!s)return;s.innerHTML=values.map((v,i)=>"<option value='"+esc(v)+"'>"+esc(labels?labels[i]:v)+"</option>").join("")}
function init(){
 document.getElementById("generated").textContent=(M.generated_utc?"Monitoring snapshot "+M.generated_utc+" · ":"")+"Local results bundle · model "+(M.model||"not available");
 document.querySelectorAll(".nav button").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll(".nav button").forEach(x=>x.classList.toggle("active",x===b));document.querySelectorAll(".panel").forEach(x=>x.classList.toggle("active",x.id===b.dataset.tab));requestAnimationFrame(redrawVisibleCharts)}));
 const reg=T.regression||[],cl=T.classification||[],seq=T.sequence||[];
 const bestReg=[...reg].sort((a,b)=>num(a.mae)-num(b.mae))[0],bestClf=[...cl].sort((a,b)=>num(b.f1)-num(a.f1))[0],bestSeq=[...seq].sort((a,b)=>num(a.mae)-num(b.mae))[0];
 document.getElementById("kpis").innerHTML=[
  ["Regression MAE",fmt(bestReg?.mae),"best Task 1 model · vehicles/hour"],
  ["Proxy classifier F1",fmt(bestClf?.f1,3),"not a real accident prediction"],
  ["Next-hour MAE",fmt(bestSeq?.mae),"LSTM evaluation · vehicles/hour"],
  ["Hold-out monitoring",M.overall_status||"Not run",M.batches?.[0]?.rows?fmt(M.batches[0].rows,0)+" records":"no snapshot"]
 ].map((x,i)=>"<article class='card'><div class='kpi-label'>"+esc(x[0])+"</div><div class='kpi-value' "+(i===3?"style='font-size:19px'":"")+">"+esc(x[1])+"</div><div class='kpi-note'>"+esc(x[2])+"</div></article>").join("");
 document.getElementById("modelKpis").innerHTML=[
  ["Regression",bestReg?.model||"—","MAE "+fmt(bestReg?.mae)+" · R² "+fmt(bestReg?.r2,3)],
  ["Proxy classification",bestClf?.model||"—","F1 "+fmt(bestClf?.f1,3)+" · AUC "+fmt(bestClf?.roc_auc,3)],
  ["Sequence prediction",bestSeq?.model||"—","MAE "+fmt(bestSeq?.mae)+" · R² "+fmt(bestSeq?.r2,3)]
 ].map(x=>"<article class='card'><div class='kpi-label'>"+esc(x[0])+"</div><div class='kpi-value' style='font-size:19px'>"+esc(x[1])+"</div><div class='kpi-note'>"+esc(x[2])+"</div></article>").join("");
 canvasChart("overviewRegression",reg.map(r=>r.model),[{name:"MAE",values:reg.map(r=>num(r.mae)),color:"#2875b9"}],{digits:0});
 canvasChart("regressionChart",reg.map(r=>r.model),[{name:"MAE",values:reg.map(r=>num(r.mae)),color:"#2875b9"}],{digits:0});
 canvasChart("classificationChart",cl.map(r=>r.model),[{name:"F1",values:cl.map(r=>num(r.f1)),color:"#2875b9"},{name:"ROC AUC",values:cl.map(r=>num(r.roc_auc)),color:"#2bb3c0"}],{max:1,digits:1});
 canvasChart("sequenceChart",seq.map(r=>r.model),[{name:"MAE",values:seq.map(r=>num(r.mae)),color:"#7156a5"}],{digits:0});
 const shap=(T.shap||[]).slice(0,8).reverse();canvasChart("shapChart",shap.map(r=>r.feature),[{name:"Mean |SHAP|",values:shap.map(r=>num(r.mean_abs_shap)),color:"#2e927d"}],{digits:0});
 document.getElementById("modelImages").innerHTML=imageCard("regression","Regression predictions") + imageCard("classification","Proxy classifier ROC and confusion matrix")+imageCard("lstm","LSTM training and predictions")+imageCard("shap","SHAP summary")+imageCard("shap_bar","SHAP feature importance");
 setTable("versionsTable",T.versions||[],[{key:"registered_model",label:"Registered model"},{key:"version_label",label:"Version"},{key:"algorithm",label:"Algorithm"},{key:"is_champion",label:"Champion"},{key:"val_mae",label:"Validation MAE",number:true},{key:"test_mae",label:"Test MAE",number:true},{key:"test_f1",label:"Test F1",number:true},{key:"test_roc_auc",label:"Test ROC AUC",number:true}]);
 const clusters=T.clusters||[];canvasChart("clusterChart",clusters.map(r=>"C"+r.cluster),[{name:"Mean volume/hour",values:clusters.map(r=>num(r.mean_volume)),color:"#e18748"}],{digits:0});
 setTable("clustersTable",clusters,[{key:"cluster",label:"Cluster"},{key:"hours",label:"Hours",number:true,digits:0},{key:"share_pct",label:"Share %",number:true},{key:"mean_volume",label:"Mean volume",number:true,digits:0},{key:"median_hour",label:"Median hour",number:true,digits:0},{key:"dominant_weather",label:"Dominant weather"},{key:"proxy_high_risk_share",label:"Proxy risk share",number:true}]);
 document.getElementById("patterns").insertAdjacentHTML("beforeend","<div class='image-grid' style='margin-top:16px'>"+imageCard("k_selection","K-means k selection")+imageCard("clusters","K-means clusters (PCA)")+"</div>");
 const rules=T.rules||[];const categorySelect=document.getElementById("ruleCategory");[...new Set(rules.map(r=>String(r.consequents||"").replace("congestion=","")))].forEach(x=>categorySelect.insertAdjacentHTML("beforeend","<option value='"+esc(x)+"'>"+esc(x)+"</option>"));
 function renderRules(){const cat=categorySelect.value,q=document.getElementById("ruleSearch").value.toLowerCase();const rows=rules.filter(r=>(!cat||String(r.consequents).endsWith(cat))&&JSON.stringify(r).toLowerCase().includes(q)).slice(0,100);setTable("rulesTable",rows,[{key:"antecedents",label:"Conditions"},{key:"consequents",label:"Predicted congestion"},{key:"support",label:"Support",number:true,digits:3},{key:"confidence",label:"Confidence",number:true,digits:3},{key:"lift",label:"Lift",number:true,digits:3},{key:"plain_language",label:"Interpretation"}])}
 categorySelect.addEventListener("change",renderRules);document.getElementById("ruleSearch").addEventListener("input",renderRules);renderRules();
 const recommendations=T.recommendations||[];const daySelect=document.getElementById("recDay"),weatherSelect=document.getElementById("recWeather"),monthSelect=document.getElementById("recMonth");
 populateSelect("recDay",[...new Set(recommendations.map(r=>r.day_type))]);populateSelect("recWeather",[...new Set(recommendations.map(r=>r.weather))]);populateSelect("recMonth",[...new Set(recommendations.map(r=>r.month))]);
 function renderRecommendation(){const row=recommendations.find(r=>r.day_type===daySelect.value&&r.weather===weatherSelect.value&&String(r.month)===String(monthSelect.value))||recommendations.find(r=>r.day_type===daySelect.value&&r.weather===weatherSelect.value)||recommendations[0];if(!row){document.getElementById("recommendationDetail").innerHTML="<div class='empty'>Recommendation data missing. Run Task 5.</div>";return}
 document.getElementById("recommendationDetail").innerHTML="<div class='rec-message'>"+esc(row.recommendation)+"</div><p class='small muted'>Recommended window: <strong>"+esc(row.best_window)+"</strong> · estimated "+fmt(row.predicted_volume,0)+" vehicles/hour · "+fmt(row.reduction_vs_peak_pct)+"% below the scenario peak.</p>";
 canvasChart("recommendationChart",["Recommended window"],[{name:"Predicted volume",values:[num(row.predicted_volume)],color:"#2bb3c0"},{name:"Historical hourly mean",values:[num(row.historical_mean_volume)],color:"#7187a0"}],{digits:0});
 }
 [daySelect,weatherSelect,monthSelect].forEach(s=>s.addEventListener("change",renderRecommendation));renderRecommendation();
 setTable("recommendationsTable",recommendations,[{key:"day_type",label:"Day"},{key:"weather",label:"Weather"},{key:"month",label:"Month"},{key:"best_window",label:"Window"},{key:"predicted_volume",label:"Predicted volume",number:true,digits:0},{key:"historical_mean_volume",label:"Historical mean",number:true,digits:0},{key:"reduction_vs_peak_pct",label:"Below peak %",number:true},{key:"recommendation",label:"Recommendation"}]);
 document.getElementById("recommendationImages").innerHTML=imageCard("recommendations","Hourly profile comparison");
 const batches=M.batches||[];const live=batches[0]||{};document.getElementById("monitorSummary").innerHTML="<p><span class='status "+statusClass(M.overall_status)+"'>"+esc(M.overall_status||"Not run")+"</span></p><p>Hold-out MAE: <strong>"+fmt(live.mae)+"</strong> vehicles/hour ("+fmt(live.mae_ratio_vs_reference,2)+"× validation reference).</p><p>Alert drills detected: <strong>"+(M.alert_drills_detected?"Yes":"No")+"</strong></p><p class='small muted'>Watch items: "+esc((live.notes||[]).join("; ")||"None")+"</p>";
 document.getElementById("monitorKpis").innerHTML=[["Live status",M.overall_status||"Not run"],["Reference MAE",fmt(M.reference_mae),"vehicles/hour"],["Alert thresholds","PSI ≥ "+fmt(M.thresholds?.psi_alert,2)+" · MAE ratio ≥ "+fmt(M.thresholds?.mae_ratio_alert,2)],["Simulated alert drills",M.alert_drills_detected?"Detected":"Not detected"]].map(x=>"<article class='card'><div class='kpi-label'>"+esc(x[0])+"</div><div class='kpi-value' style='font-size:19px'>"+esc(x[1])+"</div><div class='kpi-note'>"+esc(x[2]||"")+"</div></article>").join("");
 setTable("monitorTable",batches,[{key:"batch",label:"Batch"},{key:"description",label:"Description"},{key:"status",label:"Status",render:v=>"<span class='status "+statusClass(v)+"'>"+esc(v)+"</span>"},{key:"mae",label:"MAE",number:true},{key:"mae_ratio_vs_reference",label:"MAE ratio",number:true,digits:2},{key:"max_psi",label:"Max PSI",number:true,digits:3},{key:"reasons",label:"Alert reasons",render:v=>esc((v||[]).join("; ")||"—")}]);
 const psiRows=T.feature_psi||[];const psiKeys=Object.keys(psiRows[0]||{}).filter(k=>k!=="");setTable("psiTable",psiRows,[{key:psiKeys[0],label:"Feature"},...psiKeys.slice(1).map(k=>({key:k,label:k,number:true,digits:3}))]);
 document.getElementById("monitorImages").innerHTML=imageCard("drift","PSI per monitoring batch");
 const coverage=T.coverage||[];canvasChart("coverageChart",coverage.map(r=>r.year),[{name:"Missing hours %",values:coverage.map(r=>num(r.missing_hours_pct)),color:"#c87346"}],{max:100,digits:0});setTable("coverageTable",coverage,[{key:"year",label:"Year"},{key:"rows",label:"Observed hours",number:true,digits:0},{key:"first",label:"From"},{key:"last",label:"To"},{key:"missing_hours_pct",label:"Missing %",number:true}]);
 const rs=T.regression_slices||[],cs=T.classification_slices||[];const types=[...new Set(rs.map(r=>r.slice_type))];populateSelect("sliceType",types);populateSelect("classSliceType",[...new Set(cs.map(r=>r.slice_type))]);
 function renderSlices(){const typ=document.getElementById("sliceType").value;setTable("regSliceTable",rs.filter(r=>r.slice_type===typ),[{key:"slice",label:"Slice"},{key:"n",label:"Rows",number:true,digits:0},{key:"mean_volume",label:"Mean volume",number:true,digits:0},{key:"mae",label:"MAE",number:true},{key:"relative_mae_pct",label:"Relative MAE %",number:true},{key:"bias_mean_error",label:"Bias",number:true}]);
 const ctyp=document.getElementById("classSliceType").value;setTable("classSliceTable",cs.filter(r=>r.slice_type===ctyp),[{key:"slice",label:"Slice"},{key:"n",label:"Rows",number:true,digits:0},{key:"positives",label:"Proxy positives",number:true,digits:0},{key:"recall",label:"Recall",number:true,digits:3},{key:"precision",label:"Precision",number:true,digits:3},{key:"false_positives",label:"False positives",number:true,digits:0},{key:"false_negatives",label:"False negatives",number:true,digits:0}])}
 document.getElementById("sliceType").addEventListener("change",renderSlices);document.getElementById("classSliceType").addEventListener("change",renderSlices);renderSlices();
 document.getElementById("fairnessImages").innerHTML=imageCard("fairness","Regression MAE by hour");
 document.getElementById("allFigures").innerHTML=(D.figures||[]).map(f=>"<article class='card image-card'><h3>"+esc(f.title)+"</h3><img class='figure' src='"+f.src+"' alt='"+esc(f.title)+"'><p class='small muted'>"+esc(f.filename)+"</p></article>").join("")||"<div class='empty'>No figures found. Run the pipeline first.</div>";
}
init();
window.addEventListener("resize",redrawVisibleCharts);
</script>
</body></html>"""


def render_results_dashboard() -> str:
    data = dashboard_data()
    serialized = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output = HTML_TEMPLATE.replace("__DASHBOARD_DATA__", serialized)
    output = output.replace("__CAPSTONE_REPORT__", data["reports"]["capstone"])
    output = output.replace("__FAIRNESS_REPORT__", data["reports"]["fairness"])
    output = output.replace("__VERSIONS_REPORT__", data["reports"]["versions"])
    return output


def main() -> None:
    setup_logging("results_dashboard")
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUTS_DIR / "monitoring_dashboard.html"
    path.write_text(render_results_dashboard(), encoding="utf-8")
    logger.info("Interactive results dashboard generated: %s", path)


if __name__ == "__main__":
    main()
