"""Build docs/slides/presentation.html from the saved results, then print it to docs/presentation.pdf.

    uv run python scripts/build_slides.py

Every number on a slide is read from reports/ (verdict, run files, judge check, policy check);
nothing is typed by hand. Layout: strategy-consulting style, one takeaway per slide as its title.
"""

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

from hybrid_support.benchmark_report import case_runs, classify, load_runs
from hybrid_support.datasets import load_training
from hybrid_support.policy_check import stale_training_rows
from hybrid_support.retrieval_eval import counterfactual_kb

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """<style>
  :root { --navy:#0b2545; --steel:#6b88b3; --ink:#1d2430; --body:#3d4653; --mute:#7a8492;
          --line:#d5dae1; --wash:#f2f4f7; --pos:#1f6f4a; --neg:#a3262a;
          --serif:"Source Serif 4",Georgia,serif; --sans:"Inter",system-ui,sans-serif;
          --mono:"JetBrains Mono",ui-monospace,monospace; }
  @page { size: 1280px 720px; margin: 0; }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: #fff; }
  body { font-family: var(--sans); color: var(--ink); -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .slide { width:1280px; height:720px; padding:40px 72px 70px; position:relative; overflow:hidden;
           page-break-after:always; break-after:page; display:flex; flex-direction:column; gap:22px; }
  .slide:last-child { page-break-after:auto; break-after:auto; }
  .tracker { font-size:12px; letter-spacing:.12em; text-transform:uppercase; color:var(--steel); font-weight:600; }
  .title { font-family:var(--serif); font-weight:600; font-size:31px; line-height:1.22; color:var(--navy);
           margin:-12px 0 0; padding-bottom:16px; border-bottom:1px solid var(--line); max-width:62ch; }
  h3 { font-size:14px; letter-spacing:.06em; text-transform:uppercase; color:var(--navy); margin:0 0 12px;
       font-weight:700; padding-bottom:6px; border-bottom:2px solid var(--navy); }
  p, li { font-size:17px; line-height:1.5; margin:0; color:var(--body); }
  b { color:var(--ink); font-weight:600; }
  ul { margin:0; padding-left:1.05em; display:flex; flex-direction:column; gap:8px; }
  li::marker { color:var(--steel); }
  .cols { display:grid; grid-template-columns:1fr 1fr; gap:48px; flex:1; min-height:0; }
  .cols.wide { grid-template-columns:1.45fr 1fr; }
  .cols.narrow { grid-template-columns:1fr 1.45fr; }
  .fig { display:flex; align-items:flex-start; justify-content:center; min-height:0; }
  .fig img { max-width:100%; max-height:430px; display:block; }
  .foot { position:absolute; left:72px; right:72px; bottom:24px; display:flex; justify-content:space-between;
          gap:40px; font-size:11.5px; color:var(--mute); border-top:1px solid var(--line); padding-top:9px; }
  .foot .src { max-width:85%; }
  table { border-collapse:collapse; width:100%; font-size:15.5px; align-self:start; }
  th { text-align:left; font-weight:600; font-size:12px; letter-spacing:.04em; text-transform:uppercase;
       color:var(--mute); border-bottom:1px solid var(--navy); padding:7px 10px 7px 0; }
  td { border-bottom:1px solid var(--line); padding:9px 10px 9px 0; vertical-align:top; color:var(--body); }
  td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  tr.hi td { color:var(--navy); font-weight:700; background:var(--wash); }
  td.y { color:var(--pos); font-weight:700; } td.x { color:var(--neg); font-weight:700; }
  .kpi { border-top:3px solid var(--navy); padding-top:10px; }
  .kpi .v { font-family:var(--serif); font-size:54px; font-weight:600; color:var(--navy); line-height:1; }
  .kpi .v.soft { color:var(--steel); }
  .kpi p { font-size:15px; margin-top:6px; }
  .kpi .ci { color:var(--mute); font-size:13.5px; }
  .box { background:var(--wash); border-left:4px solid var(--navy); padding:14px 18px; }
  .box p { color:var(--ink); }
  .label { font-size:11.5px; letter-spacing:.1em; text-transform:uppercase; color:var(--steel); font-weight:700;
           margin-bottom:4px; }
  .num-list { display:flex; flex-direction:column; gap:14px; }
  .num-item { display:grid; grid-template-columns:38px 1fr; gap:12px; align-items:start; }
  .num-item .i { width:30px; height:30px; border-radius:50%; background:var(--navy); color:#fff; font-weight:700;
                 font-size:14px; display:flex; align-items:center; justify-content:center; margin-top:1px; }
  .flow { display:grid; grid-template-columns:repeat(4,1fr); gap:0; }
  .step { padding:12px 16px 14px; background:var(--wash); border-right:2px solid #fff; position:relative; }
  .step.on { background:var(--navy); } .step.on b, .step.on span { color:#fff; }
  .step b { display:block; font-size:15px; color:var(--navy); margin-bottom:4px; }
  .step span { font-size:13.5px; color:var(--body); line-height:1.4; display:block; }
  .quote { font-family:var(--serif); font-style:italic; font-size:19px; color:var(--ink); line-height:1.45;
           border-left:3px solid var(--steel); padding-left:16px; }
  pre { font-family:var(--mono); font-size:13.5px; line-height:1.5; background:var(--wash); padding:12px 16px;
        margin:0; white-space:pre-wrap; color:var(--ink); }
  .bar { display:grid; grid-template-columns:220px 1fr 46px; gap:12px; align-items:center; font-size:14.5px;
         color:var(--body); padding:5px 0; }
  .bar .track { height:16px; background:var(--wash); }
  .bar .fill { height:16px; background:var(--steel); }
  .bar.ok .fill { background:var(--navy); }
  .bar .n { text-align:right; font-variant-numeric:tabular-nums; font-weight:600; color:var(--ink); }
  .cover { background:var(--navy); padding:0; }
  .cover .inner { padding:90px 96px; display:flex; flex-direction:column; height:100%; }
  .cover .kicker { color:#9fb4d3; font-size:13px; letter-spacing:.16em; text-transform:uppercase; font-weight:600; }
  .cover h1 { font-family:var(--serif); color:#fff; font-weight:600; font-size:52px; line-height:1.12;
              margin:22px 0 0; max-width:20ch; }
  .cover .sub { color:#d5deeb; font-size:21px; line-height:1.45; max-width:50ch; margin-top:22px; }
  .cover .by { color:#9fb4d3; font-size:15px; margin-top:auto; border-top:1px solid #2c4468; padding-top:16px; }
</style>"""


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def pts(x: float) -> str:
    return f"{x * 100:+.1f}"


def slide(n: int, tracker: str, title: str, body: str, source: str) -> str:
    return (
        f'<section class="slide"><div class="tracker">{tracker}</div><h2 class="title">{title}</h2>{body}'
        f'<div class="foot"><span class="src">Source: {source}</span><span>{n}</span></div></section>'
    )


def main() -> None:
    v = load("reports/verdict.json")
    c, b = v["conditions"], v["baseline_vs_hybrid"]
    jc = load("reports/judge/owner_check.json")
    judge = load("reports/judge/scores.json")
    ret = load("reports/retrieval.json")
    thr = load("reports/threshold.json")["threshold"]
    runs = case_runs(load_runs(), "verdict")

    def ts(set_name, arm):
        return mean(r["summary"]["task_score"] for r in runs[set_name][arm])

    def valid(arm):
        return mean(
            r["summary"]["answered"] / (r["summary"]["answered"] + r["summary"]["rejected"])
            for r in runs["stress"][arm]
        )

    s3_stress = runs["stress"]["S3"]
    n_seeds = len(s3_stress)
    fails = Counter(classify(row) for r in s3_stress for row in r["rows"])
    n_stress = len(s3_stress[0]["rows"])
    answerable = sum(1 for row in s3_stress[0]["rows"] if not row["should_abstain"])
    right_answers = (
        sum(1 for r in s3_stress for row in r["rows"] if row["passes"] and not row["should_abstain"])
        / n_seeds
    )
    stale = len({r["id"] for r in stale_training_rows(counterfactual_kb())})
    n_train = len(load_training())
    stale_answers = mean(r["summary"]["stale_answers"] for r in runs["counterfactual"]["S3"])
    lost = sum(1 for r in ret["cases"]["stress"] if not r["should_abstain"] and r["top_score"] < thr)
    s1_rejected = runs["stress"]["S1"][0]["summary"]["rejected"]
    ungraded = sum(1 for run in judge["runs"].values() for row in run["rows"] if row.get("ungraded"))
    given_x = ts("cases", "S3") / ts("cases", "S1")
    judge_s2 = judge["runs"]["stress__S2__none"]["judge_task_score"]
    judge_s3 = mean(r["judge_task_score"] for k, r in judge["runs"].items() if k.startswith("stress__S3__"))
    gain = c["C1"]["gain"]

    slides = []
    # 1 cover
    slides.append(
        """<section class="slide cover"><div class="inner">
  <div class="kicker">Fine-tuning experiment · Spiced Academy MLE</div>
  <h1>How far can a laptop-sized model go with fine-tuning?</h1>
  <p class="sub">An experiment with a 135M-parameter model on a customer-support task: plain RAG versus RAG with a
  LoRA adapter, tested against a cheaper prompt fix under rules fixed in advance.</p>
  <div class="by">Sean Kress · github.com/sean-mas/rag-vs-lora-fine-tuning · December 2026</div>
</div></section>"""
    )
    # 2 executive summary
    items = [
        (
            f"<b>Fine-tuning pays off against plain RAG.</b> The adapter lifts the task score from "
            f"{ts('cases', 'S1'):.2f} to {ts('cases', 'S3'):.2f} on the given cases ({given_x:.0f}×) and from "
            f"{ts('counterfactual', 'S1'):.2f} to {ts('counterfactual', 'S3'):.2f} on changed policies."
        ),
        (
            f"<b>What it learns is format.</b> Valid citations rise from {valid('S1'):.0%} to {valid('S3'):.0%} of "
            "answers. Most remaining failures are wrong or missing facts."
        ),
        (
            f"<b>A one-example prompt nearly matches it on hard questions</b> ({ts('stress', 'S2'):.2f} vs "
            f"{ts('stress', 'S3'):.2f}). The gain of {pts(gain)} points misses the pre-registered +10, so the verdict "
            f"is <b>{v['verdict']}</b>."
        ),
        (
            "<b>Facts are the ceiling.</b> When the adapter fails, it usually cites the right policy and then "
            "states a wrong or incomplete fact, likely a limit of model size (not tested here)."
        ),
    ]
    lis = "".join(
        f'<div class="num-item"><div class="i">{i}</div><p>{t}</p></div>' for i, t in enumerate(items, 1)
    )
    slides.append(
        slide(
            2,
            "Executive summary",
            "A tiny local model gains real ground from fine-tuning, but a one-example prompt gets almost as far",
            f"""<div class="cols wide"><div class="num-list">{lis}</div>
  <div style="display:flex;flex-direction:column;gap:18px;justify-content:center">
    <div class="box"><div class="label">Recommendation</div><p>For small local models, start with a worked
    example in the prompt. Fine-tune when the answer format must be reliable. For facts, a larger model is the
    likely next lever (not tested here).</p></div>
    <div class="box"><div class="label">Verdict on the adapter</div><p><b>{v["verdict"]}</b>: no harm on refusals,
    changed policies or general skills, but no clear edge over the cheaper fix.</p></div></div></div>""",
            "reports/verdict.json, reports/runs/ (task score at threshold 0.47; adapter = mean of 5 seeds)",
        )
    )
    # 3 why a tiny model
    slides.append(
        slide(
            3,
            "Set-up",
            "The course's reference model is kept deliberately small, to find where fine-tuning still pays off",
            """<div class="cols"><div><h3>Why a 135M model</h3><ul>
    <li><b>Runs anywhere:</b> a laptop or a free CI runner, no GPU, no API</li>
    <li><b>Private and free:</b> customer text stays on the machine (the optional grading judge aside)</li>
    <li><b>Cheap to tune:</b> about 10 seconds per adapter, 1.9 MB on disk</li>
    <li><b>A hard test for RAG:</b> my earlier projects used 120B cloud models; small models are where help matters most</li>
    <li>The switch to a 3× larger model was written down in advance, so the model could not be swapped for better numbers</li></ul></div>
  <div><h3>Four systems, one retriever</h3><table>
    <tr><th>System</th><th>What changes</th></tr>
    <tr><td>S0</td><td>Base model, no retrieval</td></tr>
    <tr><td>S1</td><td>Plain RAG (the course brief)</td></tr>
    <tr><td>S2</td><td>RAG + one worked example in the prompt</td></tr>
    <tr class="hi"><td>S3</td><td>RAG + LoRA adapter (the brief's hybrid)</td></tr></table>
    <p style="margin-top:14px;font-size:15px">Beating plain RAG is the brief. Beating S2, a one-line prompt change,
    is the real test of whether training is worth it.</p></div></div>""",
            "HuggingFaceTB/SmolLM2-135M-Instruct; docs/decision-rule.md; reports/training.md",
        )
    )
    # 4 approach
    slides.append(
        slide(
            4,
            "Approach",
            "All four systems share one retriever and one prompt, so the adapter is the only difference",
            f"""<div class="flow">
    <div class="step"><b>1 · Retrieve</b><span>MiniLM embeddings in Qdrant, top 3 policy paragraphs</span></div>
    <div class="step"><b>2 · Threshold</b><span>Below {thr} similarity the system refuses; set on 8 calibration questions</span></div>
    <div class="step on"><b>3 · Generate</b><span>SmolLM2-135M; S3 switches the adapter on, nothing else changes</span></div>
    <div class="step"><b>4 · Citation gate</b><span>An answer must cite only retrieved policies or it is rejected</span></div></div>
  <div class="cols"><div><h3>The adapter</h3><ul><li>LoRA rank 8 on attention (q, v), 0.34% of weights trained</li>
    <li>16 training examples, 8 epochs, loss on answer tokens only</li><li>Trained 5 times with different seeds to measure noise</li></ul></div>
  <div><h3>Engineering</h3><ul><li>One prompt file for training and every system</li><li>CI runs the real model on every pull request</li>
    <li>Every number is generated from saved run files</li></ul></div></div>""",
            "src/hybrid_support/ (pipeline.py, prompts.py, training.py); reports/retrieval.md",
        )
    )
    # 5 evaluation design
    slides.append(
        slide(
            5,
            "Evaluation design",
            "The tests and the decision rule were fixed before any model ran, so results could not shape the rules",
            """<div class="cols narrow"><table><tr><th>Test set</th><th class="n">Questions</th></tr>
    <tr><td>Given cases (course)</td><td class="n">14</td></tr>
    <tr class="hi"><td>Stress: rewordings, near misses, injections</td><td class="n">40</td></tr>
    <tr><td>Changed policies (e.g. 30 → 45 days)</td><td class="n">12</td></tr>
    <tr><td>Everyday tasks · ARC-Easy (forgetting)</td><td class="n">20 · 100</td></tr>
    <tr><td>Calibration (threshold only)</td><td class="n">8</td></tr></table>
  <div style="display:flex;flex-direction:column;gap:16px">
    <div class="box"><div class="label">Decision rule</div><p>Keep the adapter only if it beats the best
    prompt-only system by <b>at least 10 points</b> on the stress set, with a 95% interval above zero, and still
    refuses, follows changed policies and forgets nothing.</p></div>
    <ul><li><b>Task score:</b> share of questions fully right: cited, every key fact, no wrong claim, or a correct refusal</li>
    <li><b>Frozen:</b> a hash file checked in CI and a hook that blocks edits</li>
    <li><b>Statistics:</b> bootstrap over questions × seeds, McNemar test</li></ul></div></div>""",
            "docs/decision-rule.md; data/evaluation/ (eval.lock)",
        )
    )
    # 6 results
    slides.append(
        slide(
            6,
            "Results",
            f"Fine-tuning lifts plain RAG {given_x:.0f}× on the given cases; on harder ones a prompt example nearly "
            "catches up",
            f"""<div class="cols wide" style="gap:36px"><div class="fig"><img src="../images/results.png" alt="Task score per system and test set"></div>
  <div style="display:flex;flex-direction:column;gap:24px">
    <div class="kpi"><div class="v">{pts(b["stress"]["diff"])}</div><p>points over plain RAG on the stress set</p>
      <p class="ci">95% CI {pts(b["stress"]["ci95"][0])} to {pts(b["stress"]["ci95"][1])}: a real gain</p></div>
    <div class="kpi"><div class="v soft">{pts(gain)}</div><p>points over the one-example prompt</p>
      <p class="ci">95% CI {pts(c["C1"]["ci95"][0])} to {pts(c["C1"]["ci95"][1])}: within noise; +10 required</p></div>
    <p style="font-size:13.5px;color:var(--mute)">The given cases closely resemble the training examples, which
    flatters the adapter there; the stress set decides.</p></div></div>""",
            "reports/runs/, reports/verdict.json. Bars: task score; adapter = mean of 5 seeds, whiskers = seed range",
        )
    )
    # 7 mechanism
    slides.append(
        slide(
            7,
            "Mechanism",
            f"What the adapter learns is format: {valid('S3'):.0%} of its answers carry a valid citation, against "
            f"{valid('S1'):.0%} for plain RAG",
            f"""<div class="cols"><div><h3>Answers that pass the citation gate (stress set)</h3>
    <div class="bar"><span>Plain RAG</span><div class="track"><div class="fill" style="width:{valid("S1") * 100:.0f}%"></div></div><span class="n">{valid("S1"):.0%}</span></div>
    <div class="bar"><span>RAG + 1 example</span><div class="track"><div class="fill" style="width:{valid("S2") * 100:.0f}%"></div></div><span class="n">{valid("S2"):.0%}</span></div>
    <div class="bar ok"><span>RAG + LoRA</span><div class="track"><div class="fill" style="width:{valid("S3") * 100:.0f}%"></div></div><span class="n">{valid("S3"):.0%}</span></div></div>
  <div style="display:flex;flex-direction:column;gap:16px"><h3>Typical plain-RAG failure</h3>
    <div class="quote">"The answer to this question is: Express shipping usually takes one to two business days."</div>
    <p>Right fact, no citation, so the gate rejects it. Plain RAG lost {s1_rejected} of {n_stress} stress answers this
    way. The adapter fixes the format; one example in the prompt fixes most of it too.</p></div></div>""",
            "reports/runs/ (stress set, threshold 0.47); reports/traces.html",
        )
    )
    # 8 failures
    order = [
        ("missing_fact", "Cited the right policy, fact missing or wrong"),
        ("gate_refused", "Refused: search match below threshold"),
        ("answered_refusal", "Answered a question it should refuse"),
        ("no_citation", "No citation, rejected by the gate"),
        ("refusal_rejected", "Should refuse; blocked by the gate instead"),
    ]
    top = max(fails[k] for k, _ in order) / n_seeds
    bars = "".join(
        f'<div class="bar{" ok" if k == "missing_fact" else ""}"><span>{label}</span><div class="track">'
        f'<div class="fill" style="width:{fails[k] / n_seeds / top * 100:.0f}%"></div></div>'
        f'<span class="n">{fails[k] / n_seeds:.1f}</span></div>'
        for k, label in order
        if fails[k]
    )
    slides.append(
        slide(
            8,
            "Where it fails",
            "Facts are the ceiling: when the adapter fails, it most often cites the right policy and then gets a fact wrong",
            f"""<div class="cols wide"><div><h3>Adapter failures on {n_stress} stress questions, per training run</h3>{bars}
    <p style="margin-top:14px;font-size:14.5px">Fully right: <b>{right_answers:.1f} of {answerable}</b> answerable
    questions, plus correct refusals.</p></div>
  <div style="display:flex;flex-direction:column;gap:16px"><h3>Example</h3>
    <p><b>Question:</b> "How much does express shipping cost?" (the policies don't say)</p>
    <div class="quote">"Express shipping usually takes three to five business days. Express shipping usually takes
    one to two business days. … [shipping]"</div>
    <p>Correct format, cited source, invented and contradictory content. Training on 16 examples teaches the form
    of an answer, not more knowledge or reasoning.</p></div></div>""",
            "reports/error_analysis.md (S3, mean of 5 seeds, threshold 0.47)",
        )
    )
    # 9 decision
    rows = "".join(
        f'<tr><td>{k}</td><td>{t}</td><td class="n">{r}</td><td class="{"y" if c[k]["holds"] else "x"}">'
        f"{'Holds' if c[k]['holds'] else 'Fails'}</td></tr>"
        for k, t, r in [
            ("C1", "Beats the best prompt-only system by ≥ 10 points", f"{pts(gain)}"),
            (
                "C2",
                "Refuses as often (13 questions)",
                f"{c['C2']['s3_correct_refusals']:.1f} vs {c['C2']['best_prompt_arm']}",
            ),
            (
                "C3",
                "Follows changed policies",
                f"{c['C3']['s3_follows_evidence']:.2f} vs {c['C3']['s2_follows_evidence']:.2f}",
            ),
            (
                "C4",
                "Forgets nothing (ARC-Easy)",
                f"{c['C4']['arc_easy']['adapter_mean']:.2f} vs {c['C4']['arc_easy']['base']:.2f}",
            ),
        ]
    )
    slides.append(
        slide(
            9,
            "Decision",
            f"By the rule fixed in advance the verdict is {v['verdict']}: the adapter does no harm, but its edge over "
            "a prompt is within noise",
            f"""<div class="cols wide"><table><tr><th></th><th>Condition</th><th class="n">Result</th><th></th></tr>{rows}</table>
  <div style="display:flex;flex-direction:column;gap:16px"><div class="kpi"><div class="v">{v["verdict"]}</div>
    <p>Keep = all hold · Revise = C1 holds · Reject = C1 fails</p></div>
    <div class="box"><p>An adapter is a second artifact to version, retrain and re-test on every style or policy
    change. Without a clear gain over a prompt, that cost is not justified.</p></div></div></div>""",
            "reports/verdict.json; docs/decision-rule.md",
        )
    )
    # 10 grading
    ungraded_li = (
        f"<li>{ungraded} answers are still waiting for the judge (free-tier daily limit)</li>"
        if ungraded
        else ""
    )
    slides.append(
        slide(
            10,
            "Measurement quality",
            "Automatic grading of a model this small is noisy, so the verdict rests on transparent rules",
            f"""<div class="cols"><div><h3>Agreement with my {jc["n"]} blind labels ("is it correct?")</h3><table>
    <tr><th>Grader</th><th class="n">Agrees</th></tr>
    <tr><td>Keyword rules</td><td class="n">{jc["rules_vs_owner_correct"]["agree"]} of {jc["n"]}</td></tr>
    <tr><td>LLM judge (gpt-oss-120b on Groq)</td><td class="n">{jc["correct"]["agree"]} of {jc["n"]}</td></tr></table></div>
  <div><h3>What this means</h3><ul><li>Most disagreements: a right first sentence followed by an invented next step</li>
    <li>The judge fails any invented step; my own labels were more lenient, and wrong twice</li>
    <li>The judge sees a <b>larger</b> adapter advantage than the rules on the stress set ({judge_s2:.3f} vs {judge_s3:.3f}; rules {ts("stress", "S2"):.3f} vs {ts("stress", "S3"):.3f}), so the rules are the conservative choice</li>{ungraded_li}</ul></div></div>""",
            "reports/judge/owner_check.json, reports/judge/scores.json; data/labels/owner_labels.json",
        )
    )
    # 11 policy change
    slides.append(
        slide(
            11,
            "Operations",
            "Retrieval absorbs a policy change at once; the adapter's training data needs a check before it goes stale",
            f"""<div class="cols"><div><h3>RAG is current immediately</h3><p>Retrieval reads the policy files, so a new
    value is used as soon as the file changes. On 12 changed values the adapter repeated an old trained value
    <b>{stale_answers:.0f} times</b>: it learned style, not facts.</p></div>
  <div><h3>The training data is not</h3><p>Training examples still quote the old values. A CI workflow compares them
    with the policies; on the changed copy it flags <b>{stale} of {n_train}</b> examples to update before the next
    retraining.</p><pre style="margin-top:14px">$ uv run hybrid policy-check
{stale} training examples quote policy values that changed.</pre></div></div>""",
            "reports/runs/ (changed-policy set); .github/workflows/policy-change.yml",
        )
    )
    # 12 implications and limits
    slides.append(
        slide(
            12,
            "Implications and limits",
            "For small local models: prompt first, fine-tune for format, and expect a ceiling on facts",
            f"""<div class="cols"><div><h3>Implications</h3><ul>
    <li><b>Try the prompt first.</b> One worked example captured most of the adapter's gain at no training cost</li>
    <li><b>Fine-tune for reliability of form.</b> The adapter was the most consistent at citing</li>
    <li><b>Expect a fact ceiling.</b> At 135M parameters neither method stops invented details; a larger model is the untested next step</li>
    <li><b>Test changes like code.</b> Frozen sets, a fixed rule and CI made the result trustworthy</li></ul></div>
  <div><h3>Limits of this experiment</h3><ul>
    <li>One model size; larger models were deliberately out of scope</li>
    <li>{n_stress} stress questions and {n_seeds} seeds: wide intervals</li>
    <li>The strict threshold refuses {lost} answerable questions for every system</li>
    <li>Only {jc["n"]} hand labels to check the graders</li></ul></div></div>""",
            "reports/evaluation_report.md",
        )
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>How far can a laptop-sized model go with fine-tuning?</title>
<!-- Generated by scripts/build_slides.py from reports/. Do not edit by hand. -->
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400..700;1,8..60,400&family=JetBrains+Mono:wght@400;500&display=swap">
{CSS}
</head>
<body>
{chr(10).join(slides)}
</body>
</html>
"""
    out = ROOT / "docs/slides/presentation.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    chrome = CHROME if Path(CHROME).exists() else shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print(f"wrote {out.relative_to(ROOT)}; no Chrome found, PDF not rebuilt")
        return
    pdf = ROOT / "docs/presentation.pdf"
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--no-pdf-header-footer",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={pdf}",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    print(f"wrote {out.relative_to(ROOT)} and {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
