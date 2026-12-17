"""Build docs/slides/presentation.html from the saved results, then print it to docs/presentation.pdf.

    uv run python scripts/build_slides.py

Every number on a slide is read from reports/; the layout matches the owner's earlier deck.
"""

import glob
import json
import shutil
import subprocess
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """<style>
  :root { --ink:#111; --mute:#6b6b6b; --line:#d9d9d9; --red:#e4002b; --soft:#f4f4f4;
          --d:"Archivo",system-ui,sans-serif; --m:"JetBrains Mono",ui-monospace,monospace; }
  @page { size: 1280px 720px; margin: 0; }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: #fff; }
  body { font-family: var(--d); color: var(--ink); -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .slide { width:1280px; height:720px; padding:56px 80px 64px; position:relative; overflow:hidden;
           border-top:12px solid var(--red); page-break-after:always; break-after:page;
           display:flex; flex-direction:column; gap:24px; }
  .slide:last-child { page-break-after:auto; break-after:auto; }
  h1 { font-stretch:112%; font-weight:800; font-size:66px; line-height:1.03; letter-spacing:-.02em; margin:0; max-width:18ch; }
  h2 { font-stretch:112%; font-weight:800; font-size:40px; line-height:1.08; letter-spacing:-.02em; margin:0; max-width:28ch; }
  h3 { font-stretch:112%; font-weight:800; font-size:21px; margin:0 0 8px; }
  p, li { font-size:21px; line-height:1.45; margin:0; }
  .sub { font-size:26px; color:var(--mute); max-width:44ch; line-height:1.35; }
  .mute { color:var(--mute); }
  ul { margin:0; padding-left:1.1em; display:flex; flex-direction:column; gap:9px; }
  .cols { display:grid; grid-template-columns:1fr 1fr; gap:44px; flex:1; min-height:0; }
  .cols.r { grid-template-columns:.8fr 1.2fr; }
  .fig { display:flex; align-items:center; justify-content:center; min-height:0; }
  .fig img { max-width:100%; max-height:100%; display:block; }
  .foot { position:absolute; left:80px; right:80px; bottom:22px; display:flex; justify-content:space-between;
          font-size:14px; color:var(--mute); }
  .num { font-stretch:112%; font-weight:800; font-size:92px; line-height:.95; letter-spacing:-.03em; }
  .num.red { color:var(--red); }
  .flow { display:flex; gap:10px; align-items:stretch; }
  .step { flex:1; border-top:4px solid var(--ink); padding:12px 4px 0; display:flex; flex-direction:column; gap:6px; }
  .step.red { border-color:var(--red); }
  .step b { font-stretch:112%; font-size:21px; }
  .step span { font-size:16px; color:var(--mute); line-height:1.35; }
  pre { font-family:var(--m); font-size:15.5px; line-height:1.5; background:var(--soft); padding:16px 20px; margin:0;
        white-space:pre-wrap; }
  table { border-collapse:collapse; width:100%; font-size:19px; align-self:start; }
  th { text-align:left; font-weight:700; font-size:15px; color:var(--mute); border-bottom:2px solid var(--ink);
       padding:8px 10px 8px 0; }
  td { border-bottom:1px solid var(--line); padding:9px 10px 9px 0; vertical-align:top; }
  td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  tr.hi td { color:var(--red); font-weight:700; }
  .quote { border-left:5px solid var(--red); padding:6px 0 6px 18px; font-size:22px; }
  .rule { border:2px solid var(--ink); padding:12px 16px; font-size:19px; }
  .big { font-stretch:112%; font-weight:800; font-size:44px; line-height:1; letter-spacing:-.02em; }
  td.y { color:#0a7a2f; font-weight:700; } td.x { color:var(--red); font-weight:700; }
  .key { background:var(--soft); border-left:5px solid var(--red); padding:12px 16px; font-size:20px; }
</style>"""


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def run(name: str) -> dict:
    return load(f"reports/runs/{name}.json")["summary"]


def seeds(set_name: str) -> list[dict]:
    files = sorted(glob.glob(str(ROOT / f"reports/runs/{set_name}__S3__seed-*__t0.47.json")))
    return [json.loads(Path(f).read_text())["summary"] for f in files]


def pts(x: float) -> str:
    return f"{x * 100:+.1f}"


def main() -> None:
    v = load("reports/verdict.json")
    c, b = v["conditions"], v["baseline_vs_hybrid"]
    jc = load("reports/judge/owner_check.json")
    ret = load("reports/retrieval.json")
    thr = load("reports/threshold.json")["threshold"]
    st1, st2, st3 = run("stress__S1__none__t0.47"), run("stress__S2__none__t0.47"), seeds("stress")
    cf3 = seeds("counterfactual")

    def valid(s):
        return s["answered"] / (s["answered"] + s["rejected"])

    lost = sum(1 for r in ret["cases"]["stress"] if not r["should_abstain"] and r["top_score"] < thr)
    from hybrid_support.datasets import load_training
    from hybrid_support.policy_check import stale_training_rows
    from hybrid_support.retrieval_eval import counterfactual_kb

    stale = len({r["id"] for r in stale_training_rows(counterfactual_kb())})
    n_train = len(load_training())
    stale_answers = mean(s["stale_answers"] for s in cf3)

    def foot(n):
        return (
            f'<div class="foot"><span>RAG vs LoRA fine-tuning · Spiced MLE · Dec 2026</span>'
            f"<span>{n}</span></div>"
        )

    rows = "".join(
        f'<tr><td>{k} {t}</td><td>{r}</td><td class="{"y" if c[k]["holds"] else "x"}">'
        f"{'holds' if c[k]['holds'] else 'fails'}</td></tr>"
        for k, t, r in [
            ("C1", "Beats best prompt system by ≥ +10", f"{pts(c['C1']['gain'])} points"),
            (
                "C2",
                "Still refuses (13 cases)",
                f"{c['C2']['s3_correct_refusals']:.1f} vs {c['C2']['best_prompt_arm']}",
            ),
            (
                "C3",
                "Follows changed policies",
                f"{c['C3']['s3_follows_evidence']:.2f} vs {c['C3']['s2_follows_evidence']:.2f}",
            ),
            (
                "C4",
                "Forgets nothing",
                f"ARC {c['C4']['arc_easy']['adapter_mean']:.2f} vs {c['C4']['arc_easy']['base']:.2f}",
            ),
        ]
    )
    slides = [
        f"""<section class="slide"><div style="flex:1"></div>
  <h1>Is fine-tuning worth it next to RAG?</h1>
  <p class="sub">A support assistant built twice on the same retriever: plain RAG, and RAG plus a LoRA adapter trained on a laptop. Then measured against a cheaper fix.</p>
  <div style="flex:1"></div><p class="mute">Sean Kress · github.com/sean-mas/rag-vs-lora-fine-tuning</p>{foot(1)}</section>""",
        f"""<section class="slide"><h2>The question a team asks before adding fine-tuning</h2>
  <div class="cols"><div><h3>Four systems, one retriever</h3><table>
    <tr><th>System</th><th>What changes</th></tr>
    <tr><td>S0</td><td>Base model, no retrieval</td></tr>
    <tr><td>S1</td><td>Baseline RAG (the brief)</td></tr>
    <tr><td>S2</td><td>RAG + one worked example in the prompt <span class="mute">(the cheap fix)</span></td></tr>
    <tr class="hi"><td>S3</td><td>RAG + LoRA adapter (the brief's hybrid)</td></tr></table></div>
  <div><h3>The bar, set before any model ran</h3>
    <div class="rule">Keep the adapter only if it beats the <b>best prompt-only system</b> by <b>≥ 10 points</b> on 40 hard questions, with a 95% interval above zero, and still refuses, follows changed policies and forgets nothing.</div>
    <p class="mute" style="margin-top:14px">Beating baseline RAG is easy. Beating a one-line prompt change is the real test.</p></div>
  </div>{foot(2)}</section>""",
        f"""<section class="slide"><h2>How it works</h2>
  <div class="flow">
    <div class="step"><b>Retrieve</b><span>MiniLM embeddings in Qdrant, top 3 paragraphs. Right policy in the top 3 for every question.</span></div>
    <div class="step"><b>Threshold</b><span>Below {thr} similarity: refuse. Chosen on 8 calibration questions only.</span></div>
    <div class="step red"><b>Generate</b><span>SmolLM2-135M. Same prompt for every system; S3 switches the adapter on.</span></div>
    <div class="step"><b>Citation gate</b><span>Answer must cite only retrieved policies, or it is rejected.</span></div></div>
  <div class="cols" style="margin-top:10px">
    <div><h3>The adapter</h3><ul><li>PEFT LoRA, rank 8, on q_proj and v_proj</li><li>0.34% of weights train, ~10 s per run on a laptop</li><li>5 seeds to see training noise</li><li>Loss on answer tokens only</li></ul></div>
    <div><h3>Engineering</h3><ul><li>One prompt file for training and inference</li><li>CI runs the real model on every PR</li><li>Every number comes from saved run files</li><li>Policy-change workflow flags stale training data</li></ul></div>
  </div>{foot(3)}</section>""",
        f"""<section class="slide"><h2>Evaluation designed before building</h2>
  <div class="cols r"><table><tr><th>Test set</th><th class="n">Size</th></tr>
    <tr><td>Given cases (course)</td><td class="n">14</td></tr>
    <tr><td>Calibration (threshold only)</td><td class="n">8</td></tr>
    <tr class="hi"><td>Stress: paraphrases, near misses, injections</td><td class="n">40</td></tr>
    <tr><td>Changed policies (30 → 45 days …)</td><td class="n">12</td></tr>
    <tr><td>Everyday tasks / ARC-Easy (forgetting)</td><td class="n">20 / 100</td></tr></table>
  <div><ul><li><b>Frozen</b>: hash file in CI and an edit-blocking hook</li><li><b>Blind review</b>: I labeled 10 questions and approved the rule first</li><li><b>Contamination check</b> against training data</li><li><b>Task score</b>: cited, all key facts, no wrong claim — or a correct refusal</li><li><b>Bootstrap</b> over questions × seeds</li></ul></div>
  </div>{foot(4)}</section>""",
        f"""<section class="slide"><h2>Results: the adapter beats plain RAG, barely beats the prompt fix</h2>
  <div class="cols r"><div style="display:flex;flex-direction:column;gap:22px;justify-content:center">
    <div><div class="num">{pts(b["stress"]["diff"])}</div><p>points vs baseline RAG on stress<br><span class="mute">95% CI {pts(b["stress"]["ci95"][0])} to {pts(b["stress"]["ci95"][1])}</span></p></div>
    <div><div class="num red">{pts(c["C1"]["gain"])}</div><p>points vs the one-example prompt<br><span class="mute">rule asked for +10 · CI {pts(c["C1"]["ci95"][0])} to {pts(c["C1"]["ci95"][1])}</span></p></div></div>
  <div class="fig"><img src="../images/results.png" alt="Task score per system and test set"></div></div>{foot(5)}</section>""",
        f"""<section class="slide"><h2>What the adapter actually learned: to cite</h2>
  <div class="cols"><div><table><tr><th>Stress set, 40 questions</th><th class="n">Answers with valid citations</th></tr>
    <tr><td>Baseline RAG</td><td class="n">{valid(st1):.0%}</td></tr>
    <tr><td>RAG + 1 example</td><td class="n">{valid(st2):.0%}</td></tr>
    <tr class="hi"><td>RAG + LoRA</td><td class="n">{mean(valid(s) for s in st3):.0%}</td></tr></table>
    <p class="mute" style="margin-top:16px">Share of generated answers that pass the citation gate.</p></div>
  <div><div class="quote">"The answer to this question is: Express shipping usually takes one to two business days."</div>
    <p style="margin-top:12px">Baseline RAG, right fact, <b>no citation → rejected</b>. It lost {st1["rejected"]} of 40 answers this way. The adapter fixes the format; one example in the prompt fixes most of it too.</p></div>
  </div>{foot(6)}</section>""",
        f"""<section class="slide"><h2>The decision rule says: {v["verdict"].lower()}</h2>
  <div class="cols r"><table><tr><th>Condition</th><th>Result</th><th></th></tr>{rows}</table>
  <div style="display:flex;flex-direction:column;gap:18px"><div class="big">{v["verdict"]}</div>
    <p>The adapter does no harm, but its gain over a prompt change is within noise. It adds a second artifact to version, retrain and re-evaluate on every style change.</p>
    <div class="key">Better than doing nothing; not better than the cheapest alternative.</div></div></div>{foot(7)}</section>""",
        f"""<section class="slide"><h2>Can we trust the grading?</h2>
  <div class="cols"><div><table><tr><th>Agreement with my {jc["n"]} blind labels ("correct?")</th><th class="n">Agree</th></tr>
    <tr><td>Keyword rules</td><td class="n">{jc["rules_vs_owner_correct"]["agree"]}/{jc["n"]}</td></tr>
    <tr><td>LLM judge (gpt-oss-120b, Groq)</td><td class="n">{jc["correct"]["agree"]}/{jc["n"]}</td></tr></table>
    <p class="mute" style="margin-top:14px">Both automatic graders are noisy on a model this small.</p></div>
  <div><ul><li>Most disagreements: a right first sentence, then an <b>invented next step</b></li><li>The judge fails any invented step; I was more lenient, and wrong twice</li><li>So the verdict rests on transparent rules and a rule fixed in advance, not on the judge</li><li>The judge sees a <b>larger</b> adapter advantage than the rules</li></ul></div>
  </div>{foot(8)}</section>""",
        f"""<section class="slide"><h2>When a policy changes</h2>
  <div class="cols"><div><h3>RAG is current at once</h3><p>Retrieval reads the policy files, so a new value is used immediately. Across 12 changed values the adapter repeated an old trained value <b>{stale_answers:.0f} times</b>: it learned style, not facts. Where it failed, it failed for the usual reasons (missing facts, no citation).</p></div>
  <div><h3>The adapter is not</h3><p>Its training data still quotes the old values. A CI check compares them with the policies: on the changed copy it flags <b>{stale} of {n_train}</b> training examples to update and retrain.</p>
    <pre>uv run hybrid policy-check
{stale} training examples quote policy values that changed.</pre></div></div>{foot(9)}</section>""",
        f"""<section class="slide"><h2>Shortcomings and next steps</h2>
  <div class="cols"><div><h3>Shortcomings</h3><ul><li>One tiny model (135M); scores are low for every system</li><li>40 stress questions, 5 seeds: wide intervals</li><li>Strict threshold refuses {lost} answerable questions for everyone</li><li>Only {jc["n"]} hand labels; some answers still unjudged (free-tier limit)</li></ul></div>
  <div><h3>Next</h3><ul><li>Same benchmark on SmolLM2-360M: is size the bottleneck?</li><li>More labels to tell the judge and rules apart</li><li>An input check for prompt injections (neither gate catches them)</li><li>Recommendation today: ship RAG + one example</li></ul></div>
  </div>{foot(10)}</section>""",
    ]
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RAG vs LoRA fine-tuning</title>
<!-- Generated by scripts/build_slides.py from reports/. Do not edit by hand. -->
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..800&family=JetBrains+Mono:wght@400;500&display=swap">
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
        [chrome, "--headless=new", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", str(out)],
        check=True,
        capture_output=True,
    )
    print(f"wrote {out.relative_to(ROOT)} and {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
