"""
Review Sentiment Analyzer  -  Flask app with a dashboard UI.

Files expected next to this app.py:
  sentiment.pkl     the trained MultinomialNB classifier
  vectorizer.pkl    the fitted TfidfVectorizer / CountVectorizer used in training
                    (also accepted: tfidf.pkl, tfidf_vectorizer.pkl,
                     count_vectorizer.pkl, cv.pkl, vectorizer.joblib)

Run locally:   python app.py
Run on Render: gunicorn app:app
"""
import os
import pickle
import re

from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "sentiment.pkl"))
VECTORIZER_NAMES = [
    "vectorizer.pkl", "tfidf.pkl", "tfidf_vectorizer.pkl",
    "count_vectorizer.pkl", "cv.pkl", "vectorizer.joblib",
]
MAX_CHARS = 3000
NEUTRAL_BAND = 0.60  # below this confidence the review is shown as "Mixed"

app = Flask(__name__)


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def _load(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        import joblib
        return joblib.load(path)


def _load_artifacts():
    """Returns (model, vectorizer, error). Handles a bare classifier, a full
    Pipeline, or a dict / tuple that bundles both."""
    if not os.path.exists(MODEL_PATH):
        return None, None, f"Model file not found: {os.path.basename(MODEL_PATH)}"
    try:
        obj = _load(MODEL_PATH)
    except Exception as exc:
        return None, None, f"Could not load the model: {exc}"

    model, vec = obj, None
    if isinstance(obj, dict):
        model = obj.get("model") or obj.get("classifier") or obj.get("clf")
        vec = obj.get("vectorizer") or obj.get("tfidf") or obj.get("cv")
    elif isinstance(obj, (tuple, list)) and len(obj) == 2:
        a, b = obj
        model, vec = (b, a) if hasattr(a, "transform") else (a, b)

    if model is None:
        return None, None, "sentiment.pkl does not contain a recognisable model."
    if hasattr(model, "steps"):  # sklearn Pipeline already includes the vectorizer
        return model, None, None

    if vec is None:
        for name in VECTORIZER_NAMES:
            path = os.path.join(BASE_DIR, name)
            if os.path.exists(path):
                try:
                    vec = _load(path)
                    break
                except Exception as exc:
                    return None, None, f"Could not load {name}: {exc}"
    if vec is None:
        return None, None, (
            "Vectorizer file not found. Add the fitted TF-IDF / Count vectorizer "
            "(for example vectorizer.pkl) next to app.py."
        )
    return model, vec, None


MODEL, VECTORIZER, LOAD_ERROR = _load_artifacts()


def _class_info(classes):
    labels = [str(c).lower() for c in classes]
    if "positive" in labels and "negative" in labels:
        return labels.index("positive"), labels.index("negative")
    return len(classes) - 1, 0  # e.g. [0, 1]


def _clean(text):
    return re.sub(r"<[^>]+>", " ", text).strip()


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def analyze(text):
    text = _clean(text)
    if hasattr(MODEL, "steps"):
        proba = MODEL.predict_proba([text])[0]
        pos_i, _ = _class_info(MODEL.classes_)
        return float(proba[pos_i]), [], []

    X = VECTORIZER.transform([text])
    proba = MODEL.predict_proba(X)[0]
    pos_i, neg_i = _class_info(MODEL.classes_)
    p_pos = float(proba[pos_i])

    # Per-word influence: how much more likely a word is under "positive".
    segments, totals = [], {}
    vocab = getattr(VECTORIZER, "vocabulary_", {}) or {}
    flp = getattr(MODEL, "feature_log_prob_", None)
    if flp is not None and vocab:
        cursor = 0
        for m in re.finditer(r"\w+", text):
            word = m.group(0).lower()
            idx = vocab.get(word)
            weight = float(flp[pos_i][idx] - flp[neg_i][idx]) if idx is not None else 0.0
            if abs(weight) < 0.35:
                weight = 0.0
            if m.start() > cursor:
                segments.append([text[cursor:m.start()], 0.0])
            segments.append([m.group(0), round(weight, 2)])
            cursor = m.end()
            if weight:
                totals[word] = weight
        if cursor < len(text):
            segments.append([text[cursor:], 0.0])

    ranked = sorted(totals.items(), key=lambda kv: kv[1])
    negative_words = [[w, round(v, 2)] for w, v in ranked[:6] if v < 0]
    positive_words = [[w, round(v, 2)] for w, v in reversed(ranked[-6:]) if v > 0]
    return p_pos, segments, {"positive": positive_words, "negative": negative_words}


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(ready=LOAD_ERROR is None, error=LOAD_ERROR)


@app.post("/predict")
def predict():
    if LOAD_ERROR:
        return jsonify(error=LOAD_ERROR), 503
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="Enter a review to analyze."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Reviews are limited to {MAX_CHARS} characters."), 400
    try:
        p_pos, segments, words = analyze(text)
    except Exception as exc:  # pragma: no cover
        return jsonify(error=f"Prediction failed: {exc}"), 500

    p_neg = 1.0 - p_pos
    top = max(p_pos, p_neg)
    if top < NEUTRAL_BAND:
        label = "mixed"
    else:
        label = "positive" if p_pos >= p_neg else "negative"
    return jsonify(
        label=label,
        positive=round(p_pos, 4),
        negative=round(p_neg, 4),
        segments=segments,
        words=words or {"positive": [], "negative": []},
    )


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#EBEFF5; --surface:#FFFFFF; --ink:#16203A; --muted:#64708A; --line:#DAE0EA;
  --neg:#D23F69; --neg-soft:#FADFE7; --pos:#10907E; --pos-soft:#D6F1EC; --mid:#9AA3B6;
  --field:#F6F8FB; --shadow:0 1px 2px rgba(22,32,58,.06),0 12px 32px -16px rgba(22,32,58,.22);
  --display:"Bricolage Grotesque","Segoe UI",system-ui,sans-serif;
  --body:"Figtree","Segoe UI",system-ui,-apple-system,sans-serif;
  color-scheme:light;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0F1424; --surface:#171D33; --ink:#E7EBF7; --muted:#9099B5; --line:#272F4C;
    --neg:#F0668D; --neg-soft:#3A1E2D; --pos:#35C5AF; --pos-soft:#133A38; --mid:#5C6685;
    --field:#121830; --shadow:0 1px 2px rgba(0,0,0,.3),0 16px 36px -18px rgba(0,0,0,.6);
    color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#0F1424; --surface:#171D33; --ink:#E7EBF7; --muted:#9099B5; --line:#272F4C;
  --neg:#F0668D; --neg-soft:#3A1E2D; --pos:#35C5AF; --pos-soft:#133A38; --mid:#5C6685;
  --field:#121830; --shadow:0 1px 2px rgba(0,0,0,.3),0 16px 36px -18px rgba(0,0,0,.6);
  color-scheme:dark;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:400 16px/1.55 var(--body);min-height:100vh;
  background-image:radial-gradient(60rem 30rem at 85% -10%,color-mix(in srgb,var(--pos) 14%,transparent),transparent 70%),
                   radial-gradient(50rem 28rem at -10% 0%,color-mix(in srgb,var(--neg) 12%,transparent),transparent 70%);
  background-repeat:no-repeat}
.wrap{max-width:1120px;margin:0 auto;padding:28px 20px 56px}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:28px}
.brand{display:flex;align-items:center;gap:12px;font:700 20px var(--display);letter-spacing:-.01em}
.brand svg{flex:none}
.tools{display:flex;gap:10px;align-items:center}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border:1px solid var(--line);border-radius:999px;
  background:var(--surface);font-size:13px;color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mid)}
.pill.ok .dot{background:var(--pos)} .pill.bad .dot{background:var(--neg)}
.icon-btn{width:36px;height:36px;border-radius:50%;border:1px solid var(--line);background:var(--surface);color:var(--ink);
  cursor:pointer;display:grid;place-items:center}
h1{font:700 clamp(30px,5vw,46px)/1.08 var(--display);letter-spacing:-.025em;margin:0 0 10px;max-width:16ch}
.lede{color:var(--muted);max-width:56ch;margin:0 0 28px}
.grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:20px;align-items:start}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:20px;box-shadow:var(--shadow);padding:22px}
.panel h2{font:600 15px var(--body);margin:0 0 12px;color:var(--muted)}
textarea{width:100%;min-height:210px;resize:vertical;border:1px solid var(--line);border-radius:14px;background:var(--field);
  color:var(--ink);font:400 16px/1.6 var(--body);padding:14px 16px}
textarea::placeholder{color:var(--mid)}
:focus-visible{outline:3px solid color-mix(in srgb,var(--pos) 55%,transparent);outline-offset:2px}
textarea:focus-visible{outline-offset:0}
.meta{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);margin:8px 2px 16px}
.samples{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:18px}
.chip{border:1px solid var(--line);background:var(--field);color:var(--ink);border-radius:999px;padding:7px 14px;font:500 14px var(--body);cursor:pointer}
.chip:hover{border-color:var(--mid)}
.chip.pos::before,.chip.neg::before,.chip.mix::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:1px}
.chip.pos::before{background:var(--pos)} .chip.neg::before{background:var(--neg)} .chip.mix::before{background:var(--mid)}
.go{width:100%;border:0;border-radius:14px;padding:14px 18px;font:600 16px var(--body);cursor:pointer;color:#fff;
  background:linear-gradient(90deg,var(--neg),#7A5AC8 50%,var(--pos));transition:filter .15s,transform .05s}
.go:hover{filter:brightness(1.06)} .go:active{transform:translateY(1px)} .go[disabled]{opacity:.55;cursor:wait}
.hint{font-size:12.5px;color:var(--muted);margin:10px 2px 0}
.verdict{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:22px;min-height:54px}
.verdict .word{font:700 clamp(32px,5vw,44px)/1 var(--display);letter-spacing:-.02em}
.verdict .conf{color:var(--muted);font-size:15px}
.verdict.positive .word{color:var(--pos)} .verdict.negative .word{color:var(--neg)} .verdict.mixed .word{color:var(--muted)}
.meter{position:relative;height:14px;border-radius:999px;background:linear-gradient(90deg,var(--neg),var(--mid) 50%,var(--pos));opacity:.35;transition:opacity .3s}
.meter.live{opacity:1}
.marker{position:absolute;top:50%;left:50%;width:26px;height:26px;border-radius:50%;background:var(--surface);border:4px solid var(--ink);
  transform:translate(-50%,-50%);transition:left .9s cubic-bezier(.2,.9,.25,1.1)}
.scale{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);margin:10px 2px 24px}
.scale b{font-weight:600}
.split{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:22px}
.split div{border-radius:14px;padding:12px 14px;font-size:13px;color:var(--muted)}
.split strong{display:block;font:700 26px var(--display);color:var(--ink);letter-spacing:-.01em}
.split .n{background:var(--neg-soft)} .split .p{background:var(--pos-soft)}
.read{border-top:1px solid var(--line);padding-top:18px}
.read h3{font:600 14px var(--body);color:var(--muted);margin:0 0 10px}
.text{font-size:16px;line-height:1.9;white-space:pre-wrap;word-wrap:break-word;max-height:220px;overflow:auto}
.text mark{background:none;color:inherit;border-radius:6px;padding:1px 3px}
.words{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.w{border-radius:999px;padding:3px 11px;font-size:13px;font-weight:500}
.w.p{background:var(--pos-soft);color:var(--pos)} .w.n{background:var(--neg-soft);color:var(--neg)}
.empty{color:var(--muted);margin:0}
.error{background:var(--neg-soft);color:var(--neg);border-radius:12px;padding:12px 14px;margin-bottom:16px;font-size:14px}
.strip{display:grid;grid-template-columns:repeat(4,1fr);margin:20px 0 0;border-top:1px solid var(--line);padding-top:18px}
.strip>div{padding:0 14px;border-left:1px solid var(--line)} .strip>div:first-child{padding-left:0;border:0}
.strip b{display:block;font:700 28px var(--display);letter-spacing:-.01em}
.strip span{font-size:13px;color:var(--muted)}
.dash{margin-top:20px}
.dash-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.dash-head h2{margin:0}
.link{background:none;border:0;color:var(--muted);font:500 13px var(--body);cursor:pointer;text-decoration:underline}
.hist{list-style:none;margin:10px 0 0;padding:0}
.hist li{display:grid;grid-template-columns:minmax(0,1fr) 150px 92px;align-items:center;gap:16px;padding:11px 0;border-top:1px solid var(--line);cursor:pointer}
.hist li:hover .snip{color:var(--ink)}
.snip{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--muted);font-size:14.5px}
.bar{display:flex;height:8px;border-radius:999px;overflow:hidden;background:var(--line)}
.bar i{display:block;background:var(--neg)} .bar i+i{background:var(--pos)}
.tag{font-size:13px;font-weight:600;text-align:right}
.tag.positive{color:var(--pos)} .tag.negative{color:var(--neg)} .tag.mixed{color:var(--muted)}
@media (max-width:860px){
  .grid{grid-template-columns:1fr}
  .strip{grid-template-columns:repeat(2,1fr);row-gap:16px}
  .strip>div:nth-child(3){padding-left:0;border:0}
  .hist li{grid-template-columns:minmax(0,1fr) 84px}
  .hist .bar{display:none}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#D23F69"/><stop offset="1" stop-color="#10907E"/></linearGradient></defs><rect width="34" height="34" rx="10" fill="url(#g)"/><path d="M8 20c2.5 5 15.5 5 18 0" stroke="#fff" stroke-width="2.6" stroke-linecap="round" fill="none"/><circle cx="12.5" cy="13" r="1.9" fill="#fff"/><circle cx="21.5" cy="13" r="1.9" fill="#fff"/></svg>
      Review Sentiment
    </div>
    <div class="tools">
      <span class="pill" id="status"><span class="dot"></span><span id="statusText">Checking model</span></span>
      <button class="icon-btn" id="theme" aria-label="Switch light or dark theme" title="Switch theme">&#9680;</button>
    </div>
  </header>

  <h1>How does this review feel?</h1>
  <p class="lede">Paste a customer or product review. The model reads it, tells you if the tone is positive or negative, and shows which words tipped the score.</p>

  <main class="grid">
    <section class="panel" aria-labelledby="in-h">
      <h2 id="in-h">Your review</h2>
      <textarea id="review" maxlength="3000" placeholder="Paste a review here…" aria-label="Review text"></textarea>
      <div class="meta"><span>Works best with English text</span><span id="count">0 / 3000</span></div>
      <div class="samples" role="group" aria-label="Sample reviews">
        <button class="chip pos" data-s="pos" type="button">Happy customer</button>
        <button class="chip neg" data-s="neg" type="button">Unhappy customer</button>
        <button class="chip mix" data-s="mix" type="button">Mixed feelings</button>
      </div>
      <button class="go" id="go" type="button">Analyze sentiment</button>
      <p class="hint">Tip: press Ctrl + Enter to analyze.</p>
    </section>

    <section class="panel" aria-labelledby="out-h" aria-live="polite">
      <h2 id="out-h">Result</h2>
      <div id="err" class="error" hidden></div>
      <div class="verdict" id="verdict"><span class="word" style="color:var(--mid)">No review yet</span></div>
      <div class="meter" id="meter"><div class="marker" id="marker"></div></div>
      <div class="scale"><b>Negative</b><span>Balanced</span><b>Positive</b></div>
      <div class="split">
        <div class="n"><strong id="pn">–</strong>Negative score</div>
        <div class="p"><strong id="pp">–</strong>Positive score</div>
      </div>
      <div class="read">
        <h3>How the model read it</h3>
        <p class="empty" id="empty">Select <b>Analyze sentiment</b>. Words that pushed the score are highlighted here.</p>
        <div class="text" id="text" hidden></div>
        <div class="words" id="words"></div>
      </div>
    </section>
  </main>

  <section class="panel dash" aria-labelledby="d-h">
    <div class="dash-head"><h2 id="d-h">This device’s activity</h2><button class="link" id="clear" type="button">Clear history</button></div>
    <div class="strip">
      <div><b id="s-total">0</b><span>Reviews analyzed</span></div>
      <div><b id="s-pos" style="color:var(--pos)">0%</b><span>Positive share</span></div>
      <div><b id="s-neg" style="color:var(--neg)">0%</b><span>Negative share</span></div>
      <div><b id="s-conf">–</b><span>Average confidence</span></div>
    </div>
    <ul class="hist" id="hist"></ul>
  </section>
</div>

<script>
(function(){
  const $ = id => document.getElementById(id);
  const SAMPLES = {
    pos:"I absolutely love this product. It arrived early, the quality is outstanding and it works perfectly. Customer support was friendly and helpful. I would happily buy it again and recommend it to everyone.",
    neg:"Terrible experience. The product broke after two days, support never replied and the refund was a hassle. The quality is poor and it is a complete waste of money. I regret buying it.",
    mix:"The design looks great and setup was easy, but the battery barely lasts a day and the app keeps crashing. Support was polite, though they could not fix it. Not sure whether to keep it."
  };
  const KEY = "sentiment-history-v1";
  let history = [];
  try { history = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch(e) { history = []; }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(history.slice(0,25))); } catch(e){} };
  const pct = v => Math.round(v * 100) + "%";
  const NAME = {positive:"Positive", negative:"Negative", mixed:"Mixed"};

  /* theme */
  try { const t = localStorage.getItem("sentiment-theme"); if (t) document.documentElement.dataset.theme = t; } catch(e){}
  $("theme").onclick = () => {
    const dark = getComputedStyle(document.documentElement).colorScheme === "dark";
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("sentiment-theme", next); } catch(e){}
  };

  /* model status */
  fetch("/health").then(r => r.json()).then(h => {
    $("status").classList.add(h.ready ? "ok" : "bad");
    $("statusText").textContent = h.ready ? "Model ready" : "Model unavailable";
    if (!h.ready && h.error) showError(h.error);
  }).catch(() => { $("statusText").textContent = "Offline"; });

  function showError(msg){ const e = $("err"); e.textContent = msg; e.hidden = false; }
  function clearError(){ $("err").hidden = true; }

  /* input */
  const review = $("review");
  const RESULT_SECONDS = 8;   // how long the result stays on screen before it clears
  let showing = false, resetTimer = null;
  function resetResult(){
    clearTimeout(resetTimer);
    showing = false;
    const v = $("verdict"); v.className = "verdict";
    v.innerHTML = '<span class="word" style="color:var(--mid)">No review yet</span>';
    $("meter").classList.remove("live");
    $("marker").style.left = "50%";
    $("pn").textContent = "–"; $("pp").textContent = "–";
    $("text").hidden = true; $("text").innerHTML = ""; $("words").innerHTML = "";
    $("empty").hidden = false;
  }
  review.addEventListener("input", e => {
    $("count").textContent = review.value.length + " / 3000";
    if (e.isTrusted && showing) resetResult();  // user began a new review
  });
  document.querySelectorAll(".chip").forEach(b => b.onclick = () => {
    review.value = SAMPLES[b.dataset.s]; review.dispatchEvent(new Event("input")); run();
  });
  $("go").onclick = run;
  review.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run(); });

  async function run(){
    const text = review.value.trim();
    clearError();
    if (!text) { showError("Enter a review to analyze."); review.focus(); return; }
    const btn = $("go"); btn.disabled = true; btn.textContent = "Analyzing…";
    try {
      const res = await fetch("/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({text})});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Something went wrong. Try again.");
      render(data, text);
      showing = true;
      clearTimeout(resetTimer);
      resetTimer = setTimeout(resetResult, RESULT_SECONDS * 1000);
      history.unshift({text, label:data.label, pos:data.positive, neg:data.negative});
      history = history.slice(0,25); save(); renderHistory();
      review.value = "";                          // ready for the next review
      review.dispatchEvent(new Event("input"));   // updates the 0 / 3000 counter
    } catch (err) { showError(err.message); }
    finally { btn.disabled = false; btn.textContent = "Analyze sentiment"; }
  }

  function render(d, text){
    const top = Math.max(d.positive, d.negative);
    const v = $("verdict");
    v.className = "verdict " + d.label;
    v.innerHTML = "";
    const w = document.createElement("span"); w.className = "word"; w.textContent = NAME[d.label];
    const c = document.createElement("span"); c.className = "conf";
    c.textContent = d.label === "mixed" ? "Leans " + (d.positive >= d.negative ? "positive" : "negative") + " at " + pct(top)
                                        : pct(top) + " confident";
    v.append(w, c);
    $("meter").classList.add("live");
    $("marker").style.left = Math.min(97, Math.max(3, d.positive * 100)) + "%";
    $("pn").textContent = pct(d.negative); $("pp").textContent = pct(d.positive);

    const box = $("text"), words = $("words");
    box.innerHTML = ""; words.innerHTML = "";
    const segs = d.segments && d.segments.length ? d.segments : [[text, 0]];
    const max = Math.max(1, ...segs.map(s => Math.abs(s[1])));
    segs.forEach(([t, wt]) => {
      if (!wt) { box.append(document.createTextNode(t)); return; }
      const m = document.createElement("mark");
      const a = (0.18 + 0.5 * Math.abs(wt) / max).toFixed(2);
      m.style.background = "color-mix(in srgb, var(" + (wt > 0 ? "--pos" : "--neg") + ") " + Math.round(a * 100) + "%, transparent)";
      m.title = (wt > 0 ? "Pushes positive" : "Pushes negative");
      m.textContent = t; box.append(m);
    });
    box.hidden = false; $("empty").hidden = true;
    (d.words.positive || []).forEach(([t]) => words.append(chip(t, "p")));
    (d.words.negative || []).forEach(([t]) => words.append(chip(t, "n")));
  }
  function chip(t, k){ const s = document.createElement("span"); s.className = "w " + k; s.textContent = t; return s; }

  function renderHistory(){
    const ul = $("hist"); ul.innerHTML = "";
    const n = history.length;
    $("s-total").textContent = n;
    const pos = history.filter(h => h.label === "positive").length;
    const neg = history.filter(h => h.label === "negative").length;
    $("s-pos").textContent = n ? Math.round(pos / n * 100) + "%" : "0%";
    $("s-neg").textContent = n ? Math.round(neg / n * 100) + "%" : "0%";
    $("s-conf").textContent = n ? pct(history.reduce((a, h) => a + Math.max(h.pos, h.neg), 0) / n) : "–";
    if (!n) {
      const li = document.createElement("li"); li.style.cssText = "display:block;cursor:default;color:var(--muted)";
      li.textContent = "Analyzed reviews will appear here."; ul.append(li); return;
    }
    history.slice(0, 8).forEach(h => {
      const li = document.createElement("li"); li.title = "Load this review";
      const s = document.createElement("span"); s.className = "snip"; s.textContent = h.text;
      const bar = document.createElement("div"); bar.className = "bar";
      bar.innerHTML = '<i style="width:' + (h.neg * 100) + '%"></i><i style="width:' + (h.pos * 100) + '%"></i>';
      const tag = document.createElement("span"); tag.className = "tag " + h.label; tag.textContent = NAME[h.label];
      li.append(s, bar, tag);
      li.onclick = () => { review.value = h.text; review.dispatchEvent(new Event("input")); run(); window.scrollTo({top:0, behavior:"smooth"}); };
      ul.append(li);
    });
  }
  $("clear").onclick = () => { history = []; save(); renderHistory(); };
  renderHistory();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
