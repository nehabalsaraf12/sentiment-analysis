import os
import pickle

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Load the trained vectorizer + model once, when the server starts
# ---------------------------------------------------------------------------
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

CLASSES = [str(c).lower() for c in model.classes_]
POS_IDX = CLASSES.index("positive")
NEG_IDX = CLASSES.index("negative")

MAX_CHARS = 3000


def analyze(text: str) -> dict:
    """Return label, confidence and class probabilities for a review."""
    features = vectorizer.transform([text])
    proba = model.predict_proba(features)[0]

    positive = round(float(proba[POS_IDX]) * 100, 1)
    negative = round(float(proba[NEG_IDX]) * 100, 1)
    confidence = max(positive, negative)

    label = "Positive" if positive >= negative else "Negative"

    return {
        "label": label,
        "confidence": confidence,
        "positive": positive,
        "negative": negative,
    }


# ---------------------------------------------------------------------------
# HTML template (kept inside app.py as requested)
# ---------------------------------------------------------------------------
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #e9eef5;
    --panel: #ffffff;
    --ink: #17212e;
    --muted: #5d6b7e;
    --line: #d5dde8;
    --brand: #2b4cc7;
    --brand-dark: #1f3999;
    --pos: #0f7a56;
    --pos-bg: #e3f4ec;
    --neg: #c2362b;
    --neg-bg: #fbe8e6;
    --mix: #9a6a00;
    --mix-bg: #fbf0d6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #101722;
      --panel: #19222f;
      --ink: #e8edf5;
      --muted: #9aa8bb;
      --line: #2c3848;
      --brand: #7d97ff;
      --brand-dark: #a3b5ff;
      --pos: #4cd3a0;
      --pos-bg: #14352b;
      --neg: #ff8a7e;
      --neg-bg: #3b1d1a;
      --mix: #f2c35a;
      --mix-bg: #3a2f12;
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    background: var(--bg);
    color: var(--ink);
    font-family: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.55;
    min-height: 100vh;
    padding: 40px 20px 56px;
  }
  .wrap { max-width: 1020px; margin: 0 auto; }
  header { margin-bottom: 28px; }
  h1 {
    font-family: "Bricolage Grotesque", "IBM Plex Sans", system-ui, sans-serif;
    font-size: clamp(2rem, 4.5vw, 3rem);
    line-height: 1.08;
    letter-spacing: -0.02em;
    margin: 0 0 8px;
  }
  header p { margin: 0; color: var(--muted); max-width: 56ch; font-size: 1.05rem; }

  .grid {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 24px;
  }
  label.field {
    display: block;
    font-weight: 600;
    margin-bottom: 8px;
  }
  textarea {
    width: 100%;
    min-height: 200px;
    resize: vertical;
    padding: 14px 16px;
    border: 1.5px solid var(--line);
    border-radius: 12px;
    background: transparent;
    color: var(--ink);
    font: inherit;
    font-size: 1rem;
  }
  textarea::placeholder { color: var(--muted); }
  textarea:focus { outline: 3px solid color-mix(in srgb, var(--brand) 35%, transparent); border-color: var(--brand); }

  .meta-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin-top: 8px;
    font-size: 0.875rem;
    color: var(--muted);
  }
  .samples { margin: 18px 0 4px; }
  .samples span { font-size: 0.875rem; color: var(--muted); display: block; margin-bottom: 8px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip {
    border: 1px solid var(--line);
    background: transparent;
    color: var(--ink);
    font: inherit;
    font-size: 0.875rem;
    padding: 6px 12px;
    border-radius: 999px;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--brand); color: var(--brand); }
  .chip:focus-visible, button.go:focus-visible { outline: 3px solid color-mix(in srgb, var(--brand) 45%, transparent); outline-offset: 2px; }

  .actions { display: flex; gap: 12px; margin-top: 20px; flex-wrap: wrap; }
  button.go {
    background: var(--brand);
    color: #fff;
    border: 0;
    font: inherit;
    font-weight: 600;
    padding: 13px 26px;
    border-radius: 12px;
    cursor: pointer;
  }
  button.go:hover { background: var(--brand-dark); }
  button.go[disabled] { opacity: 0.7; cursor: progress; }
  a.clear {
    align-self: center;
    color: var(--muted);
    font-size: 0.95rem;
  }

  .error {
    background: var(--neg-bg);
    color: var(--neg);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-weight: 500;
  }

  /* ---------- result ---------- */
  .result h2 {
    font-family: "Bricolage Grotesque", "IBM Plex Sans", system-ui, sans-serif;
    font-size: 1.25rem;
    margin: 0 0 4px;
  }
  .empty { color: var(--muted); margin: 0; }
  .empty-art { width: 100%; max-width: 260px; margin: 18px auto 6px; display: block; opacity: 0.55; }

  .gauge { width: 100%; max-width: 330px; margin: 8px auto 0; display: block; }
  .needle { transform-origin: 110px 110px; transition: transform 1.1s cubic-bezier(.2,.9,.25,1.1); }

  .verdict { text-align: center; margin-top: 4px; }
  .badge {
    display: inline-block;
    font-family: "Bricolage Grotesque", "IBM Plex Sans", system-ui, sans-serif;
    font-weight: 700;
    font-size: 1.9rem;
    padding: 4px 22px;
    border-radius: 12px;
  }
  .badge.positive { color: var(--pos); background: var(--pos-bg); }
  .badge.negative { color: var(--neg); background: var(--neg-bg); }
  .badge.mixed    { color: var(--mix); background: var(--mix-bg); }
  .verdict p { margin: 10px 0 0; color: var(--muted); }
  .verdict strong { color: var(--ink); }

  .bars { margin-top: 22px; display: grid; gap: 14px; }
  .bar-head { display: flex; justify-content: space-between; font-weight: 600; font-size: 0.95rem; margin-bottom: 6px; }
  .track { height: 12px; background: var(--line); border-radius: 999px; overflow: hidden; }
  .fill { height: 100%; border-radius: 999px; width: 0; transition: width 1s ease; }
  .fill.pos { background: var(--pos); }
  .fill.neg { background: var(--neg); }

  .quote {
    margin: 22px 0 0;
    padding: 12px 16px;
    border-left: 4px solid var(--line);
    color: var(--muted);
    font-size: 0.95rem;
    max-height: 120px;
    overflow: auto;
    word-break: break-word;
  }
  footer { margin-top: 28px; color: var(--muted); font-size: 0.875rem; }

  @media (prefers-reduced-motion: reduce) {
    .needle, .fill { transition: none; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>How does this review feel?</h1>
    <p>Paste any customer or product review. The model reads it and tells you whether the tone is positive or negative, with a score.</p>
  </header>

  <main class="grid">
    <!-- INPUT -->
    <section class="panel">
      {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
      <form method="post" action="/" id="review-form">
        <label class="field" for="review">Your review</label>
        <textarea id="review" name="review" maxlength="{{ max_chars }}"
                  placeholder="Example: The delivery was quick and the quality is better than I expected.">{{ review }}</textarea>
        <div class="meta-row">
          <span>Works best with English text.</span>
          <span><span id="count">0</span> / {{ max_chars }}</span>
        </div>

        <div class="samples">
          <span>Try a sample</span>
          <div class="chips">
            <button type="button" class="chip" data-text="Absolutely loved it! Great quality, fast delivery and excellent value for money.">Happy customer</button>
            <button type="button" class="chip" data-text="Terrible experience. The product broke after two days and support never replied.">Unhappy customer</button>
            <button type="button" class="chip" data-text="The design is nice but the battery life is poor and it feels overpriced.">Mixed feelings</button>
          </div>
        </div>

        <div class="actions">
          <button class="go" type="submit" id="go">Analyze sentiment</button>
          {% if result %}<a class="clear" href="/">Start over</a>{% endif %}
        </div>
      </form>
    </section>

    <!-- RESULT -->
    <section class="panel result" aria-live="polite">
      {% if result %}
        {% set tone = result.label | lower %}
        <h2>Result</h2>
        <svg class="gauge" viewBox="0 0 220 135" role="img"
             aria-label="Sentiment gauge: {{ result.positive }} percent positive">
          <defs>
            <linearGradient id="g" x1="0" x2="1" y1="0" y2="0">
              <stop offset="0%"  stop-color="#c2362b"/>
              <stop offset="50%" stop-color="#e3b341"/>
              <stop offset="100%" stop-color="#0f7a56"/>
            </linearGradient>
          </defs>
          <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="url(#g)" stroke-width="16" stroke-linecap="round"/>
          <g class="needle" id="needle" style="transform: rotate(-90deg);">
            <line x1="110" y1="110" x2="110" y2="36" stroke="currentColor" stroke-width="4" stroke-linecap="round"/>
            <circle cx="110" cy="110" r="8" fill="currentColor"/>
          </g>
          <text x="20"  y="130" font-size="11" fill="currentColor" text-anchor="middle" opacity="0.7">Negative</text>
          <text x="200" y="130" font-size="11" fill="currentColor" text-anchor="middle" opacity="0.7">Positive</text>
        </svg>

        <div class="verdict">
          <span class="badge {{ tone }}">{{ result.label }}</span>
          <p>Confidence score: <strong>{{ result.confidence }}%</strong></p>
        </div>

        <div class="bars">
          <div>
            <div class="bar-head"><span>Positive</span><span>{{ result.positive }}%</span></div>
            <div class="track"><div class="fill pos" data-w="{{ result.positive }}"></div></div>
          </div>
          <div>
            <div class="bar-head"><span>Negative</span><span>{{ result.negative }}%</span></div>
            <div class="track"><div class="fill neg" data-w="{{ result.negative }}"></div></div>
          </div>
        </div>

        <blockquote class="quote">{{ review }}</blockquote>

        <script>
          // animate gauge needle + bars once the result is on screen
          requestAnimationFrame(function () {
            var deg = -90 + ({{ result.positive }} / 100) * 180;
            document.getElementById("needle").style.transform = "rotate(" + deg + "deg)";
            document.querySelectorAll(".fill").forEach(function (el) {
              el.style.width = el.dataset.w + "%";
            });
          });
        </script>
      {% else %}
        <h2>Result</h2>
        <p class="empty">Enter a review and select <strong>Analyze sentiment</strong>. The sentiment and score will appear here.</p>
        <svg class="empty-art" viewBox="0 0 220 135" aria-hidden="true">
          <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="currentColor" stroke-width="16" stroke-linecap="round" opacity="0.25"/>
          <line x1="110" y1="110" x2="110" y2="36" stroke="currentColor" stroke-width="4" stroke-linecap="round" opacity="0.4"/>
          <circle cx="110" cy="110" r="8" fill="currentColor" opacity="0.4"/>
        </svg>
      {% endif %}
    </section>
  </main>

  <footer>The score is the model’s confidence in each label. Scores close to 50% mean the review sounds balanced or unclear.</footer>
</div>

<script>
  var box = document.getElementById("review");
  var count = document.getElementById("count");
  function updateCount() { count.textContent = box.value.length; }
  box.addEventListener("input", updateCount);
  updateCount();

  document.querySelectorAll(".chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      box.value = chip.dataset.text;
      updateCount();
      box.focus();
    });
  });

  document.getElementById("review-form").addEventListener("submit", function () {
    var b = document.getElementById("go");
    b.disabled = true;
    b.textContent = "Analyzing...";
  });
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    review, result, error = "", None, None

    if request.method == "POST":
        review = (request.form.get("review") or "").strip()
        if not review:
            error = "Enter a review before analyzing."
        elif len(review) > MAX_CHARS:
            error = f"Reviews can be up to {MAX_CHARS} characters. Shorten yours and try again."
        else:
            try:
                result = analyze(review)
            except Exception:
                app.logger.exception("Prediction failed")
                error = "Something went wrong while analyzing this review. Please try again."

    return render_template_string(
        PAGE, review=review, result=result, error=error, max_chars=MAX_CHARS
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint: POST {"review": "text"} -> sentiment + scores."""
    data = request.get_json(silent=True) or {}
    text = (data.get("review") or "").strip()
    if not text:
        return jsonify({"error": "The 'review' field is required."}), 400
    return jsonify(analyze(text[:MAX_CHARS]))


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
