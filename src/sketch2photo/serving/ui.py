"""Single-page upload UI for the retrieval demo (one HTML string, no build step)."""

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Sketch → Photo Retrieval</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #f4f5f7; color: #1f2933; }
header { background: #111827; color: #fff; padding: 22px 28px; }
header h1 { margin: 0 0 4px; font-size: 1.35rem; }
header p { margin: 0; color: #9ca3af; font-size: .9rem; }
main { max-width: 1100px; margin: 0 auto; padding: 24px; }
.panel { background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 20px; margin-bottom: 20px; }
#drop { border: 2px dashed #cbd5e1; border-radius: 10px; padding: 24px; text-align: center; cursor: pointer; }
#drop.drag { border-color: #2563eb; background: #eff6ff; }
#drop img { max-height: 180px; border-radius: 6px; margin-top: 10px; }
button { background: #2563eb; color: #fff; border: 0; padding: 10px 18px; border-radius: 8px; font-size: 1rem; cursor: pointer; }
button:disabled { background: #94a3b8; cursor: default; }
.results { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 14px; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; }
.card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; background: #f1f5f9; }
.card .meta { padding: 10px; font-size: .85rem; }
.card .rank { font-weight: 700; color: #2563eb; }
.card.hit { border-color: #16a34a; box-shadow: 0 0 0 2px #bbf7d0; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #f1f5f9; font-size: .75rem; margin-top: 4px; }
.card .ph { aspect-ratio: 1 / 1; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; background: linear-gradient(135deg, #e2e8f0, #f8fafc); color: #64748b; text-align: center; padding: 10px; }
.card .ph svg { width: 44px; height: 44px; opacity: .55; }
.card .ph span { font-size: .72rem; line-height: 1.25; word-break: break-all; }
#note { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af; border-radius: 8px; padding: 10px 14px; font-size: .85rem; margin-bottom: 16px; }
#status { color: #64748b; font-size: .9rem; }
</style>
</head>
<body>
<header>
  <h1>Sketch → Photo Face Retrieval</h1>
  <p>Upload a sketch · encoder embeds it · cosine search ranks the photo gallery</p>
</header>
<main>
  <div id="note" hidden>
    Gallery photos are not included in this public deployment (FS2K images are
    research-only), so results show the matched identity and cosine similarity only.
  </div>
  <div class="panel">
    <div id="drop">
      <div id="hint">Click or drop a sketch image here (JPG / PNG)</div>
      <img id="preview" hidden alt="sketch preview" />
      <input id="file" type="file" accept="image/*" hidden />
    </div>
    <div style="margin-top:14px; display:flex; gap:10px; align-items:center;">
      <button id="go" disabled>Find matches</button>
      <span id="status"></span>
    </div>
  </div>
  <div id="results" class="results"></div>
</main>
<script>
const drop = document.getElementById("drop");
const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const go = document.getElementById("go");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
let picked = null;

// Show the "photos not included" note only when the server has photo serving off.
fetch("/health").then(r => r.json()).then(h => {
  if (h.photos === false) document.getElementById("note").hidden = false;
}).catch(() => {});

drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", e => {
  e.preventDefault(); drop.classList.remove("drag");
  if (e.dataTransfer.files.length) pick(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => { if (fileInput.files.length) pick(fileInput.files[0]); });

function pick(file) {
  picked = file;
  document.getElementById("hint").hidden = true;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  go.disabled = false;
  statusEl.textContent = "";
  resultsEl.innerHTML = "";
}

go.addEventListener("click", async () => {
  if (!picked) return;
  go.disabled = true;
  statusEl.textContent = "Embedding sketch and searching gallery…";
  const form = new FormData();
  form.append("file", picked);
  try {
    const res = await fetch("/search?top_k=5", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    render(data.results);
    statusEl.textContent = data.results.length + " matches · backend: " + data.backend;
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  } finally {
    go.disabled = false;
  }
});

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

const PERSON_SVG = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">' +
  '<path d="M12 12a5 5 0 1 0 0-10 5 5 0 0 0 0 10Zm0 2c-4.4 0-8 2.2-8 5v1h16v-1c0-2.8-3.6-5-8-5Z"/></svg>';

function render(results) {
  resultsEl.innerHTML = "";
  results.forEach((r, i) => {
    const card = document.createElement("div");
    card.className = "card " + (i === 0 ? "hit" : "");
    const idSafe = escapeHtml(r.identity);
    const thumb = r.photo_url
      ? '<img src="' + escapeHtml(r.photo_url) + '" alt="' + idSafe + '" loading="lazy" />'
      : '<div class="ph">' + PERSON_SVG + '<span>' + idSafe + '</span></div>';
    card.innerHTML =
      thumb +
      '<div class="meta">' +
        '<div class="rank">#' + (i + 1) + '</div>' +
        '<div>' + idSafe + '</div>' +
        '<div class="badge">cosine ' + r.similarity.toFixed(3) + '</div>' +
        '<div class="badge">style ' + (r.style ?? "?") + '</div>' +
      '</div>';
    resultsEl.appendChild(card);
  });
}
</script>
</body>
</html>
"""
