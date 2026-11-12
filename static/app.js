const form = document.getElementById("ask-form");
const input = document.getElementById("question");
const button = document.getElementById("ask-button");

const result = document.getElementById("result");
const loading = document.getElementById("loading");
const answerBlock = document.getElementById("answer-block");
const answerText = document.getElementById("answer-text");
const sourcesBlock = document.getElementById("sources-block");
const sourcesList = document.getElementById("sources-list");
const errorBlock = document.getElementById("error-block");

document.querySelectorAll(".example-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    input.value = chip.textContent;
    form.requestSubmit();
  });
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  result.classList.remove("hidden");
  loading.classList.remove("hidden");
  answerBlock.classList.add("hidden");
  sourcesBlock.classList.add("hidden");
  errorBlock.classList.add("hidden");
  button.disabled = true;

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: 4 }),
    });

    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }

    const data = await res.json();

    answerText.textContent = data.answer;
    answerBlock.classList.remove("hidden");

    sourcesList.innerHTML = "";
    for (const chunk of data.chunks) {
      const card = document.createElement("div");
      card.className = "source-card";
      card.innerHTML = `
        <div class="source-card-head">
          <span class="source-name">${escapeHtml(chunk.source)} &middot; chunk ${chunk.chunk_index}</span>
          <span class="source-score">score ${chunk.score.toFixed(3)}</span>
        </div>
        <p class="source-text">${escapeHtml(chunk.text)}</p>
      `;
      sourcesList.appendChild(card);
    }
    sourcesBlock.classList.remove("hidden");
  } catch (err) {
    errorBlock.textContent = err.message || "Something went wrong.";
    errorBlock.classList.remove("hidden");
  } finally {
    loading.classList.add("hidden");
    button.disabled = false;
  }
});

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
