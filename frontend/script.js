// frontend/script.js

const questionEl = document.getElementById("question");
const askBtn = document.getElementById("askBtn");
const answerBox = document.getElementById("answerBox");

askBtn.addEventListener("click", async () => {
  const question = questionEl.value.trim();
  if (!question) return;

  askBtn.disabled = true;
  answerBox.textContent = "Thinking...";

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ question })
    });

    if (!res.ok) {
      answerBox.textContent = "Server error.";
      askBtn.disabled = false;
      return;
    }

    const data = await res.json();
    answerBox.textContent = data.answer || "(no answer)";
  } catch (err) {
    answerBox.textContent = "Network error.";
  } finally {
    askBtn.disabled = false;
  }
});
