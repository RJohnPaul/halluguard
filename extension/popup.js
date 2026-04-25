const latestButton = document.getElementById("analyze-latest");
const selectionButton = document.getElementById("analyze-selection");
const autoToggle = document.getElementById("auto-check");
const apiUrlInput = document.getElementById("api-url");
const scoreEl = document.getElementById("score");
const labelEl = document.getElementById("label");
const reasonsEl = document.getElementById("reasons");
const excerptEl = document.getElementById("excerpt");
const modeInputs = Array.from(document.querySelectorAll("input[name=mode]"));

const DEFAULT_API_URL = "http://localhost:8000";
const DEFAULT_MODE = "heuristic";

const riskLabels = [
  { max: 0.3, label: "Low risk" },
  { max: 0.6, label: "Moderate risk" },
  { max: 0.8, label: "High risk" },
  { max: 1.0, label: "Critical risk" },
];

const highRiskKeywords = [
  "medical",
  "dosage",
  "dose",
  "symptom",
  "symptoms",
  "treatment",
  "diagnosis",
  "medication",
  "prescription",
  "drug",
  "vaccine",
  "surgery",
  "clinical",
  "disease",
  "disorder",
  "antibiotic",
  "insulin",
  "blood pressure",
  "diabetes",
  "cancer",
  "allergy",
  "pregnancy",
  "side effect",
  "contraindication",
];

const absoluteWords = ["always", "never", "guarantee", "certain", "definitely"];
const uncertaintyWords = ["might", "may", "possibly", "likely", "uncertain", "unsure"];

function scoreText(text) {
  const lower = text.toLowerCase();
  let score = 0.2;
  const reasons = [];

  if (highRiskKeywords.some((kw) => lower.includes(kw))) {
    score += 0.25;
    reasons.push("High-risk domain terms detected");
  }

  if (/\b\d+(?:\.\d+)?\b/.test(lower)) {
    score += 0.15;
    reasons.push("Numeric claims present");
  }

  if (/\b(19|20)\d{2}\b/.test(lower)) {
    score += 0.1;
    reasons.push("Specific year references detected");
  }

  if (absoluteWords.some((kw) => lower.includes(kw))) {
    score += 0.1;
    reasons.push("Absolute phrasing detected");
  }

  if (uncertaintyWords.some((kw) => lower.includes(kw))) {
    score -= 0.1;
    reasons.push("Hedging language present");
  }

  if (/https?:\/\//.test(lower) || /\[[0-9]+\]/.test(lower)) {
    score -= 0.1;
    reasons.push("Possible citations or links found");
  }

  score = Math.min(Math.max(score, 0), 1);
  return { score, reasons };
}

function renderResult(text) {
  if (!text) {
    scoreEl.textContent = "--";
    labelEl.textContent = "No response found";
    reasonsEl.innerHTML = "";
    excerptEl.textContent = "";
    return;
  }

  const { score, reasons } = scoreText(text);
  const label = riskLabels.find((entry) => score <= entry.max)?.label || "Critical risk";

  scoreEl.textContent = score.toFixed(2);
  labelEl.textContent = label;
  reasonsEl.innerHTML = reasons.map((reason) => `<li>${reason}</li>`).join("");
  excerptEl.textContent = text.slice(0, 280) + (text.length > 280 ? "..." : "");
}

function renderApiResult(payload, sourceText) {
  if (!payload) {
    scoreEl.textContent = "--";
    labelEl.textContent = "API error";
    reasonsEl.innerHTML = "";
    excerptEl.textContent = "";
    return;
  }

  const score = payload.risk_score ?? 0;
  const label = riskLabels.find((entry) => score <= entry.max)?.label || "Critical risk";
  const documents = payload.documents || [];
  const reasons = [
    `Action: ${payload.action || "unknown"}`,
    `Sources: ${documents.length}`,
  ];

  scoreEl.textContent = Number(score).toFixed(2);
  labelEl.textContent = label;
  reasonsEl.innerHTML = reasons.map((reason) => `<li>${reason}</li>`).join("");
  excerptEl.textContent = sourceText.slice(0, 280) + (sourceText.length > 280 ? "..." : "");
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0];
}

async function extractFromPage(mode) {
  const tab = await getActiveTab();
  if (!tab?.id) return "";

  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: (modeValue) => {
      if (modeValue === "selection") {
        return window.getSelection()?.toString() || "";
      }

      const candidates = Array.from(
        document.querySelectorAll(
          '[data-message-author-role="assistant"] .markdown, [data-message-author-role="assistant"], main .markdown, main .prose'
        )
      );
      const textCandidates = candidates
        .map((el) => el.textContent || "")
        .map((text) => text.trim())
        .filter(Boolean);
      return textCandidates[textCandidates.length - 1] || "";
    },
    args: [mode],
  });

  return result || "";
}

latestButton.addEventListener("click", async () => {
  const text = await extractFromPage("latest");
  await runAnalysis(text);
});

selectionButton.addEventListener("click", async () => {
  const text = await extractFromPage("selection");
  await runAnalysis(text);
});

chrome.storage.sync.get(["autoCheck"], (data) => {
  autoToggle.checked = Boolean(data.autoCheck);
});

chrome.storage.sync.get(["analysisMode", "apiBaseUrl"], (data) => {
  const mode = data.analysisMode || DEFAULT_MODE;
  const apiBaseUrl = data.apiBaseUrl || DEFAULT_API_URL;
  modeInputs.forEach((input) => {
    input.checked = input.value === mode;
  });
  apiUrlInput.value = apiBaseUrl;
});

autoToggle.addEventListener("change", () => {
  chrome.storage.sync.set({ autoCheck: autoToggle.checked });
});

modeInputs.forEach((input) => {
  input.addEventListener("change", () => {
    if (!input.checked) return;
    chrome.storage.sync.set({ analysisMode: input.value });
  });
});

apiUrlInput.addEventListener("blur", () => {
  chrome.storage.sync.set({ apiBaseUrl: apiUrlInput.value.trim() || DEFAULT_API_URL });
});

chrome.tabs.onActivated.addListener(async () => {
  const { autoCheck } = await chrome.storage.sync.get(["autoCheck"]);
  if (!autoCheck) return;
  const text = await extractFromPage("latest");
  await runAnalysis(text);
});

async function runAnalysis(text) {
  if (!text) {
    renderResult("");
    return;
  }

  const { analysisMode, apiBaseUrl } = await chrome.storage.sync.get([
    "analysisMode",
    "apiBaseUrl",
  ]);
  const mode = analysisMode || DEFAULT_MODE;
  const baseUrl = apiBaseUrl || DEFAULT_API_URL;

  if (mode === "api") {
    try {
      const response = await fetch(`${baseUrl}/pipeline`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, domain: "medical" }),
      });
      if (!response.ok) {
        throw new Error(`API error ${response.status}`);
      }
      const payload = await response.json();
      renderApiResult(payload, text);
    } catch (error) {
      renderApiResult(null, text);
      labelEl.textContent = error.message || "API error";
    }
    return;
  }

  renderResult(text);
}
