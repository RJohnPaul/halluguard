# Flow Comparison: Local Dockerized vs. Cloud API (ChatGPT)

This document compares the current **HalluGuard Medical** dockerized flow (Local LLMs via Ollama) against a standard **Cloud API flow** (OpenAI ChatGPT / Anthropic Claude).

---

## 1. Overview of Flows

| Feature | **HalluGuard (Dockerized)** | **Cloud API (ChatGPT)** |
| :--- | :--- | :--- |
| **Model Runtime** | Local (Ollama) | Cloud (OpenAI/Azure) |
| **Infrastructure** | Docker + Local GPU/CPU | External Managed Servers |
| **Data Privacy** | **Air-gapped / Local Only** | Sent to external servers |
| **Cost Structure** | $0 Per Token (Hardware based) | Pay-per-token (Usage based) |
| **Customization** | Full control over Model/Pipeline | Limited to API Parameters |
| **Connectivity** | Works Offline | Requires Internet |

---

## 2. Benefits of Our Dockerized Flow (HalluGuard)

### 🩺 1. Medical Data Privacy & Compliance (HIPAA-Ready)
*   **Zero Data Egress:** Since the medical data never leaves the local network, there is no risk of leaking sensitive patient information (PHI). 
*   **Compliance:** Easier to align with strict medical data regulations like GDPR or HIPAA without needing complex Business Associate Agreements (BAAs) with cloud providers.

### 💰 2. Cost Predictability & Scalability
*   **No Token Billing:** Unlike ChatGPT, which charges for every word generated and every "reasoning" step, our flow costs $0 regardless of volume.
*   **High-Volume Research:** You can run thousands of evaluations, claim decompositions, and NLI checks (as seen in our `verify_service.py`) without worrying about a massive bill at the end of the month.

### 🛠️ 3. Full Pipeline Control
*   **Deterministic Versions:** You decide exactly when to update `mistral:7b` or `phi3:medium`. In the cloud flow, providers often "steer" or update models behind the scenes, which can break fragile medical prompts.
*   **Ensemble Scoring:** We can orchestrate multiple local models (e.g., `mistral` for gen, `phi3` for logic) with zero latency between them, which would be slow and expensive via multiple API calls.

### ⚡ 4. Reliability & Offline Access
*   **No Rate Limits:** You aren't subject to "429 Too Many Requests" errors during peak hours.
*   **Local Performance:** If running on a machine with a good GPU (e.g., Mac M3 Max or NVIDIA RTX), the response time is often faster than waiting for a round-trip to a cloud server.

---

## 3. Benefits of Cloud API Flow (Standard ChatGPT)

### 🚀 1. Low Initial Overhead
*   **Hardware Agnostic:** You don't need a powerful machine or Docker setup; it works on a thin client or mobile phone.
*   **Turnkey Solution:** No need to manage Ollama, memory allocation, or model weights.

### 🧠 2. State-of-the-Art (SOTA) Intelligence
*   **Model Size:** Cloud models (GPT-4o) are massive (trillions of parameters) and generally exhibit higher reasoning capabilities than local 7B or 14B models.
*   **Constant Improvement:** Access to the latest research breakthroughs immediately.

---

## 4. Why HalluGuard Uses the Dockerized Flow

For a **medical hallucination detection** project, the Dockerized flow is the superior choice because:

1.  **Trust:** Doctors and hospitals are hesitant to send data to OpenAI.
2.  **Complexity:** Hallucination detection requires *multiple* checks per request.
    *   *Step 1:* Generate response (`mistral`).
    *   *Step 2:* Decompose claims.
    *   *Step 3:* Embed claims (`mxbai-embed`).
    *   *Step 4:* Run NLI check (`phi3`).
    *   **Total:** 4+ LLM operations. Doing this via API would be **4x more expensive** and **3x slower** due to network overhead.

---

## 5. Technical Stack Visual

```mermaid
graph TD
    subgraph Local_Docker_Flow
        A[User Input] --> B[FastAPI Backend]
        B --> C[Ollama Local LLM]
        C --> D[Mistral:7b - Gen]
        C --> E[Phi3:med - NLI]
        C --> F[mxbai - Embed]
        B --> G[(PostgreSQL Local)]
    end

    subgraph Cloud_API_Flow
        H[User Input] --> I[Backend]
        I --> J{Internet}
        J --> K[OpenAI/Anthropic Cloud]
        I --> L[(Cloud DB)]
    end
```
