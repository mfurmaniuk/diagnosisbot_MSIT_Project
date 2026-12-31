# TriageBot Upgrade Plan: From Bag-of-Words Chatbot to Hybrid AI Triage Assistant

**Status:** Accepted — Phase 0 implemented (2026-12-27, PR #14); Phase 1 implemented (2026-12-30, PR #15); Phase 2 evaluation implemented (2026-12-30); Phases 3 and 4 implemented (2026-12-31, PRs #18 and #20); Phase 5 in progress
**Date:** 2026-09-04
**Deciders:** Michael (project owner)

## 1. Context

The current project (`chatbot.py`) is a CLI tool with two from-scratch Keras models trained on:

1. `intents.json` — a hand-authored pattern/response set for greetings and general chat, classified via Lancaster-stemmed bag-of-words into a small Dense(128→64→32→softmax) network.
2. `Training.csv` (the Kaggle "Disease and Symptom" dataset) — a binary symptom vector mapped to one of ~41 diseases via a second Dense(128→64→softmax) network, with disease descriptions and precautions pulled from CSV (MySQL path exists but is commented out).

It works, but has real gaps worth naming plainly:

- **Fragile language understanding.** Symptom extraction is exact-substring matching against column names; anything phrased differently ("my head is killing me") won't match `headache`. This is the single biggest quality ceiling on the current approach — better understanding of you, not more disease data, is what should get replaced first.
- **No evaluation.** Both models train on the full dataset with no held-out test set, so there's no real number for "how good is this."
- **Thin safety net.** A 0.9/0.75 confidence threshold and a generic "please consult a doctor" line are the only safeguards. There's no handling for red-flag symptoms (chest pain, difficulty breathing, suicidal ideation) that should bypass the model entirely.
- **Loose ends already flagged in `CLAUDE.md`:** `merged_model()` (intended to combine the intents and disease models) is written but disabled; `create_db_model()` uses placeholder labels; `TestChatBot.py` is scratch code, not a test suite; a full MongoDB copy of the data exists and is unused.
- **CLI-only**, no web surface yet, despite the stretch goal of hosting it.

You've said: a hybrid of local models and a hosted AI API is fine, learning depth matters more than shipping fast, and you already have API access to work with (assumed to be the Claude API, given your existing Claude usage — swap in whichever provider you actually have credits for; the architecture below doesn't change).

## 2. Decision

**Build a hybrid system**: keep and *deepen* the local, from-scratch ML work on the parts that are genuinely well-suited to a small trained model (structured symptom → disease classification, intent routing), and introduce a hosted LLM (Claude API) as a **retrieval-grounded conversational layer** — it never freelances a diagnosis from its own training data, it only synthesizes an answer from what your local components retrieve, plus hard-coded safety rules. This is deliberately the "RAG" pattern used in the healthcare-chatbot literature (grounding generation in curated data measurably reduces hallucinated medical claims vs. letting an LLM answer from parametric knowledge alone).

## 3. Options Considered

### Option A: Fully local (self-trained/fine-tuned LLM, no external API)

| Dimension | Assessment |
|---|---|
| Complexity | High — you'd own model serving, quantization, and inference performance yourself |
| Cost | Low ongoing cost, but real hardware/time cost to train and host |
| Quality | A 7–8B local model (realistic on consumer hardware — e.g. Llama 3.3 8B, Mistral Small 3 7B, Qwen 3 7B, or Phi-4-mini 3.8B for lighter machines) is noticeably weaker than a frontier hosted model at open-ended understanding and safe hedging |
| Deployment fit | Poor for the stretch goal — typical shared Python/MySQL web hosting has no GPU and limited CPU/RAM, so the web app and the model host can't be the same box without a separate (and pricier) hosting arrangement |
| Learning value | High for inference/serving/fine-tuning skills, but you'd be fighting the model's limitations the whole way |

**Pros:** full data privacy, no per-token cost, deep MLOps learning (quantization, LoRA, local inference serving).

**Cons:** materially worse conversational quality; deployment to your existing web host becomes a separate infrastructure problem; more of your time goes to infra than to the triage logic itself.

### Option B: Fully API-based (send everything to Claude/OpenAI, no local modeling)

| Dimension | Assessment |
|---|---|
| Complexity | Low — thin web app that calls out to an API |
| Cost | Ongoing per-token cost, scales with usage |
| Quality | High — frontier-level language understanding and safe hedging out of the box |
| Deployment fit | Excellent — a lightweight app fits typical shared Python hosting easily |
| Learning value | Lowest of the three — you'd be a thin wrapper around someone else's model, not building or training anything yourself |

**Pros:** fastest to a working, good-quality product; easiest to deploy; least ML engineering overhead.

**Cons:** the least learning value, which you explicitly said matters most here; still needs your own curated dataset behind it (an ungrounded LLM will happily hallucinate a diagnosis if you just let it talk).

### Option C: Hybrid — local models for structured sub-tasks + Claude API as grounded orchestrator (Recommended)

| Dimension | Assessment |
|---|---|
| Complexity | Medium — two systems to design a clean interface between (tool-use/function-calling), but each piece is individually simpler than Option A |
| Cost | Low-to-moderate — the API is only called for the "understand and explain" step, not for every lookup; costs are controllable via model tier and prompt caching |
| Quality | High where it matters (natural language understanding, empathetic explanation, safety judgment) while the numeric classification stays a real, evaluable model you trained |
| Deployment fit | Good — the web app makes occasional outbound API calls, which is well within what shared Python hosting typically supports (worth confirming with your specific host — see §6) |
| Learning value | Highest of the three for your stated goal — you do real supervised learning, evaluation, and (optionally) local LLM fine-tuning as a deliberate exercise, *and* you learn modern LLM application patterns (tool use, RAG, prompt/cost engineering) on top |

**Pros:** matches your stated priorities directly (hybrid is fine, learning-first, existing API access); keeps the "I trained this model" core of the original project while fixing its real weakness (language understanding); naturally produces a safer system because the LLM is constrained to your data instead of its own.

**Cons:** two moving parts to maintain instead of one; still has a (controllable) per-token cost; requires you to design the retrieval/tool-call contract carefully so the LLM can't wander off-script.

## 4. Trade-off Analysis

The deciding factor is what you told me matters: learning depth first, hybrid acceptable, API access already in hand. Option A maximizes local-only purity but spends your learning time on infrastructure problems (serving, quantization) rather than the modeling and safety problems that are actually specific to this project. Option B is the opposite failure mode: fast and easy, but there's very little of *yours* in it. Option C lets you keep training and evaluating real models (the part of this project that's genuinely good ML practice) while outsourcing the part that a small local model is worst at — open-ended natural language understanding — to a system built for it, used safely via retrieval grounding rather than free-form medical Q&A.

## 5. Recommended Target Architecture

```
                     ┌─────────────────────────────┐
                     │   User (web form / CLI)     │
                     └──────────────┬───────────────┘
                                    │ free-text message
                                    ▼
                     ┌─────────────────────────────┐
                     │  Red-flag / safety filter    │  ← pure code, no model,
                     │  (chest pain, can't breathe,  │    runs BEFORE anything else
                     │   suicidal ideation, etc.)    │
                     └──────────────┬───────────────┘
                     match → "seek emergency care now" (bypasses everything below)
                                    │ no match
                                    ▼
                     ┌─────────────────────────────┐
                     │   Claude API (orchestrator)  │  ← tool-use / function calling
                     │   system prompt: "you may     │
                     │   ONLY state facts returned    │
                     │   by your tools; always        │
                     │   include the disclaimer"      │
                     └──────────────┬───────────────┘
                       calls as needed ▼
        ┌───────────────────────────────────────────────┐
        │  Local tools (your trained models, as functions)│
        │  • extract_symptoms(text) → symptom vector       │
        │  • predict_disease(vector) → (disease, confidence)│
        │  • lookup_disease_info(name) → description        │
        │  • lookup_precautions(name) → treatment steps      │
        │  • lookup_severity(symptom) → urgency signal        │
        └───────────────────────────────────────────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │   MySQL (source of truth)     │
                     │   disease / symptom / severity │
                     │   / precaution tables          │
                     └─────────────────────────────┘
```

Claude never answers "what disease is this" from its own knowledge — it can only relay what `predict_disease` and the lookup tools return, wrapped in a clear, well-explained, appropriately-hedged response. That's the grounding that keeps this closer to "a well-explained lookup" than "an AI diagnosing you."

**Local components you'll build/train yourself** (this is where the hands-on ML learning lives):

- Replace the Lancaster-stemmer bag-of-words intent classifier with sentence-embedding similarity (e.g., a local `sentence-transformers` model) for routing — more robust, and a good introduction to embeddings vs. one-hot bag-of-words.
- Keep and *properly evaluate* the symptom → disease classifier: add a real train/validation/test split (currently trains on all of `Training.csv` with no holdout), track accuracy/F1/confusion matrix, and compare the existing dense network against a tree-based model (e.g. `scikit-learn` gradient boosting) on the same tabular data — genuinely useful for learning which model family fits structured medical data best.
- Optional stretch exercise: LoRA-fine-tune a small open-weight local model (Llama 3.3 8B if your machine has ~16GB+ RAM/VRAM, or Phi-4-mini 3.8B if it doesn't) on your own triage dialogue data, purely as a local-LLM-training exercise — even if Claude remains the production orchestrator, this directly satisfies "build a local LLM into the app" as a skill-building milestone rather than a production requirement.

## 6. Safety & Legal Considerations (not legal advice — flagging what to address, not how)

Current research on AI health chatbots is fairly consistent on this: hallucinated medical claims and disappearing disclaimers are the recurring failure mode, and several 2025–2026 cases (including active litigation over ChatGPT medical advice) turn on exactly that. Concretely, before this goes anywhere near other people:

- Keep a persistent, prominent disclaimer ("this is not a medical diagnosis; for a real diagnosis, see a licensed professional") on every triage-adjacent response, not just once at startup.
- Add the red-flag short-circuit shown in the architecture above — certain symptom phrases should never go through the model at all, just straight to "seek emergency/professional care now."
- Since the project doesn't involve a healthcare provider or insurer, it's unlikely to fall under HIPAA specifically — but if you ever deploy this publicly and let people enter real symptoms, you're still collecting health-adjacent data, which several newer state laws (e.g., Washington's My Health My Data Act) and the FTC's Health Breach Notification Rule reach more broadly than HIPAA does. Don't persist identifiable symptom logs tied to an account; if you keep any logs for debugging (like the existing `exceptions.txt`), keep them de-identified.
- If this stays a personal learning project, this is mostly due diligence to note. If you later want real users beyond friends/testers, it's worth a proper read of the privacy angle at that point rather than now.

## 7. Data & Deployment Notes

- **MySQL as source of truth.** You already have `sql_scripts/01_create_tables_chatbot.sql` and `02_all_table_insert.sql`. Recommend flipping the current default from CSV to MySQL now (CSV becomes the offline/dev fallback, not the primary path) since your deployment target has MySQL — this avoids a late "make it work with a real DB" scramble.
- **Retire or park MongoDB.** The `mongodb/` data copy isn't wired into anything. Either drop it to reduce surface area, or explicitly keep it as a separate future "same problem, NoSQL schema" learning exercise — but not both maintained in parallel by accident.
- **Web framework: Flask over Django** for the stretch goal — smaller surface area, easier to reason about end-to-end as a learning project, and it's the more common target for the "Setup Python App" + Passenger WSGI mechanism most shared cPanel-style hosts use for Python apps. Worth confirming directly with your specific host: (1) which WSGI mechanism they support, (2) whether outbound HTTPS calls to an external API (Claude) are permitted from the app process, and (3) Python version available — these vary enough by provider that it's better to check than assume.
- Keep the chatbot logic as an importable module (it's currently built around a CLI `input()` loop in `chat()`), so the same core functions serve both the CLI and, later, Flask request handlers without duplicating logic.

## 8. Phased Implementation Schedule

Durations assume a part-time/evenings-and-weekends pace — treat them as relative ordering more than a hard calendar; compress or stretch to your own schedule.

**Phase 0 — Safety foundation (~1 week). ✅ Done (PR #14).** Add the red-flag short-circuit and persistent disclaimer before touching any modeling. Convert `TestChatBot.py` from scratch code into a real `pytest` suite covering the existing symptom→disease pipeline, so later changes have a regression check. *Skill focus: testing discipline, safety-first design.*

**Phase 1 — Modernize the local pipeline (~2–3 weeks). ✅ Done.** Swap bag-of-words intent classification for sentence-embedding similarity. Improve symptom extraction beyond exact substring matching (fuzzy matching / a synonyms table). Flip the default data path to MySQL, keep CSV as fallback. Finish or deliberately retire `merged_model()` and `create_db_model()` rather than leaving them half-done (both retired; the code was already gone). *Skill focus: modern NLP techniques, data-layer architecture.*

**Phase 2 — Real ML evaluation + optional local fine-tuning (~2–4 weeks). ✅ Evaluation done ([results](evaluation/README.md)); optional fine-tuning not started.** Add proper train/val/test splitting and metrics (accuracy, per-class F1, confusion matrix) for the symptom→disease model. Train a second model type (gradient-boosted trees) on the same data as a comparison exercise. Optional stretch: LoRA fine-tune a small local open-weight model on your dialogue data as a dedicated local-LLM learning milestone. *Skill focus: ML evaluation methodology, model comparison, fine-tuning.*

**Phase 3 — Hosted-AI conversational/RAG layer (~2 weeks). ✅ Done.** Differences from the plan below: simple small talk is answered locally instead of by a cheaper model, Claude picks symptoms from the known list instead of calling `extract_symptoms`, and severity comes with the symptom check. Wire in Claude via tool-use: local functions (`extract_symptoms`, `predict_disease`, `lookup_disease_info`, `lookup_precautions`, `lookup_severity`) become callable tools; Claude orchestrates and explains, constrained to what the tools return. Add model-tier routing (cheaper/faster model for simple turns, escalate only when needed) and prompt caching on the system prompt for cost control. *Skill focus: tool-use API design, RAG, prompt/cost engineering.*

**Phase 4 — Web app (~2–3 weeks). ✅ Done (PR #20).** Build the Flask app around the now-modular pipeline, with conversation state that is not linked to an account. Runs on the local computer only; hosting moved to Phase 6. *Skill focus: web app architecture.*

**Phase 5 — Hardening (~1–2 weeks, ongoing). ✅ First part implemented (2026-12-31).** Rate limiting and a daily cap on Claude; `Symptom_severity.csv` used to say when to see a doctor (it only adds urgency, because its numbers are rough); `exceptions.txt` replaced by a structured, de-identified log for reviewing misunderstood inputs over time. Still open: more testing before anything is public. *Skill focus: security, privacy, testing.*

**Phase 6 — Hosting, stretch goal.** Starts only when Phase 5 testing is finished. *Skill focus: WSGI deployment, secrets management.*

- Confirm the host details in §10 and set up the app there as one process.
- HTTPS, and `ProxyFix` set for the host's proxy. Without it, all visitors share one rate limit.
- Secrets in the host's settings, a separate API key, and a spending limit in the Claude Console.
- Review §6 again, and add a privacy page.

## 9. Consequences

- **Easier:** natural-language understanding quality goes up a lot without you having to solve NLP from scratch; the system gets meaningfully safer (grounded answers, red-flag handling) without slowing down development.
- **Harder:** you now have two systems (local models + API) to keep in sync, and a cost dimension to watch (mitigated by model-tier routing and caching, but not zero).
- **Revisit later:** whether the local LLM fine-tuning exercise (Phase 2 stretch) ever becomes the production orchestrator instead of Claude — worth reassessing once you've actually tried it and can compare quality firsthand, rather than deciding now.

## 10. Open Items to Confirm

1. Your web host's exact Python deployment mechanism and whether it allows outbound calls to the Claude API — needed before Phase 6, not before. *Still open. Also check the memory limit: the app used about 1.5 GB in a local test on Windows (2026-12-31), and it must run as one process.*
2. Whether you want to keep the MongoDB data path as a future exercise or retire it now (Phase 1). *The `mongodb/` folder is no longer in the repo; it remains in git history.*
3. Actual hardware available for the optional local fine-tuning stretch goal in Phase 2 (RAM/VRAM), which decides between Llama 3.3 8B and Phi-4-mini 3.8B.

## Sources

- [Best Local LLM Models 2026 — SitePoint](https://www.sitepoint.com/best-local-llm-models-2026/)
- [Anthropic Claude API Pricing 2026 — CloudZero](https://www.cloudzero.com/blog/anthropic-claude-api-pricing/)
- [Minimizing Legal Risks of AI-Powered Chatbots — Harris Beach Murtha](https://www.harrisbeachmurtha.com/insights/minimizing-legal-risks-of-ai-powered-chatbots/)
- [AI companies have stopped warning you their chatbots aren't doctors — MIT Technology Review](https://www.technologyreview.com/2025/07/21/1120522/ai-companies-have-stopped-warning-you-that-their-chatbots-arent-doctors/)
- [Retrieval-Augmented Generation (RAG) in Healthcare — Preprints.org](https://www.preprints.org/manuscript/202508.1022)
