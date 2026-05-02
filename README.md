# NexusRCM — MongoDB Atlas Hackathon Submission

**Persistent Multi-Agent Healthcare Revenue Cycle Management**

---

## Hackathon Themes Covered

| Theme | How |
|---|---|
| 🔄 Prolonged Coordination | MongoDB Atlas Checkpointing (MongoDBSaver) persists agent state across restarts, failures, and multi-day workflows |
| 🤝 Multi-Agent Collaboration | Supervisor routes 4 specialists (Verification → Coding → Claims Prep → Denial Handler) using LangGraph |
| 🔍 Adaptive Retrieval | 3-tier retrieval: MongoDB Atlas Vector Search → Voyage AI Reranking → structured fallback |

---

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │         MongoDB Atlas                    │
                    │  ┌──────────────┐  ┌─────────────────┐  │
                    │  │ knowledge_base│  │  checkpoints    │  │
                    │  │ (Vector Search│  │ (LangGraph      │  │
                    │  │  + Embeddings)│  │  Checkpointer)  │  │
                    │  └──────────────┘  └─────────────────┘  │
                    │  ┌──────────────┐                        │
                    │  │  audit_log   │                        │
                    │  └──────────────┘                        │
                    └─────────────────────────────────────────┘
                               ▲               ▲
                    ┌──────────┴───────────────┴──────────┐
                    │        LangGraph Agent Graph         │
                    │                                      │
                    │  START → [SUPERVISOR]                │
                    │              │                       │
                    │    ┌─────────┼─────────┐            │
                    │    ▼         ▼         ▼            │
                    │ [VERIFY] [CODING] [DENIAL]           │
                    │    │         │         │             │
                    │    └─────────┴─────────┘            │
                    │              │                       │
                    │        [CLAIMS PREP]                 │
                    │              │                       │
                    │       [FINAL SUMMARY] → END          │
                    └──────────────────────────────────────┘
```

### Agents
- **Supervisor** — Deterministic router, decides which specialist runs next
- **Verification** — Simulates insurance eligibility check, generates eligibility summary
- **Coding** — Uses adaptive retrieval tools (ICD-10 + CPT assignment)
- **Denial Handler** — Researches denial codes, writes appeal strategy
- **Claims Prep** — Assembles final claim packet, flags missing docs

### Retrieval Tools (Adaptive Retrieval)
- `search_billing_rules` — MongoDB Atlas Vector Search (top-4 semantic match)
- `power_search` — 10 candidates → Voyage AI rerank → top-3
- `lookup_denial_resolution` — Denial-code-specific semantic search
- `check_prior_auth_requirement` — PA policy lookup by payer + procedure

---

## Setup

### 1. MongoDB Atlas Setup

1. Create a cluster on [MongoDB Atlas](https://cloud.mongodb.com)
2. Create database: `NexusRCM`
3. Collections auto-created: `knowledge_base`, `checkpoints`, `audit_log`
4. **Create a Vector Search Index** on `NexusRCM.knowledge_base`:
   - Index name: `vector_index`
   - Field: `embedding`
   - Type: `vector`
   - Dimensions: `1024` (for Voyage voyage-3)
   - Similarity: `cosine`

Atlas UI path: `NexusRCM cluster → Search → Create Search Index → JSON Editor`

```json
{
  "fields": [
    {
      "numDimensions": 768,
      "path": "embedding",
      "similarity": "cosine",
      "type": "vector"
    }
  ]
}
```

### 2. Environment Variables

```bash
export GOOGLE_API_KEY="AIza..."
export MONGO_URI="mongodb+srv://user:pass@cluster0.xxxxx.mongodb.net/?appName=Cluster0"
export VOYAGE_API_KEY="pa-..."   # optional, falls back to vector search
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Seed Knowledge Base

```bash
python seed_kb.py
```

### 5. Run the App

```bash
streamlit run app.py
```

---

## File Structure

```
nexusrcm/
├── seed_kb.py        # Seeds MongoDB Atlas with payer rules + embeddings
├── tools.py          # Adaptive retrieval tools (vector search + reranking)
├── agents.py         # LangGraph multi-agent graph + MongoDB checkpointing
├── app.py            # Streamlit UI
├── requirements.txt
└── README.md
```

---

## Demo Script (Live Demo)

1. Set API keys in sidebar → Save Config
2. Click **Seed KB** (one time)
3. Submit encounter: John Doe, Aetna, migraine notes → Process
4. Watch agents run: Verification → Coding → Claims Prep → Summary
5. Show MongoDB Atlas: `checkpoints` collection for durable state
6. Submit second encounter with denial code `CO-11` to demo denial handler
7. New Thread → run same encounter again to show state isolation

---

## Key MongoDB Atlas Features Used

| Feature | Usage |
|---|---|
| **Atlas Vector Search** | Semantic retrieval of payer rules via Google embeddings |
| **MongoDBSaver (Checkpointer)** | LangGraph state persistence — survives crashes/restarts |
| **Audit Log Collection** | Every agent action timestamped to `audit_log` |
| **Multi-tenant Threading** | Each encounter gets a unique `thread_id` for state isolation |
