# Corporate HR, Compensation & Benefits Policy Assistant (RAG)

A Retrieval-Augmented Generation (RAG) assistant for **NovaPay Global Human Resources, Compensation & Benefits Manual** (`novapay_global_hr_manual_50p.pdf`). The system answers employee policy queries strictly from the 50-page HR manual using **ChromaDB** for persistent vector storage and **Google Gemini** (`gemini-3.5-flash-lite`) for grounded answer generation.

---

## 1. RAG Architecture and Workflow

```mermaid
flowchart LR
    A[novapay_global_hr_manual_50p.pdf] --> B[PDF Ingestion - pypdf]
    B --> C[Text Chunking - 900 chars, 180 overlap]
    C --> D[Local Embeddings - all-MiniLM-L6-v2]
    D --> E[(Persistent ChromaDB - ./chroma_db)]
    Q[User Question] --> F[Query Embedding & Top-K Retrieval]
    E --> F
    F --> G[Strict Grounding Prompt + Gemini LLM]
    G --> H{Answer in Context?}
    H -- Yes --> I[Return Answer + Source Page/Chunk IDs]
    H -- No --> J[Return exact '[not found]']
```

### Workflow Summary
1. **Ingestion (`ingest.py`)**: Extracts text page-by-page from `novapay_global_hr_manual_50p.pdf` using `pypdf.PdfReader`.
2. **Chunking (`ingest.py`)**: Splits each page into overlapping chunks (`chunk_size=900`, `chunk_overlap=180`), preferring newline/word boundaries, and assigns metadata (`page`, `chunk_id` such as `p11_c0`).
3. **Embedding Generation & Persistence (`ingest.py`)**: Uses ChromaDB's local ONNX `DefaultEmbeddingFunction` (`all-MiniLM-L6-v2`) and `chromadb.PersistentClient(path="./chroma_db")` to store all **136 chunks** on disk. On subsequent runs, if the collection already contains documents, it reloads directly without regenerating embeddings.
4. **Retrieval & Grounded Generation (`rag.py`)**:
   - `answer(question: str) -> dict` retrieves the top 6 most relevant chunks from ChromaDB.
   - Sends the retrieved chunks (annotated with `[Page X | Chunk ID]`) to Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`) with a strict system prompt forbidding external knowledge or assumptions.
   - Returns `{"answer": <str>, "sources": [<page_or_chunk_id>, ...]}`. If the answer is not present in the PDF, it returns `{"answer": "[not found]", "sources": []}`.

---

## 2. Project Structure

```text
.
├── novapay_global_hr_manual_50p.pdf   # 50-page HR policy knowledge source
├── ingest.py                          # PDF loading, chunking, embeddings, ChromaDB persistence
├── rag.py                             # RAG retrieval + Gemini strict-grounding answer() function
├── main.py                            # CLI runner for Q1–Q5 assessment & ad-hoc queries
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variable template
├── .gitignore                         # Ignores .venv, .env, chroma_db/
└── README.md                          # Project documentation & assessment results
```

---

## 3. Setup & Execution

### Prerequisites
- Python 3.9+
- A Gemini API key set in `.env` or environment variables (`GEMINI_API_KEY`)

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Build / Verify Vector Database
```bash
python ingest.py
```

### Run Assessment Questions (Q1–Q5)
```bash
python main.py
```

### Programmatic Usage
```python
from rag import answer

result = answer("What is the cliff period and total vesting schedule for ESOPs granted to Band-3 engineers?")
print(result)
# {"answer": "...", "sources": ["Page 11 (p11_c0)", "Page 11 (p11_c1)"]}
```

---

## 4. Assessment Questions & Generated Outputs

### Q1. What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?
- **Generated Answer**: All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.
- **Sources**: `['Page 11 (p11_c0)', 'Page 11 (p11_c1)']`

### Q2. Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?
- **Generated Answer**: `[not found]`
- **Sources**: `[]`

### Q3. What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?
- **Generated Answer**: The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes).
- **Sources**: `['Page 27 (p27_c0)']`

### Q4. How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?
- **Generated Answer**: All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement.
- **Sources**: `['Page 39 (p39_c0)']`

### Q5. What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?
- **Generated Answer**: `[not found]`
- **Sources**: `[]`

---

## 5. Expected Answers vs. Actual Generated Answers

| Question | Expected Answer (from PDF) | Actual Generated Answer | Match? |
| :--- | :--- | :--- | :--- |
| **Q1** | 1-year (12-month) cliff (25% vests); 4-year (48-month) total vesting schedule with remaining 75% vesting quarterly over 12 quarters (Page 11). | All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | Exact Match |
| **Q2** | `[not found]` (Cafeteria lunch menu is not in the PDF). | `[not found]` | Exact Match |
| **Q3** | $350 USD per night, excluding local occupancy taxes (Page 27). | The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes). | Exact Match |
| **Q4** | 6 weeks (30 working days) of 100% paid paternity leave, taken within 6 months (26 weeks) of birth or adoption placement (Page 39). | All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | Exact Match |
| **Q5** | `[not found]` (Consumer gold credit card APR is not in the PDF). | `[not found]` | Exact Match |

---

## 6. Execution Output & Screenshot

```text
========================================================================
NovaPay Global HR, Compensation & Benefits Policy Assistant
========================================================================

Q1. What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?
Answer : All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.
Sources: ['Page 11 (p11_c0)', 'Page 11 (p11_c1)']
------------------------------------------------------------------------

Q2. Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?
Answer : [not found]
Sources: []
------------------------------------------------------------------------

Q3. What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?
Answer : The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes).
Sources: ['Page 27 (p27_c0)']
------------------------------------------------------------------------

Q4. How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?
Answer : All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement.
Sources: ['Page 39 (p39_c0)']
------------------------------------------------------------------------

Q5. What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?
Answer : [not found]
Sources: []
------------------------------------------------------------------------
```

> **Note:** Add a screenshot of your terminal execution here (e.g., `![Execution Screenshot](screenshot.png)`) before your final GitHub push.
