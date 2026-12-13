# Sample runs

Two real runs of the agent against the live Adzuna API and Gemini (`gemini-flash-latest`, fallback
`gemini-flash-lite-latest`), on 2026-12-13. Each folder holds exactly what the agent wrote:
`brief.md` (the brief), `brief.json` (the `MarketBrief` Pydantic model) and `transcript.md`
(questions and answers, request interpretation, every `search_jobs` tool call, and the node trace).
Neither run hit a fallback: the run notes list no warnings.

| | 1. Clear request | 2. Ambiguous request |
|---|---|---|
| Request | `Data Analyst, Bangalore` | `Engineer, Texas` |
| Paused for clarification? | **No.** Judged clear, went straight through | **Yes.** One `interrupt()` with 2 questions, resumed with `Command(resume=...)` |
| Interpreted as | Data Analyst · Bangalore, India | Software Engineer · Austin, Texas, US |
| Postings fetched → unique → relevant → analysed | 87 → 73 → 70 → 70 | 120 → 91 → 87 → 87 |
| Fetch attempts / Adzuna API calls | 1 (no broadening) / 6 | 1 (no broadening) / 4 |
| Analysis batches (parallel `Send`) | 2 | 3 |
| Hiring outlook | 🟠 Competitive | 🟠 Competitive |
| Disclosed pay (per year) | median ₹15.0 L; middle 50% ₹12.8 L – ₹17.5 L (7 of 70 disclosed, Low confidence) | median $169,050; middle 50% $148,500 – $190,438 (20 of 87 disclosed, High confidence) |
| Lead skills | Business Intelligence, AI, SQL, Data Modeling, Data Quality | C++, Python, Linux, Java, C |
| Files | [brief.md](01_clear_data_analyst_bangalore/brief.md) · [brief.json](01_clear_data_analyst_bangalore/brief.json) · [transcript.md](01_clear_data_analyst_bangalore/transcript.md) | [brief.md](02_ambiguous_engineer_texas/brief.md) · [brief.json](02_ambiguous_engineer_texas/brief.json) · [transcript.md](02_ambiguous_engineer_texas/transcript.md) |

## Run 2: the clarifying pause

| # | Question asked by the agent | Answer given |
|---|---|---|
| 1 | Which kind of engineer: software, civil, mechanical, or electrical? | Software engineer |
| 2 | Are you searching across Texas statewide, or for a specific metro like Austin, Dallas, or Houston? | Austin metro area |

After resuming, the agent re-assessed the request as clear and planned titles
`Software Engineer`, `Software Developer` and `Software Development Engineer` in "Austin, Texas",
excluding title words `civil`, `mechanical`, `electrical` and `hardware`.

## Reproduce

```bash
python -m scout "Data Analyst, Bangalore" --out samples/01_clear_data_analyst_bangalore
python -m scout "Engineer, Texas" --out samples/02_ambiguous_engineer_texas
```

The CLI asks the clarifying questions in the terminal. Live job data changes daily, so the numbers will differ.

## Reading notes

- Adzuna returns ad snippets (~500 characters), so skill counts are lower bounds. Only 7 Bangalore
  ads disclose pay, so that band is Low confidence.
- "Adzuna reports ~N matching ads" is the total for the primary title query only. In run 1 the
  other title variants add more postings, so 70 analysed exceeds the 63 reported for "Data Analyst".
- Skill findings are tagged High because their evidence base is every analysed posting (70 / 87).
  However, only 39 / 33 of those ads name any skill, and the leading skills appear in 4–17 postings,
  so read the skill *ranking* as indicative. A stricter rule would size skill confidence by the
  postings that actually mention skills. That is on the improvement list.

## How these files were produced

`brief.json` and `transcript.md` are the agent's output, unedited. After the runs, a labelling bug
in the Markdown renderer was fixed: question numbers repeated the round number, so run 2 showed
"Q1" twice. Both `brief.md` files were then regenerated with
`render_markdown(MarketBrief.model_validate_json(brief.json))`, a pure function of the JSON.
Run 1 came out byte-identical. Run 2 changed only in the two question labels. No file was edited by hand.
