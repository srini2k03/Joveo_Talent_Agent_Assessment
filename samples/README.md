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
