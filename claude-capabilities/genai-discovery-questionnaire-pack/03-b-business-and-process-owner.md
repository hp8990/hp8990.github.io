# B. Business and process owner

**For:** the person who knows the work as it is done today, and who will own the result. **Time:** about 45 minutes. Real examples are worth more than descriptions: attach them if you can.

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| B1 | Describe the task or process today, step by step, as if explaining it to a new colleague. | L1 · POC | AI is designed around the real workflow, not the ideal one. |  |
| B2 | Who does this work today, how many people, and how often? (for example "6 analysts, about 300 requests a week, peaks at month-end") | L1 · POC | Volume and peaks drive cost, speed and capacity planning. |  |
| B3 | What goes in? Share 3 to 5 real examples of inputs (emails, forms, documents, tickets, code, recordings). | L1 · POC | The examples become the first test set. |  |
| B4 | What should come out? Share 3 to 5 examples of a good result, and one of a bad result. | L1 · POC | Defines "good" concretely so it can be measured. |  |
| B5 | Who will use the solution, and where? (inside an existing tool, a chat interface, email, a developer's terminal, fully in the background) | L1 · POC | Decides the entry point: a coding agent (if any), an AI assistant app, or a custom application built on a model provider's API. |  |
| B6 | How will we measure success in the POC? Pick 1 to 3 measures (time per task, error rate, user satisfaction, cost per case) and today's value for each. | L1 · POC | Without a baseline, improvement can't be proven. |  |
| B7 | What happens when the AI is wrong? Which mistakes are harmless, which are costly, and which are unacceptable? What is the fallback today? | L1 · POC | Sets the level of checking and human review needed. *Plain words:* AI can produce confident but wrong answers, so the design must expect some errors. |  |
| B8 | Which languages, regions, formats or jargon must it handle? | L1 · POC | Affects testing, prompts and instructions. |  |
| B9 | Should the AI suggest (a person decides), act with approval (a person confirms), or act on its own? Does any output affect decisions about people (hiring, credit, health, access to services)? | L1 · POC | Autonomy level drives controls, and decisions about people may be regulated as high-risk. |  |
| B10 | What are the tricky or rare cases an expert knows about? | L2 · PILOT | Edge cases are where AI fails first. They go into the test set. |  |
| B11 | How fast must a result come back? (instantly while someone waits, within minutes, overnight) | L1 · PILOT | Speed requirements affect model choice and cost. *Plain words:* overnight batch processing can cost about half as much as instant answers. |  |
| B12 | What happens to the business if the solution is unavailable for an hour? For a day? | L1 · PROD | Sets availability targets and the backup procedure. |  |
| B13 | If this works, which other teams or processes could reuse it? | L1 · PLAT | Signals whether to build a one-off app or a shared platform capability. |  |

**Facilitator observations**

- Proposed autonomy level and human-in-the-loop points:
- Candidate test set (from B3, B4, B10), number of examples:
- Conflicts with A (scope, value) or G (users, support):
