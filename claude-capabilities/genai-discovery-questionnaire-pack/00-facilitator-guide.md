# GenAI Project Discovery Questionnaire Pack

Dec 8, 2026 · @hthermor

## Purpose and how to use this pack

This pack collects the answers needed before designing or building a generative AI solution with any model provider (Claude, Gemini, OpenAI, open models and others), from a first proof of concept (POC) to a production application or an internal platform. Each questionnaire targets one group of stakeholders and is written so that people with no AI or technical background can answer most of it.

The pack has three parts:

1. **This guide** (facilitator only): who to ask, how to read the questions, how to run sessions, and what to do with the answers.
2. **Seven questionnaires** (one tab each, under *Questionnaires*): A. Executive sponsor, B. Business and process owner, C. Data owner, D. Security, privacy, legal and compliance, E. IT, architecture and platform, F. Engineering team, G. Operations, finance and change.
3. **Stage-gate readiness checklist** (tab): the minimum answers required before moving from POC to pilot, pilot to production, and production to platform.

Use it the same way on every engagement: send the questionnaires before the first workshop, review the answers, then use workshops only for gaps, conflicts and decisions. The answers feed directly into the Engagement Profile used to start the blueprint.

## Who answers what

Send each person only the questionnaire for their role. One person can hold several roles in a small company, and that's fine.

| Questionnaire | Typical respondents | Typical technical level | Time to answer | Needed from |
| --- | --- | --- | --- | --- |
| A. Executive sponsor | CEO, BU head, CIO/CDO, budget holder | Non-technical | 20 min | POC |
| B. Business and process owner | Product owner, process lead, domain expert, future end-user lead | Non-technical to informed | 45 min | POC |
| C. Data owner | Data steward, knowledge manager, records owner, BI lead | Informed | 30 min | POC |
| D. Security, privacy, legal and compliance | CISO, DPO, legal counsel, risk/compliance officer, internal audit | Specialist (non-AI) | 45 min | POC (light), pilot (full) |
| E. IT, architecture and platform | Enterprise architect, cloud/infra lead, IAM, network | Specialist | 45 min | Pilot |
| F. Engineering team | Tech lead, developers, DevOps, QA | Specialist | 30 min | POC |
| G. Operations, finance and change | Ops/support lead, FinOps, procurement, HR/change, training | Non-technical to informed | 30 min | Pilot |

As facilitator, you also fill in the *Facilitator observations* lines at the end of each questionnaire after reviewing the answers.

## How to read a question

Every question carries two tags, a plain-language prompt, and a short reason so respondents understand why it matters.

**Depth tag: who can answer it**

| Tag | Meaning | Example respondent |
| --- | --- | --- |
| **\[L1\]** | Anyone in the role can answer. No technical knowledge needed. | Sponsor, process owner |
| **\[L2\]** | Needs working knowledge of the systems or data involved. | Data steward, product owner |
| **\[L3\]** | Needs a specialist. Skip it if it's not your area, and write who should answer. | Security architect, tech lead |

**Stage tag: when the answer is required**

| Tag | Stage | What it means |
| --- | --- | --- |
| **\[POC\]** | Proof of concept | A few weeks, sample or synthetic data, small team, proving value and feasibility |
| **\[PILOT\]** | Pilot | Real users and real data, in a limited scope, with controls in place |
| **\[PROD\]** | Production | Business-critical, supported, monitored, audited |
| **\[PLAT\]** | Platform | Shared capability reused by several teams or projects (for example a shared coding-agent configuration, a plugin marketplace or a central API gateway) |

A question tagged \[POC\] is needed from the start. A question tagged \[PROD\] can be answered later, but answering it early avoids rework.

**Rules for respondents** (copy these into the invitation email)

- "I don't know" is a valid and useful answer. Add who might know.
- Give examples rather than definitions. A real document, ticket or screenshot beats a description.
- Ranges are fine ("roughly 200 to 500 per day").
- If a question doesn't apply, write N/A and one line on why.
- Each technical term is explained in the *Plain words* note under the question.

## Running the discovery

Ask the questions asynchronously first and keep workshops for decisions. For a POC, the whole discovery should take one to two weeks.

1. **Kick-off (30 min, sponsor + process owner).** Explain the stage you're targeting and send questionnaires A and B.
2. **Async round 1 (3 to 5 days).** A, B, C and F. These define the use case, the data, and how the team works.
3. **Review and conflict scan (facilitator).** Compare answers across roles. Disagreements are findings, for example the sponsor expecting full automation while the process owner expects drafting help.
4. **Async round 2 (3 to 5 days).** D, E and G, sized to the target stage.
5. **Workshop 1: use case and value (60 to 90 min).** Business, data and engineering. Close the gaps on success criteria and the data.
6. **Workshop 2: risk and architecture (60 to 90 min).** Security, legal, IT and engineering. Agree data handling, access path and controls.
7. **Readout.** The Engagement Profile, assumptions, blockers, and the go/no-go recommendation for the target stage.

**Adjust depth to the target stage**

| Target stage | Questionnaires in full | Questionnaires in light form | Workshops |
| --- | --- | --- | --- |
| POC | A, B, C, F | D (\[POC\] questions only) | 1 combined |
| Pilot | A, B, C, D, F | E, G | 2 |
| Production | All seven | none | 2, plus a security review |
| Platform | All seven, with every \[PLAT\] question | none | 2, plus a governance board session |

**Tips for mixed technical levels**

- Never send \[L3\] questions to non-specialists. Filter by tag before sending.
- In workshops, use a real example from questionnaire B (an actual email, case or report) to anchor the discussion. Abstract terms lose non-technical participants.
- Show a short live demo of the candidate model or assistant on a sample task before the first workshop. It sets expectations better than any slide.
- Translate the specialist answers back into business consequences in the readout ("EU-only data processing adds a constraint on which model provider we use").

## After the intake

The answers become the Engagement Profile that starts the blueprint. The table shows where each profile field comes from.

| Engagement Profile field | Main source questions |
| --- | --- |
| Client, industry, size, goal and horizon | A1, A2, A6, B1 |
| Use case and success criteria | A3, A4, B1 to B8 |
| Regulatory scope | D1 to D5 |
| Data sensitivity and residency | C1 to C7, D6 to D9 |
| Model access path | E1 to E3, D8 |
| AI plans and seats, entry points | E4, F1 to F3, G6 |
| Identity, SCM, ticketing, observability | E5 to E9, F4 |
| AI maturity and team topology | A5, F5, F6, G1 |
| Pillar priorities (ranked) | A7 (sponsor), checked against B, D, E and G |
| Constraints and non-negotiables | A8, D10 to D13, E10 |

**Blockers: stop and escalate before building**

- No named business owner, or no measurable success criterion (A3, B6).
- Data that may not leave a jurisdiction or system, with no compliant access path identified (C5, D8, E2).
- Legal or the DPO not yet consulted for a use case that touches personal data (D6).
- The use case makes fully automated decisions about people (hiring, credit, health, access to services) with no human review planned (B9, D3).
- No one can name who will run, pay for or support the solution after the pilot (G1, G4).

**Red flags: proceed, but record them as risks**

- Answers from different roles contradict each other on scope, users or data.
- "Accuracy must be 100%" with no fallback process (B7).
- No sample data or real examples available within two weeks (C3).
- Developers already use unmanaged AI tools with company code or data (F7).
- Budget owner unknown, or cost expectations far below what the expected volume implies (A6, G4).

Record every "I don't know" as an assumption with an owner and a due date. Revisit assumptions at each stage gate.
