# D. Security, privacy, legal and compliance

**For:** CISO or security architect, DPO, legal counsel, risk and compliance, internal audit. **Time:** about 45 minutes. Respondents are specialists in their field but may be new to AI, so AI-specific terms are explained.

**Regulation and governance**

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| D1 | Which laws, regulations and standards apply to this business unit and this data? (for example GDPR, EU AI Act, HIPAA, PCI DSS, DORA, NIS2, SOC 2, ISO 27001, ISO 42001, sector rules) | L2 · POC | Sets the compliance baseline every design choice is checked against. |  |
| D2 | Does the company have an AI use policy, an approved-tools list, or an AI governance board? What does it require before a pilot or a go-live? | L2 · POC | The project must fit existing governance, not bypass it. |  |
| D3 | Could this use case be classified as high-risk or prohibited under the EU AI Act or similar rules (for example employment, credit, essential services, biometrics)? Who decides the classification? | L3 · POC | High-risk classification adds documentation, oversight and conformity obligations. |  |
| D4 | Is there a sector regulator to notify or consult (for example for outsourcing or third-party ICT risk)? | L3 · PILOT | Some regulators require notice before using a new critical provider. |  |
| D5 | What must be auditable, and for how long? (who asked what, which data was used, what the AI answered, who approved) | L2 · PILOT | Shapes logging and evidence retention. |  |

**Privacy and data handling**

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| D6 | Has the DPO or privacy team been consulted? What is the legal basis for processing personal data in this use case? | L2 · POC | Required before any real personal data is used. |  |
| D7 | Is a DPIA (data protection impact assessment) or an AI impact assessment required? Who writes and signs it? | L3 · PILOT | Often on the critical path to a pilot. |  |
| D8 | Which processing locations are allowed (country or region)? Is an EU-only or in-country path required? Are the model provider's data processing terms already reviewed? | L3 · POC | Decides between direct provider APIs (Anthropic, OpenAI, Google, Mistral), cloud platforms (Amazon Bedrock, Google Vertex AI, Azure AI Foundry), self-hosted open models or other paths, and which regions. |  |
| D9 | What are the requirements on vendor data retention and use for training? (for example zero data retention, no training on company data, deletion on request) | L3 · POC | Must be checked against the contract terms of the chosen plan and provider. |  |

**Security controls**

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| D10 | What are the mandatory controls for a new SaaS or AI tool? (SSO, MFA, SCIM provisioning, audit log export to SIEM, encryption, pen test, vendor security review) | L3 · POC | These become hard requirements on the plan and configuration chosen. |  |
| D11 | What may the AI be allowed to do, not just read? (run commands, change files, send emails, call internal systems) Which actions always need human approval? | L3 · POC | *Plain words:* coding agents (for example Claude Code, Codex, Gemini CLI, Cursor, GitHub Copilot) can act on a computer. These actions are restricted by permission rules and automatic checks, often called hooks. |  |
| D12 | How should source code, secrets and intellectual property be protected when developers use AI coding tools? Are some repositories off-limits? | L3 · POC | Drives managed settings, deny rules and secret-scanning hooks. |  |
| D13 | What is the approval process for connecting third-party tools or plugins to the AI (for example MCP servers, marketplace plugins)? | L3 · PILOT | *Plain words:* each connector is new code with access to data. It is a supply-chain risk, like any software dependency. |  |
| D14 | How should AI-specific threats be handled: prompt injection (malicious instructions hidden in documents or web pages), data leakage through answers, and misuse? Is red-teaming required before go-live? | L3 · PROD | Defines the security testing and monitoring scope. |  |
| D15 | How should AI-related incidents be reported and handled (wrong output causing harm, data exposure, misuse)? Is the incident process ready to include them? | L2 · PROD | Production needs a defined owner and process for AI incidents. |  |

**Facilitator observations**

- Regulatory classification and obligations:
- Allowed model access paths and regions:
- Controls that must be enforced deterministically (managed settings, permissions, hooks), not just documented:
- Approvals on the critical path, with expected lead time:
