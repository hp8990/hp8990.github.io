# E. IT, architecture and platform

**For:** enterprise or solution architect, cloud and infrastructure lead, IAM, network and endpoint management. **Time:** about 45 minutes.

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| E1 | Which cloud providers are approved and used today (AWS, Azure, Google Cloud, other), and which is preferred for new workloads? | L2 · POC | Models are reachable through provider APIs (Anthropic, OpenAI, Google, Mistral), cloud platforms (Amazon Bedrock, Google Vertex AI, Azure AI Foundry) or self-hosting of open models. Existing contracts and controls often decide the path. |  |
| E2 | Which regions are allowed? Is there an existing account, project or subscription where AI models can be enabled, with quotas? | L3 · POC | Model and feature availability differs by provider and region. |  |
| E3 | Are there existing contracts or committed spend with a cloud or AI provider that should be used? | L2 · POC | Commitments can make one path much cheaper. |  |
| E4 | Which AI subscriptions exist today, if any (business plans for Claude, ChatGPT, Gemini or Copilot; coding-agent seats; API accounts)? Who administers them? | L2 · POC | Determines which admin controls, SSO and managed settings are available. |  |
| E5 | Which identity provider is used (Entra ID, Okta, Google, other)? Are SSO and automated user provisioning (SCIM) required for every tool? | L3 · POC | Access control and offboarding depend on it. |  |
| E6 | Which source control and CI/CD tools are used (GitHub, GitLab, Azure DevOps, Bitbucket; Actions, Jenkins, other)? | L2 · POC | Coding agents, if used, integrate with these for reviews, automation and headless runs. |  |
| E7 | Which collaboration and work-tracking tools hold context the AI should reach (Jira, Confluence, ServiceNow, SharePoint, Slack, Teams, Notion)? | L2 · POC | Candidates for MCP connectors. *Plain words:* MCP is a standard way to connect AI to other tools. |  |
| E8 | Which monitoring, logging and SIEM tools are used (Datadog, Splunk, Sentinel, Grafana, CloudWatch)? Must AI usage and audit logs flow into them? | L3 · PILOT | Needed for cost tracking, audit and incident response. |  |
| E9 | How are secrets and API keys managed (vault, cloud secret manager)? Are personal API keys allowed? | L3 · POC | Keys must never sit in code, prompts or config files. |  |
| E10 | Network constraints: proxies, egress allowlists, private connectivity requirements, TLS inspection, air-gapped zones? | L3 · POC | These often block AI tools on day one if not planned. |  |
| E11 | How are developer machines managed (MDM, OS, admin rights)? Can IT push configuration files to every machine? | L3 · PILOT | Organization-wide policies for AI tools, such as a coding agent, are often deployed as managed settings on each machine. |  |
| E12 | Which internal systems or APIs must the solution read from or write to? Do they have documented APIs and test environments? | L2 · PILOT | Integration is often the largest share of the effort. |  |
| E13 | What availability and recovery targets apply (uptime, recovery time, recovery point)? Is a second model provider or region required as a fallback? | L3 · PROD | Drives multi-region or multi-provider design and degraded modes. |  |
| E14 | Is there a platform team that could own shared AI components (gateway, plugin marketplace, prompt and evaluation tooling, cost dashboards) for several projects? | L2 · PLAT | Decides whether to build a platform layer or keep it project-local. |  |

**Facilitator observations**

- Recommended model access path and region, and why:
- Integration list, with effort estimate (S, M or L):
- Day-one blockers (network, identity, procurement):
