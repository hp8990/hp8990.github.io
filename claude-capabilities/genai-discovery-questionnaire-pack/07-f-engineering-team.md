# F. Engineering team

**For:** tech lead, developers, DevOps, QA. **Time:** about 30 minutes. If a coding agent is used (Claude Code, Codex, Gemini CLI, Cursor, GitHub Copilot or another), the answers feed its setup directly: project instructions (for example CLAUDE.md or AGENTS.md), skills, slash commands, hooks, subagents and MCP connectors.

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| F1 | Does the team use a coding agent today (Claude Code, Codex, Gemini CLI, Cursor, GitHub Copilot, another, or none)? How many people, on which plan, and for what? | L2 · POC | Sets the starting point and adoption gap. |  |
| F2 | Which operating systems, IDEs and terminals do developers use (VS Code, JetBrains, other; macOS, Windows, Linux, WSL, containers)? | L2 · POC | Affects installation, managed-settings paths and hook scripts. |  |
| F3 | Besides or instead of a coding agent, which entry points are needed: a custom application on a model provider's API or agent SDK, AI assistant apps (web or desktop) for non-developers, CI pipelines running headless? | L2 · POC | Scopes which parts of the blueprint apply. |  |
| F4 | Which repositories, languages, frameworks and build tools are in scope? Is it a monorepo or many repos? | L2 · POC | Shapes the layout of agent instruction files (CLAUDE.md, AGENTS.md or equivalent) and where settings live. |  |
| F5 | How large is the team, and how experienced with AI-assisted development (none, some, daily use)? Is there a platform or enablement team? | L1 · POC | Drives the training plan and the level of central control. |  |
| F6 | What engineering practices are in place: code review, branch protection, tests and coverage gates, linting, security scanning (SAST, secret scanning, dependencies)? | L2 · POC | AI-written code must pass the same gates. Existing checks can be reused as hooks. |  |
| F7 | Are developers already using other AI tools, personal accounts or browser chatbots with company code? | L1 · POC | Unmanaged usage is a risk to replace, not ignore. |  |
| F8 | Which conventions should the AI always follow (architecture rules, naming, error handling, documentation, commit format)? Are they written down anywhere? | L2 · POC | They become project instructions (CLAUDE.md, AGENTS.md or equivalent) and skills. |  |
| F9 | Which repetitive tasks would you most like to automate? (for example writing tests, migrations, reviewing PRs, release notes, incident triage, scaffolding a service) | L1 · POC | Candidates for skills, slash commands and subagents. |  |
| F10 | Which rules must never be broken, even if the AI is asked to? (for example never touch production config, never commit secrets, never run destructive commands) | L2 · POC | These must be enforced with permission rules and hooks, not just written as instructions. |  |
| F11 | How do you test quality today, and how would you test AI outputs (golden test sets, reviewer scoring, automated evaluations)? | L3 · PILOT | Evaluations are the safety net for prompt, model and plugin changes. |  |
| F12 | How should shared AI configuration be versioned and distributed across teams (one repo, an internal plugin marketplace, per-team overrides)? | L3 · PLAT | Defines the plugin and marketplace strategy and how teams customize without breaking central rules. |  |

**Facilitator observations**

- Candidate primitives: agent instruction-file content (F8), skills and commands (F9), hooks and deny rules (F10), MCP connectors (E7):
- Shadow AI to replace (F7):
- Evaluation readiness (F11):
