# Stage-gate readiness checklist

A project moves to the next stage only when every item for that gate is ticked or recorded as an accepted risk, with an owner. Question references show where the evidence comes from.

## Gate 0: Start the POC

- [ ] Named sponsor and business owner (A9)
- [ ] Problem statement with at least one measurable success criterion and a baseline (A3, B6)
- [ ] 3 to 5 real input examples and expected outputs collected (B3, B4)
- [ ] Sample data available, real or anonymized, with data owner approval (C3)
- [ ] Data classification and personal-data check done; DPO informed if personal data is involved (C6, C7, D6)
- [ ] Allowed model access path and region agreed for POC data (C5, D8, E1, E2)
- [ ] Pillar priorities ranked (A7)
- [ ] Coding agent (if one is used) available to the POC team, with baseline permissions and deny rules for secrets and destructive commands (F1, F10, D12)
- [ ] POC duration, budget and stop criteria agreed (A6)

## Gate 1: POC to pilot

- [ ] POC results measured against the success criteria, with a go/no-go decision recorded (B6)
- [ ] Test set of at least 30 to 50 representative cases, including edge cases, with a repeatable evaluation (B10, F11)
- [ ] Autonomy level and human-review points defined (B7, B9)
- [ ] AI Act or regulatory classification confirmed (D3)
- [ ] DPIA or AI impact assessment started, if required (D7)
- [ ] Vendor terms reviewed: retention, training use, processing locations (D8, D9)
- [ ] SSO, provisioning and mandatory security controls configured (D10, E5)
- [ ] Access to data respects existing user permissions (C8)
- [ ] Third-party connectors and plugins approved (D13)
- [ ] Managed settings deployed for pilot users; hooks enforce the never-break rules (E11, F10)
- [ ] Pilot users named and trained; feedback channel ready (G2, G6, G7)
- [ ] Cost tracking and a monthly alert threshold in place (G4)
- [ ] Works council or employee representatives consulted, if required (G8)

## Gate 2: Pilot to production

- [ ] Pilot KPIs met and value confirmed by the sponsor (A4, G9)
- [ ] Evaluation suite runs automatically on every change to prompts, skills, plugins or model version (F11)
- [ ] Security testing done, including prompt-injection and data-leakage tests; findings closed (D14)
- [ ] Audit logging and retention meet requirements; logs flow to the SIEM (C11, D5, E8)
- [ ] Availability and recovery targets defined; fallback or degraded mode tested (B12, E13)
- [ ] Operating owner, support model and SLAs agreed (G1, G2, G3)
- [ ] AI incident process documented and tested (D15)
- [ ] DPIA signed off; governance board approval recorded (D2, D7)
- [ ] Production cost model validated against real volume; budget owner signed (G4)
- [ ] Exit and model-upgrade plan documented (G10)

## Gate 3: Production to platform

- [ ] At least two more teams or use cases committed to reuse the capability (B13)
- [ ] Platform owner and funding model in place (E14)
- [ ] Shared configuration versioned and distributed through an internal plugin marketplace, with a release process (F12)
- [ ] Core vs. team-specific configuration separated; teams can extend without weakening central rules (F12, D10)
- [ ] Chargeback or showback per team in place (G4)
- [ ] Onboarding guide and training for new teams (G7)
- [ ] Platform-level evaluation, security review and connector approval process run by the platform team (D13, F11)
