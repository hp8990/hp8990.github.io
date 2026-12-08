# C. Data owner

**For:** whoever is responsible for the documents, records, knowledge bases or databases the solution will use. **Time:** about 30 minutes.

| # | Question | Tags | Why we ask | Answer |
| --- | --- | --- | --- | --- |
| C1 | Which information sources will the AI need to read? List each one (for example SharePoint site, CRM, ticketing tool, wiki, file shares, databases, code repositories). | L1 · POC | Each source needs a connection, permissions and an owner. |  |
| C2 | For each source: what format is it (text documents, PDFs, scans, spreadsheets, database tables, images, audio), and roughly how much is there? | L2 · POC | Format and volume decide how the data is prepared and searched. |  |
| C3 | Can we have a representative sample within two weeks? Can it be real data, or must it be anonymized or synthetic for the POC? | L1 · POC | No sample means no meaningful POC. |  |
| C4 | How current and reliable is this information? Are there duplicates, outdated versions or known errors? | L2 · POC | AI repeats what it reads. Poor sources mean poor answers. |  |
| C5 | Where is the data physically stored (country, cloud region, on-premises), and is there any rule about where it may be processed? | L2 · POC | Determines which model access path is allowed. *Plain words:* sending data to an AI model is processing it, possibly in another country. |  |
| C6 | How is this data classified internally (public, internal, confidential, restricted)? | L1 · POC | Classification decides which controls apply. |  |
| C7 | Does it contain personal data (names, emails, IDs), sensitive personal data (health, biometrics, beliefs), financial data, trade secrets, or third-party data under contract? | L1 · POC | Triggers privacy and legal review (questionnaire D). |  |
| C8 | Who is allowed to see what today? Should the AI respect the same permissions for each user? | L2 · PILOT | An AI that can read everything can leak to anyone who asks. |  |
| C9 | How often does the data change, and how quickly must the AI see changes (real-time, daily, weekly)? | L2 · PILOT | Drives the update pipeline and its cost. |  |
| C10 | Do licenses, contracts or copyright limit how this content can be used (for example supplier documents, purchased reports)? | L2 · PILOT | Some content can't legally be fed to third-party services. |  |
| C11 | Should the AI's outputs and conversations be stored? For how long, and who may see them? | L2 · PROD | Sets logging, retention and audit design. |  |

**Facilitator observations**

- Data sensitivity level (highest across sources):
- Residency constraint, and whether it matches E2:
- Data-readiness risk (low, medium or high), and why:
