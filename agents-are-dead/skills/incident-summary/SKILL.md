---
name: incident-summary
description: Turns raw service logs from one incident into a severity, a customer impact line and a timeline, in a fixed format. Use when the user pastes logs or asks for an incident summary or a postmortem draft.
metadata:
  execution: subagent
---

# Incident summary

Input: the raw log lines of one incident.
Output: exactly this format and nothing else:

```
Severity: SEV<n>
Impact: <one sentence on what customers saw>
Timeline:
- <HH:MM> <event>
```

1. Read `references/severity.md` and pick the severity from its table.
2. Keep only events that changed the state of the service (errors starting, a deploy, a rollback, recovery).
3. Use the log's own timestamps; never invent one.
