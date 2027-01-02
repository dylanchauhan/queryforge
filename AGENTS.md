At the end of every QueryForge task, append a dated WORKLOG.md entry and
commit and push it with the work. Record the change and rationale, checks
and CI, metric deltas, GPU time and cost, and outstanding decisions. Use
Git history for the entry's own hash and backfill the hash and CI outcome
on the next task. Keep credentials and raw runs out of Git.

At the end of every QueryForge task, save the full final reply to the user
word for word in docs/replies/YYYY-MM-DD-HHMM-<short-task-name>.md.
Use Pacific time (America/Los_Angeles), a 24-hour clock and a short
hyphenated task name. Include any questions or decisions awaiting the
user in the final reply. Preserve the exact Markdown, links and formatting
without adding a heading or metadata. Commit and push the reply with the
work and WORKLOG.md in the same PR when there is one. Verify the saved
text matches the final reply before sending it.
