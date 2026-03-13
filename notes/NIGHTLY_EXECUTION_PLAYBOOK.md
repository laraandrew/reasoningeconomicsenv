# Nightly Execution Playbook

Goal: ship small, independent PRs that are easy to review.

## Per-run targets
- 1 focused change per branch
- Keep scope tight (bugfix, cleanup, docs, or small MVP step)
- Avoid touching unrelated modules

## Done criteria
1. Local validation complete (tests/checks where available)
2. Clear commit message with intent
3. PR contains verification notes and risk summary

## Anti-sprawl rules
- If a task grows, split it into follow-up PRs
- Prefer deleting dead code over adding complexity
- Keep implementation obvious over clever
