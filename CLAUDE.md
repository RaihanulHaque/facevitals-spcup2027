# Context for Claude Code

SP Cup 2027 Round 2: estimate HR and SpO2 from RGB face video. Due 16 January 2027.

Read `docs/FINDINGS.md`, then `docs/PLAN.md`. Work through the plan in order and tick items off as they are finished.

- This repo is public. Never commit patient data, names, face images, label sheets, per-person results or credentials.
- Ask the user about the status of any non-public dataset before using it or describing it here.
- Split train and test by person, never by clip.
- Always show SpO2 results next to a constant-guess baseline.
- Keep raw colour levels for SpO2. Do not min-max scale its inputs.
- Code should run on macOS (CPU or MPS) and on Linux with CUDA.
- The Round 1 code is the team's Kaggle code pack. Ask the user for access; it is not copied here.
