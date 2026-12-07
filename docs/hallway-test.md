# Desktop acceptance: three-student test

Run only with measured CI-built installers on the intended native platforms.
This protocol is not evidence the test has been completed.

Use three non-technical students. Provide a small, licensed sample course and
a written topic query, but no terminal instructions or coaching. Obtain consent
before observing; record no private document contents.

Each participant should complete these tasks unaided within five minutes:

1. Install and open the matching app.
2. Choose the sample course folder and finish setup.
3. Find a passage for the supplied topic and open its source file.
4. Use the global quick-search shortcut and return to the main preview.

Also observe errors, keyboard focus, unclear permission/security warnings and
whether progress is understandable. Afterward, check hide/reopen/quit and
confirm that no app-owned sidecar remains. Separately test attaching to a
CLI-owned service and confirm that app quit does **not** stop it.

| Participant | OS/architecture | Installer/build | Elapsed | Unaided? | Blockers |
| --- | --- | --- | --- | --- | --- |
| 1 | Pending | Pending | — | — | — |
| 2 | Pending | Pending | — | — | — |
| 3 | Pending | Pending | — | — | — |

File every blocker, fix and rerun. Acceptance requires all three to succeed,
plus native Narrator/VoiceOver spot checks, keyboard-only setup/search/settings,
crash/EOF cleanup, offline-network auditing and installer size gates.
