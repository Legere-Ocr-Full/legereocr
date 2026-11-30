# Security policy

LegereOCR reads files you do not control (scanned PDFs, photos), so it treats every input as hostile: resource limits,
escaped outputs, pinned model hashes. A report that breaks one of those guarantees is welcome.

## Supported versions

| Version | Supported |
|---|---|
| 0.3.x | Yes |
| < 0.3 | No |

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use either channel:

1. GitHub private reporting: on the repository, **Security → Report a vulnerability**.
2. Email: <cristiancamilorobledo@gmail.com> (subject starting with `[LegereOCR security]`).

Include the version (`pip show legereocr`), the platform, the input or command that triggers the problem and the impact
you observed. Do not attach real personal documents: a synthetic file or a generator script is enough.

## What to expect

- Acknowledgement within 7 days.
- A first assessment (accepted, needs more information, or not a vulnerability) within 14 days.
- A fix in a new 0.3.x release for confirmed issues, with credit in the changelog if you want it. Please give us a
  reasonable window before publishing details (coordinated disclosure).

## Threat model

The threat model, the defences in place (input limits, output escaping, model verification, the HTTP service and the MCP
server) and the known limits are documented in [SEGURIDAD.md](SEGURIDAD.md) (in Spanish).
