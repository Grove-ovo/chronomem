# Security Policy

## Supported versions

ChronoMem is before 1.0 and moves quickly. Security fixes are made for the
latest minor release only.

| Version | Supported |
| ------- | ---------- |
| 0.2.x   | yes        |
| < 0.2   | no         |

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Use GitHub's private vulnerability reporting: **Security** tab →
**Report a vulnerability**. The report is visible to the maintainers only, and
you can be credited when it is fixed. If that button is missing, email
`chinesegrove@gmail.com` instead and mark it as a security report; do not put
the details into a public issue.

A good report tells us:

- the version and the platform you run ChronoMem on;
- how to reproduce the problem, with a memory value, an anchor path or a
  database file if one is involved;
- what an attacker would gain.

Areas where a bug would count as a security problem rather than a normal
defect: an anchor path that reads files outside its workspace, a generated
timeline page that executes script, a way to make the engine return a memory
that was retracted or superseded, and database files from untrusted sources.

You can expect an initial reply within 14 days. If a fix is warranted it ships
in a patch release and is listed in `CHANGELOG.md`.
