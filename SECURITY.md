# Security Policy

## Supported Versions

| Version | Supported          |
| :------ | :----------------- |
| 1.0.x   | :white_check_mark: |

---

## Reporting a Vulnerability

If you discover a security vulnerability in TokenMS, please report it privately rather than opening a public issue on GitHub.

### Reporting Procedure
- Email your findings directly to the repository maintainers.
- Include a detailed description of the vulnerability, steps to reproduce, and the potential impact.
- Maintainers will acknowledge receipt within 48 hours and work on a patch promptly.

### Local-First Security Boundary
TokenMS operates strictly local-first:
- Zero external network requests or third-party cloud API dependencies for core retrieval.
- AST symbol patching is guarded by structural preconditions and atomic file replacement.
- File indexing respects `.gitignore` rules and does not traverse sensitive system directories.



email at -harshnexx@gmail.com