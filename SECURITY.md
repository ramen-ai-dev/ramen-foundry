# Security Policy

## Reporting a Vulnerability

Please do **not** report security findings, policy-gate evasions, or credential-handling issues in public GitHub Issues or pull requests.

Report security issues privately through either channel:

1. **Email:** [contact@ramenai.dev](mailto:contact@ramenai.dev)
2. **GitHub Private Vulnerability Reporting:** Use the **Security -> Advisories -> Report a vulnerability** flow on the `ramen-ai-dev/ramen-foundry` repository.

Please include:

- The affected `ramen-foundry` version and Python version.
- Minimal reproduction inputs or test vectors and observed vs. expected behavior.
- Any relevant platform details (Linux, macOS, or Windows).

## Supported Versions

Security fixes are released on the latest `0.8.x` minor line of ramen foundry.

## Disclosure Process

The ramen ai engineering team acknowledges private reports promptly, validates the finding, prepares a regression test and patch release, and coordinates disclosure timing with the reporter once a fixed version is published on PyPI.
