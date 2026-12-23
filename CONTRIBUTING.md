# Contributing to Observer AI

Thank you for your interest in contributing to Observer AI!
This document outlines how to contribute to this project.

Questions and ideas are welcome on our [Discord](https://discord.com/invite/wnBb7ZQDUC).

## General prerequisites

The following software is required to work on the app:

- Node.js 24 (the version our release workflow uses)
- [pnpm](https://pnpm.io/)

To work on the desktop app, mobile app or CLI you also need:

- [Rust](https://rustup.rs/) (stable)
- The Tauri CLI: `cargo install tauri-cli --version "^2.0"`
- The [Tauri system dependencies](https://v2.tauri.app/start/prerequisites/) for your platform.
  The Linux packages we build with are listed in
  [`release.yml`](.github/workflows/release.yml)

### Getting Started

1. [Fork the repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo)

2. Clone your fork:

   ```bash
   git clone https://github.com/YOUR-USERNAME/Observer.git
   cd Observer
   ```

3. Install dependencies:

   ```bash
   cd app
   pnpm install
   ```

4. Create a new branch from `dev`:

   ```bash
   git checkout dev
   git checkout -b feature/your-feature-name
   ```

## App changes

The web app lives in [`app/src`](./app/src) and is shared by the desktop and mobile apps.
Run these from `app/`:

```bash
pnpm dev          # web app on port 3001
pnpm desktop:dev  # desktop app (also builds the CLI)
```

To type check and build your changes, run:

```bash
pnpm build
```

If you are adding a tool that agents can call, follow [`app/TOOL_ADD.md`](./app/TOOL_ADD.md).

## MCP changes

Changes to how the MCP builds agents can be tested with the end-to-end suite. From `app/`:

```bash
pnpm e2e:login  # once per machine
pnpm e2e
```

See [`app/e2e/README.md`](./app/e2e/README.md) for how to run only some scenarios and how to add a demo.

## CLI changes

The `observe` CLI lives in [`cli`](./cli). To build it, run this from the repository root:

```bash
cargo build --manifest-path cli/Cargo.toml
```

## Documentation Guidelines

When contributing to the documentation:

- Keep content clear, concise, and technically accurate
- Follow the existing file structure and naming conventions
- Include code examples where appropriate
- Test all links and code samples

## Reporting Issues

Please check for duplicates before
[opening an issue](https://github.com/Roy3838/Observer/issues). For bugs, include your platform,
your Observer version, and the steps to reproduce the problem.

## Submitting Changes

Anyone may open a pull request. For large changes, open an issue or ask on Discord first, so we can
agree on the approach before you spend time on it.

1. Test your changes on the platforms they affect
2. Push your changes to your fork
3. Open a pull request against the `dev` branch
4. Describe what changed, why, and how you tested it. Link related issues, and include a screenshot
   or recording for UI changes

## AI Contributions

If you are using any kind of AI assistance to contribute to Observer AI, it must be
disclosed in the pull request or issue. See [AI_POLICY.md](AI_POLICY.md) for the full policy,
including disclosure expectations and what we look for in AI-assisted contributions.

## License

By contributing, you agree that your contributions will be licensed under the GNU Affero General
Public License v3.0. See the [LICENSE](LICENSE) file for details.

## Security

Please do not report security issues in public issues or pull requests. Contact the maintainer
privately on [Discord](https://discord.com/invite/wnBb7ZQDUC) instead. Or use private reports on GH.

## Attribution

This document is adapted from the Model Context Protocol's
[CONTRIBUTING.md](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/CONTRIBUTING.md),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and has been modified for
Observer AI.
