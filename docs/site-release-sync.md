# Keeping nitid.io in step with releases

When a nitid release is published, <https://nitid.io/llms.txt> and <https://nitid.io/llms-full.txt> update their version, release date and release history by themselves. These two files are the summary of nitid written for AI assistants (format: <https://llmstxt.org/>). The website lives in its own private repository, Nitidio/nitid-site, which explains the files in `docs/llms-txt.md`.

## How it works

Think of a doorbell between two houses. This repository rings it, and the website answers by checking which release is the latest.

1. `release.yml` publishes to PyPI and creates the GitHub Release.
2. Its last job, `notify-site`, calls [`notify-site.yml`](https://github.com/Nitidio/nitid/blob/main/.github/workflows/notify-site.yml). That workflow sends a `repository_dispatch` event named `nitid-release` to Nitidio/nitid-site.
3. The site's deploy workflow reads the GitHub Releases API, fills the templates and uploads them to the server. It skips drafts and pre-releases.

Why `release.yml` calls the notifier directly instead of relying on `on: release`: the release is created with `GITHUB_TOKEN`, and GitHub does not start workflow runs for events caused by that token ([GitHub Docs](https://docs.github.com/en/actions/concepts/security/github_token)). `notify-site.yml` also listens to `release: published` for releases made by hand in the GitHub UI. It can also be run by hand from Actions > "Notify nitid.io". The site redeploys every day as well, in case a dispatch is lost.

## Setup (done 2026-12-09)

- The repository secret `SITE_DISPATCH_TOKEN` holds a fine-grained personal access token. It is limited to Nitidio/nitid-site with **Contents: read and write**. GitHub documents that classic tokens need the `repo` scope for this endpoint; the fine-grained permission named here is the usual one for this endpoint and is confirmed by the first successful run of "Notify nitid.io".
- When the token expires, the `notify-site` job fails. The PyPI upload and the GitHub Release have already happened by then. Create a new token, update the secret and run "Notify nitid.io" by hand.

## After a release (human step)

Benchmarks, FAQ and version-specific notes in the llms files are not automated. Review them in Nitidio/nitid-site (`llms/*.tmpl`) and update `llms/meta.json`. Until then the file honestly says "valid for nitid <previous version>".
