# Versions and help

Fixes ship on the latest minor of the `ai-doc` core. The Streamlit demo has no version of its own. It ships with the same tag.

The current release is 1.0.0, tag `v1.0.0`. The 1.x line gets fixes. Older minors stay at the tag you already have.

| Bump | Meaning |
|------|---------|
| Major | Can break existing use of the core. |
| Minor | Adds behavior. Before 1.0.0, a minor bump can also break existing use. |
| Patch | A fix on the latest minor. |

The version in `pyproject.toml` and `ai_doc.__version__` is the core version. Pin the `vX.Y.Z` tag you run when you need a snapshot that will not move. Date-based deploy tags are no longer created.

## Ask for help

Open an issue:

<https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/issues/new/choose>

Include the core version (the `vX.Y.Z` tag, or `ai_doc.__version__`), what you expected, what happened, and the steps. Use a sample or non-confidential PDF. Leave secrets out of the issue.

To report a vulnerability, email the address in [Report a vulnerability](SECURITY.md).
