#!/bin/sh
# Confirm vendor/demo-kit still matches the sums committed with VERSION.
# CI runs this from the repo root. It fails if a file in this folder
# changed and SHA256SUMS was not refreshed.
set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
