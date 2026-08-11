#!/usr/bin/env bash

# Keep the familiar experiments/<name>/outputs paths while storing their
# contents on a larger filesystem such as Euler scratch.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REQUESTED_ROOT="${1:?usage: setup_output_root.sh /absolute/output/root}"
mkdir -p "$REQUESTED_ROOT"
OUTPUT_ROOT="$(cd "$REQUESTED_ROOT" && pwd -P)"

for experiment in "$REPO_ROOT"/experiments/[0-9][0-9]_*; do
  name="$(basename "$experiment")"
  repository_output="$experiment/outputs"
  external_output="$OUTPUT_ROOT/$name"

  if [[ -L "$repository_output" ]]; then
    current_target="$(readlink "$repository_output")"
    if [[ "$current_target" != "$external_output" ]]; then
      echo "Refusing to replace $repository_output; it points to $current_target" >&2
      exit 1
    fi
    mkdir -p "$external_output"
    continue
  fi

  if [[ -e "$repository_output" ]]; then
    if [[ ! -d "$repository_output" ]]; then
      echo "Expected a directory at $repository_output" >&2
      exit 1
    fi
    if [[ -e "$external_output" ]]; then
      if [[ ! -d "$external_output" ]]; then
        echo "Expected a directory at $external_output" >&2
        exit 1
      fi
      if [[ -n "$(find "$external_output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Refusing to merge two output directories:" >&2
        echo "  $repository_output" >&2
        echo "  $external_output" >&2
        exit 1
      fi
      rmdir "$external_output"
    fi
    printf 'Moving %s to %s\n' "$repository_output" "$external_output"
    mv "$repository_output" "$external_output"
  else
    mkdir -p "$external_output"
  fi

  ln -s "$external_output" "$repository_output"
done

printf 'Experiment outputs are stored under %s\n' "$OUTPUT_ROOT"
