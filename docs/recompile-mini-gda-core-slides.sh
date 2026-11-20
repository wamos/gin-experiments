#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_file="$script_dir/mini-gda-core-slides.tex"
output_file="$script_dir/mini-gda-core-slides.pdf"
build_dir=$(mktemp -d /tmp/mini-gda-core-slides-XXXXXX)

cleanup() {
  rm -rf -- "$build_dir"
}
trap cleanup EXIT

# Twice, so TikZ and pgfplots positions settle.
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory="$build_dir" \
  "$source_file"

pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory="$build_dir" \
  "$source_file"

cp "$build_dir/mini-gda-core-slides.pdf" "$output_file"
printf 'Recompiled %s\n' "$output_file"
