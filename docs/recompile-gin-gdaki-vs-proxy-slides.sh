#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_file="$script_dir/gin-gdaki-vs-proxy-slides.tex"
output_file="$script_dir/gin-gdaki-vs-proxy-slides.pdf"
build_dir=$(mktemp -d /tmp/gin-gdaki-vs-proxy-slides-XXXXXX)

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

cp "$build_dir/gin-gdaki-vs-proxy-slides.pdf" "$output_file"
printf 'Recompiled %s\n' "$output_file"
