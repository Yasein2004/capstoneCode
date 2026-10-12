#!/usr/bin/env bash
set -euo pipefail

# Reproducible build manifest. package-lock.json supplies the transitive Node
# dependency lock; the checks below reject unapproved top-level tool versions.
readonly EXPECTED_MERMAID_VERSION="11.16.0"
readonly EXPECTED_TECTONIC_VERSION="0.16.9"
readonly BASELINE_COMMIT="753725183a125907c004071774b896ff397cd8a1"
readonly OUTPUT_NAME="fruit_gym_cleanrl_student_guide.pdf"

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
readonly FIGURE_DIR="$SCRIPT_DIR/figures"
readonly GENERATED_DIR="$FIGURE_DIR/generated"
readonly TMP_ROOT="$REPO_ROOT/tmp/pdfs/student_rl_guide"
readonly PDF_OUTPUT_DIR="$REPO_ROOT/output/pdf"
readonly TEX_SOURCE="$SCRIPT_DIR/student_rl_guide.tex"

usage() {
  cat <<'EOF'
Usage: ./build.sh [all|figures|pdf|manifest]

  all       Render Mermaid figures, compile twice, and verify reproducibility.
  figures   Render only the six vector Mermaid PDF figures.
  pdf       Compile only; existing generated figures must be present.
  manifest  Print the pinned build inputs without changing files.

Set PUPPETEER_EXECUTABLE_PATH to the Chrome/Chromium executable when automatic
detection is unsuitable. Set SOURCE_DATE_EPOCH to override the baseline commit
timestamp used for deterministic PDF metadata.
EOF
}

manifest() {
  printf '%s\n' \
    "Fruit Gym source commit: $BASELINE_COMMIT" \
    "Mermaid CLI: $EXPECTED_MERMAID_VERSION" \
    "Tectonic: $EXPECTED_TECTONIC_VERSION" \
    "Bibliography style: IEEEtran" \
    "LaTeX source: docs/student_rl_guide/student_rl_guide.tex" \
    "PDF output: output/pdf/$OUTPUT_NAME"
}

fail() {
  printf 'build error: %s\n' "$*" >&2
  exit 1
}

detect_browser() {
  local candidate=""

  if [[ -n "${PUPPETEER_EXECUTABLE_PATH:-}" ]]; then
    [[ -x "$PUPPETEER_EXECUTABLE_PATH" ]] || \
      fail "PUPPETEER_EXECUTABLE_PATH is not executable: $PUPPETEER_EXECUTABLE_PATH"
    return
  fi

  for candidate in \
    "$(command -v google-chrome 2>/dev/null || true)" \
    "$(command -v chromium 2>/dev/null || true)" \
    "$(command -v chromium-browser 2>/dev/null || true)" \
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    "/Applications/Chromium.app/Contents/MacOS/Chromium"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      PUPPETEER_EXECUTABLE_PATH="$candidate"
      export PUPPETEER_EXECUTABLE_PATH
      return
    fi
  done

  fail "no Chrome/Chromium executable found; set PUPPETEER_EXECUTABLE_PATH"
}

prepare_mermaid() {
  command -v npm >/dev/null 2>&1 || fail "npm is required to install the locked Mermaid CLI"

  if [[ ! -x "$SCRIPT_DIR/node_modules/.bin/mmdc" ]]; then
    (
      cd "$SCRIPT_DIR"
      PUPPETEER_SKIP_DOWNLOAD=true npm ci --ignore-scripts --no-audit --no-fund
    )
  fi

  local actual_version
  actual_version="$("$SCRIPT_DIR/node_modules/.bin/mmdc" --version)"
  [[ "$actual_version" == "$EXPECTED_MERMAID_VERSION" ]] || \
    fail "Mermaid CLI $EXPECTED_MERMAID_VERSION required; found $actual_version"
}

render_figures() {
  detect_browser
  prepare_mermaid
  mkdir -p "$GENERATED_DIR"

  local basename source output
  local -a basenames=(
    simulator_architecture
    reset_pipeline
    transition_lifecycle
    multimodal_encoder
    ppo_workflow
    sac_workflow
  )

  for basename in "${basenames[@]}"; do
    source="$FIGURE_DIR/$basename.mmd"
    output="$GENERATED_DIR/$basename.pdf"
    [[ -f "$source" ]] || fail "missing Mermaid source: $source"
    "$SCRIPT_DIR/node_modules/.bin/mmdc" \
      --input "$source" \
      --output "$output" \
      --theme neutral \
      --backgroundColor white \
      --pdfFit
    [[ -s "$output" ]] || fail "Mermaid did not create: $output"
  done
}

compile_once() {
  local build_dir="$1"
  mkdir -p "$build_dir"
  (
    cd "$SCRIPT_DIR"
    tectonic -X --color never compile \
      --only-cached \
      -Z deterministic-mode \
      --keep-intermediates \
      --keep-logs \
      --reruns 2 \
      --outdir "$build_dir" \
      "$TEX_SOURCE"
  )
  [[ -s "$build_dir/student_rl_guide.pdf" ]] || \
    fail "Tectonic did not create student_rl_guide.pdf"
}

compile_pdf() {
  command -v tectonic >/dev/null 2>&1 || fail "Tectonic is required"

  local actual_tectonic
  actual_tectonic="$(tectonic --version | awk '{print $NF}')"
  [[ "$actual_tectonic" == "$EXPECTED_TECTONIC_VERSION" ]] || \
    fail "Tectonic $EXPECTED_TECTONIC_VERSION required; found $actual_tectonic"
  [[ -f "$TEX_SOURCE" ]] || fail "missing LaTeX source: $TEX_SOURCE"
  grep -Fq '\bibliographystyle{IEEEtran}' "$TEX_SOURCE" || \
    fail "student_rl_guide.tex must select IEEEtran bibliography style"

  local basename
  for basename in \
    simulator_architecture reset_pipeline transition_lifecycle \
    multimodal_encoder ppo_workflow sac_workflow; do
    [[ -s "$GENERATED_DIR/$basename.pdf" ]] || \
      fail "missing generated figure: $GENERATED_DIR/$basename.pdf"
  done

  export TZ=UTC
  export LC_ALL=C
  export LANG=C
  SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$REPO_ROOT" show -s --format=%ct "$BASELINE_COMMIT")}" 
  export SOURCE_DATE_EPOCH

  local first_dir="$TMP_ROOT/first"
  local second_dir="$TMP_ROOT/second"
  compile_once "$first_dir"
  compile_once "$second_dir"

  local first_hash second_hash
  first_hash="$(shasum -a 256 "$first_dir/student_rl_guide.pdf" | awk '{print $1}')"
  second_hash="$(shasum -a 256 "$second_dir/student_rl_guide.pdf" | awk '{print $1}')"
  [[ "$first_hash" == "$second_hash" ]] || \
    fail "repeated Tectonic builds differ: $first_hash != $second_hash"

  mkdir -p "$PDF_OUTPUT_DIR"
  cp "$first_dir/student_rl_guide.pdf" "$PDF_OUTPUT_DIR/$OUTPUT_NAME"
  printf 'PDF SHA-256: %s\n' "$first_hash"
}

main() {
  local mode="${1:-all}"
  [[ $# -le 1 ]] || { usage >&2; exit 2; }

  case "$mode" in
    all)
      render_figures
      compile_pdf
      ;;
    figures)
      render_figures
      ;;
    pdf)
      compile_pdf
      ;;
    manifest)
      manifest
      ;;
    -h|--help|help)
      usage
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
