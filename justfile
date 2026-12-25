# Standalone `bp-engine` tooling. Run `just --list` for the public surface.

set shell := ["bash", "-uc"]
set positional-arguments

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @command -v cargo >/dev/null || (echo "missing cargo" >&2; exit 1)
    @command -v rustc >/dev/null || (echo "missing rustc" >&2; exit 1)
    @rustc --version
    @cargo --version
    @command -v cargo-nextest >/dev/null 2>&1 || echo "note: cargo-nextest not installed (falling back to cargo test)"
    @command -v cargo-llvm-cov >/dev/null 2>&1 || echo "note: cargo-llvm-cov not installed"

# Run the crate test suite (`--all-features` by default, or `just test tiers`).
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "${1:-}" == "tiers" ]]; then
        shift
        for tier in v4 v3 v2 v1 scalar; do
            echo "── SIMD_BACKEND=${tier}"
            if command -v cargo-nextest >/dev/null 2>&1; then
                SIMD_BACKEND="${tier}" cargo nextest run --all-features "$@"
            else
                SIMD_BACKEND="${tier}" cargo test --all-features "$@"
            fi
        done
        cargo test --doc --all-features
    elif command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --all-features "$@"
        cargo test --doc --all-features
    else
        cargo test --all-features "$@"
    fi

# Run the PR validation gate (`all`), or one check (lint, doc, features, coverage, cross, examples, package, publish-dry).
validate CHECK="all":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate doc
            just validate features
            just validate examples
            just validate coverage
            echo "bp-engine: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --no-default-features -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --features continuous -- -D warnings
            cargo clippy --all-targets --features parallel -- -D warnings
            cargo clippy --all-targets --features simd512 -- -D warnings
            cargo clippy --all-targets --all-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --no-default-features --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        features)
            if command -v cargo-nextest >/dev/null 2>&1; then
                for flags in "--no-default-features" "--no-default-features --features std" "" "--features continuous" "--features parallel" "--features simd512" "--all-features"; do
                    # shellcheck disable=SC2086
                    cargo nextest run $flags
                    # shellcheck disable=SC2086
                    cargo test --doc $flags
                done
            else
                cargo test --no-default-features
                cargo test --no-default-features --features std
                cargo test
                cargo test --features continuous
                cargo test --features parallel
                cargo test --features simd512
                cargo test --all-features
            fi
            ;;
        examples)
            cargo run --example consumer_fit --all-features
            cargo check --example consumer_fit --no-default-features
            ;;
        coverage)
            export CARGO_PROFILE_TEST_OPT_LEVEL=0
            cargo llvm-cov clean --workspace
            if grep -qw avx512vl /proc/cpuinfo 2>/dev/null; then
                cov_features="--all-features"
                cov_tiers=(scalar v4)
            else
                cov_features="--no-default-features --features std,simd,continuous,parallel,internals"
                cov_tiers=(scalar v3)
            fi
            if command -v cargo-nextest >/dev/null 2>&1; then
                for tier in "${cov_tiers[@]}"; do
                    # shellcheck disable=SC2086
                    SIMD_BACKEND="$tier" cargo llvm-cov nextest $cov_features --no-report
                done
            else
                for tier in "${cov_tiers[@]}"; do
                    # shellcheck disable=SC2086
                    SIMD_BACKEND="$tier" cargo llvm-cov test $cov_features --no-report
                done
            fi
            cargo llvm-cov report --summary-only --fail-under-lines 95
            ;;
        cross)
            cargo build --lib --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --lib --target aarch64-unknown-linux-gnu --all-features
            cargo build --lib --target wasm32-wasip1 --no-default-features
            RUSTFLAGS="-C target-feature=+simd128" cargo build --lib --target wasm32-wasip1 --no-default-features --features std,simd
            ;;
        package)
            cargo package --locked
            ;;
        publish-dry)
            cargo publish --locked --dry-run
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            exit 2
            ;;
    esac

# Run public criterion benchmarks (`--all-features` by default).
bench *ARGS:
    cargo bench --all-features "$@"
