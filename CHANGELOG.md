# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Crate scaffold: manifest, lint posture (kernel-owner: `warn(unsafe_code)`,
  `deny(unsafe_op_in_unsafe_fn)`), the scope-boundary identity, and the
  hand-rolled `DecodeError` model.
- Dependency wiring: `sgraph` (Tanner-graph topology) and `simdispatch` (SIMD
  backend selection), both pinned by revision; `rayon` optional and off.
