# Contributing to EdgeFirst HAL

Thanks for your interest in contributing. The EdgeFirst Hardware Abstraction Layer (HAL) is part of the EdgeFirst Perception stack. It gives edge AI and computer vision pipelines a hardware-accelerated image, tensor, and post-processing layer that runs the same way on embedded Linux, macOS, Android, and iOS.

## Code of Conduct

Please read our [Code of Conduct](CODE_OF_CONDUCT.md) before contributing.

## Ways to Contribute

- **Code**: Features, bug fixes, performance improvements
- **Documentation**: Improvements, examples, tutorials
- **Testing**: Bug reports, test coverage, hardware platform validation
- **Community**: Answer questions, write blog posts, speak at meetups

## Before You Start

1. Check existing [issues](https://github.com/EdgeFirstAI/hal/issues) and [pull requests](https://github.com/EdgeFirstAI/hal/pulls)
2. For significant changes, open an issue for discussion first
3. Review our [roadmap](https://github.com/EdgeFirstAI/hal/issues) to understand project direction

## Development Setup

### Prerequisites

**System Requirements:**
- Rust stable. The workspace declares MSRV `1.94.0` (`rust-toolchain.toml` and `rust-version` in `Cargo.toml`). CI uses the same pin.
- Python 3.8 or later (for Python bindings)
- Linux, macOS, Windows, Android, or iOS. Linux is the reference host and runs every gate. macOS and Windows both run the Rust suite with the GPU backend on ANGLE — over Metal and over Direct3D 11 respectively — and Windows covers the D3D11 tier on the WARP software adapter, so a box with no GPU still exercises it. What no desktop host covers: CUDA (needs a CUDA-capable adapter) and the i.MX G2D / dma-heap paths (need the boards). See [TESTING.md § Windows Setup](TESTING.md#windows-setup).
- Optional: NXP i.MX platform for G2D hardware acceleration testing

**Development Tools:**
- `cargo` - Rust package manager
- `rustfmt` - Code formatter (installed with Rust)
- `clippy` - Linting tool (installed with Rust)
- `cargo-nextest` and `cargo-llvm-cov` - Test runner and coverage; the `make test-*` targets require both
- `maturin` - For building Python bindings
- `pytest` - For Python tests

#### Platform-specific notes (macOS / iOS / Windows / ANGLE)

The HAL's CPU path builds and tests on Linux, macOS, and Windows with no
extra setup. The **OpenGL (GPU) backend on Apple platforms and on Windows
needs ANGLE** (Google's GLES translator — to Metal on macOS/iOS, to
Direct3D 11 on Windows), which ships with none of them.

- ANGLE is an open-source Google project, and the EdgeFirst **pre-built,
  signed + notarized xcframeworks are published from the public
  repository** ([`EdgeFirstAI/angle-package`](https://github.com/EdgeFirstAI/angle-package)).
  Anyone can fetch them with `scripts/fetch-angle.sh` — no credentials or
  organization membership required. See
  [README.md § macOS GPU Acceleration](README.md#macos-gpu-acceleration).
- Prefer a package manager on **macOS**? Install ANGLE via the public
  Homebrew tap instead (`brew install startergo/angle/angle`, then re-sign
  the dylibs — see README). On **iOS** there is no Homebrew equivalent, so
  use `scripts/fetch-angle.sh` (or build the CPU-only path:
  `cargo build --target aarch64-apple-ios --no-default-features --features ndarray,tracing`).
- On **Windows** the same helper fetches the `angle-windows-x64-<tag>.zip`
  DLLs from that release (`bash scripts/fetch-angle.sh` from Git Bash; the
  `--windows` flag is implied on a Windows host). See
  [README.md § Windows GPU Acceleration](README.md#windows-gpu-acceleration)
  and [TESTING.md § Windows Setup](TESTING.md#windows-setup).
- Either way, you can contribute to the Linux/CPU paths without any ANGLE
  at all — just disable the `opengl` feature
  (`--no-default-features --features ndarray,tracing`).

### Clone and Build

```bash
# Clone the repository
git clone https://github.com/EdgeFirstAI/hal.git
cd hal

# Build all Rust crates. The PyO3 crates build as wheels instead (below).
cargo build --workspace --exclude 'edgefirst-python-*'

# Run tests
cargo test --workspace --exclude 'edgefirst-python-*'

# The C-API leaves (tensor-capi, image-capi, codec-capi, decoder-capi,
# tracker-capi, kernels-capi) are excluded from the workspace and untouched by the two
# commands above — each library resolves its own features and lockfile.
# Build and test them per crate, sharing the workspace's target directory.
# tensor-capi goes first; image/codec/decoder-capi link the library it builds
# and are built from their own directory, whose .cargo/config.toml selects the
# dynamic tensor backend (ARCHITECTURE.md, Tensor Backend Selection):
cargo build --manifest-path crates/tensor-capi/Cargo.toml --target-dir target
(cd crates/image-capi && cargo build --target-dir ../../target)
EF_REQUIRE_FRESH_ARTIFACTS=1 cargo test --manifest-path crates/tensor-capi/Cargo.toml \
  --target-dir target
# ...or `make capi-libs` / `make test-capi-modular` to cover all of them, as CI does.

# Build Python bindings (optional), from the crate directory so its
# .cargo/config.toml selects the dynamic tensor backend.
pip install maturin
(cd crates/python-tensor && maturin develop)

# Run Python tests (requires Python bindings)
python -m pytest tests/
```

**Tests run in parallel**, under nextest and under `cargo test`. A test that fails only in parallel is a bug to fix in the test or the code, not a reason to pass `-j 1` or `--test-threads=1`. [TESTING.md § Parallel Execution](TESTING.md#parallel-execution) has the details.

### Hardware Platform Testing

For testing on NXP i.MX platforms with G2D acceleration:
- Install the vendor G2D libraries. G2D is not a build feature — the HAL `dlopen`s
  `libg2d.so.2` at runtime and skips the backend when it is absent, so the same binary
  works on boards with and without it.
- Test both the accelerated and the fallback CPU paths. `EDGEFIRST_DISABLE_G2D=1`
  forces the fallback; `EDGEFIRST_FORCE_BACKEND=g2d` pins the accelerated path so a
  silent fallback fails the test instead of passing.

## Contribution Process

### 1. Fork and Clone

```bash
git clone https://github.com/YOUR_USERNAME/hal.git
cd hal
git remote add upstream https://github.com/EdgeFirstAI/hal.git
```

### 2. Create Feature Branch

Prefix the branch with its kind, then a short slug. Ticketed work carries the JIRA
key. Prefixes in active use:

- `feat/` or `feature/` — `feature/EDGEAI-1018-sahi-tiling`, `feat/crop-contract-gl-planar`
- `bugfix/` — `bugfix/EDGEAI-1353-egl-loader-ub-ios-resolution`
- `ci/`, `bench/` — infrastructure and measurement work
- `release/X.Y.Z` — release branches; merging one to `main` is what pushes the version tag

```bash
git checkout -b feature/your-feature-name
```

### 3. Make Changes

- Follow the code style guidelines (see below)
- Add tests for new functionality
- Update documentation in README.md and inline docs
- Ensure all tests pass locally

### 4. Test Your Changes

The Makefile is the local gate and matches what CI runs:

```bash
make format lint check   # required before every commit
make test                # Rust + Python + C API, with coverage
```

Or run the pieces directly:

```bash
# Rust tests
cargo test --workspace

# Linting, exactly as CI runs it (plain `cargo clippy` will let CI failures through)
cargo clippy --workspace --all-targets --features default,opencv -- -D warnings

# The excluded C-API leaves need their own clippy pass, per crate,
# with the workspace's target directory (see `make lint`):
cargo clippy --manifest-path crates/tensor-capi/Cargo.toml --all-targets \
  --target-dir target -- -D warnings

# Format code
cargo fmt --all

# Build and test Python bindings
maturin develop -m crates/python-tensor/Cargo.toml
python -m pytest tests/
```

### 5. Commit and Push

```bash
git add .
git commit -s -m "EDGEAI-123: Add tensor operation for matrix multiplication"
git push origin feature/your-feature-name
```

All commits must be DCO-signed (`git commit -s`).

**Commit Message Convention:**

For feature/bug work with a JIRA ticket, lead with the key:

```
EDGEAI-123: Add tensor operation for matrix multiplication
```

Otherwise use Conventional Commits, scoped to the crate where that helps:

```
feat(image): route all planar heap destinations through the two-pass GL plan
fix(ci): stop interpolating the PR branch name into tag-release.yml
test(image): per-architecture golden fixtures for cropped-convert
docs: reconcile the three batch memory representations
```

Release commits are their own shape: `Release v0.28.0`.

### 6. Submit Pull Request

1. Go to the [hal repository](https://github.com/EdgeFirstAI/hal)
2. Click "New Pull Request"
3. Select your fork and branch
4. In the description, cover:
   - What changed and why
   - Related issue or JIRA ticket numbers
   - Testing performed, including which hardware you ran on
   - A CHANGELOG.md entry under `[Unreleased]`
5. Wait for CI checks to pass
6. Address review feedback

## Code Style

### Rust Code

We follow standard Rust conventions:

- Use `rustfmt` for formatting (configuration in `rustfmt.toml`)
- Use `clippy` for linting
- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- Document all public APIs with doc comments (`///`)
- Use descriptive variable and function names
- Prefer composition over inheritance
- Use `Result<T, E>` for error handling

**Before committing:**
```bash
cargo fmt --all
cargo clippy --workspace --exclude 'edgefirst-python-*'
```

The excluded C-API leaves (`tensor-capi`, `image-capi`, `codec-capi`,
`decoder-capi`, `tracker-capi`, `kernels-capi`) need their own clippy pass, per crate, with
the workspace's target directory — see [Clone and Build](#clone-and-build)
above, or run `make lint-capi-modular` to cover all of them at once.

**The leaves also carry their own `[lints]`, `[profile.release]` and `[profile.profiling]` tables, hand-copied from the root `Cargo.toml`, and must be kept in sync by hand.** Being excluded from the workspace (see the root `Cargo.toml`'s `[workspace] exclude` comment) means they inherit *nothing* from it — not `[workspace.lints]`, not `[profile.release]` — because each is its own standalone one-crate workspace (`[workspace] resolver = "3"` at the bottom of each leaf's manifest stops cargo's upward search), and `lints.workspace = true` only works for an actual member of the workspace it names. Cargo has no mechanism to propagate either table across that boundary automatically. If you change `[workspace.lints.rust]` or either profile at the root, update every leaf's copy in the same commit, or they will silently drift: a leaf built with a stale profile ships an unstripped, non-LTO `.so` alongside a workspace built with LTO and stripping.

**`release` is for shipped artifacts only.** It links with fat LTO in a single codegen unit, which shrinks the C libraries by about a fifth and roughly doubles link time, so it runs only on `release/X.Y.Z` branches (`release.yml`) and in `make package`/`make wheel`. Every test, board archive and CI packaging smoke test uses `profiling`: the same optimisation level with thin LTO and line tables. Pass `--profile profiling` (or `PACKAGE_PROFILE=profiling` to `make package`) rather than `--release` when building to test.

**Prove performance on the release build.** Performance comes first and size second: fat LTO's smaller libraries are a welcome side effect, not the goal. Whole-program LTO changes which functions are inlined into their callers, so a loop that only vectorizes once inlined can run several times slower in a release build than in a `profiling` one, and a scalar loop inlined into a large caller can start spilling registers on every iteration, which in-order Cortex-A53/A55 cores cannot hide. Write hot loops so they vectorize on their own (fixed-width chunks such as `chunks_exact`, per-row slice fills, no per-element closures that need inlining to fold away), and measure any optimization with `cargo bench` or `scripts/on-target-bundle.sh bench`, both of which build with the release profile. On a board, compare against a thin-LTO build of the same commit (`CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`) when a change could depend on inlining.

### Python Code

For Python bindings:

- Follow PEP 8 style guide
- Use type hints where possible
- Document functions with docstrings
- Match Python naming conventions (snake_case)
- Use PyO3 best practices

### Documentation

- All public Rust APIs must have doc comments
- Include usage examples in doc comments
- Update README.md for user-facing changes
- Add inline comments for complex logic
- Keep documentation up-to-date with code changes

## Testing Requirements

### Test Coverage

- **Minimum coverage**: 70% for new code
- Unit tests for all new functions
- Integration tests for cross-crate functionality
- Python binding tests for exposed APIs

### Writing Tests

**Rust Tests:**
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature() {
        // Arrange
        let input = setup_test_data();
        
        // Act
        let result = function_under_test(input);
        
        // Assert
        assert_eq!(result, expected_value);
    }
}
```

**Python Tests:** the suite in `tests/` is pytest, not `unittest`:

```python
import pytest
from edgefirst.tensor import Tensor, TensorMemory, PixelFormat


@pytest.mark.parametrize("mem", [TensorMemory.MEM, TensorMemory.SHM])
def test_image_tensor_honours_requested_memory(mem):
    tensor = Tensor.image(640, 480, PixelFormat.Rgb, mem, access="readwrite")
    assert tensor.memory == mem
```

### Running Tests

```bash
# All Rust tests
cargo test --workspace

# Specific crate
cargo test -p edgefirst-image

# Specific test
cargo test test_name

# Python tests (requires maturin develop first)
python -m pytest tests/ -v

# With coverage — what `make test-rust` runs
cargo install cargo-llvm-cov --locked
cargo llvm-cov nextest --workspace --exclude edgefirst-python-tensor \
  --exclude edgefirst-python-codec --exclude edgefirst-python-image \
  --exclude edgefirst-python-decoder --exclude edgefirst-python-tracker --exclude edgefirst-python-kernels \
  --lcov --output-path target/rust-coverage.lcov

# With coverage (Python, after building with instrumentation)
pip install slipcover
python -m slipcover -m pytest tests/
```

The Python crate is excluded from workspace Rust runs because it needs a live
Python interpreter. The C-API leaves are excluded from `cargo test
--workspace` too — see [Clone and Build](#clone-and-build) for the per-crate
invocation, or run `make test-capi-modular` to cover all of them at once, as CI
does. [TESTING.md](TESTING.md) covers cross-compilation, on-target
runs, and the hardware gating rules.

## CI/CD Workflows

Workflows are in `.github/workflows/`. HAL uses three tiers — see
[`.github/workflows/README.md`](.github/workflows/README.md).

- **Quick** (`ci.yml`): every non-draft PR. `cargo fmt --check` is a hard gate,
  plus clippy, nextest, `ruff check`, and the dependency license policy.
  Target under 20 minutes on `ubuntu-24.04`.
- **Full**: add the `ci:full` label (it sticks on later pushes). Host matrix, HAL extras (iOS, Android, software-GL, C-API, Python), the board lanes, coverage, scancode and SonarCloud. Use `ci:hardware` for the board lanes only (imx8mp-evk, imx95-evk, rpi5, orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588, mt8390-tungsten); it runs no SonarCloud scan, so add `ci:full` when you need the coverage report.
- **Nightly**: Full + differential + cargo hack/audit, only if `main` moved.
- **Release**: three workflows, and a tag that only deploys. Pushing to
  `release/X.Y.Z` runs `release.yml`, which builds every wheel and C-API
  archive and uploads them; merging that PR with `ci:full` runs
  `tag-release.yml`, which refuses to create the annotated tag unless that
  build is green for the release-branch head it is merging; the tag runs
  `publish.yml`, which
  ships the artifacts that already exist and builds nothing. Never tag by
  hand.

Open PRs as drafts until you want Quick. Fork PRs stay on hosted Quick only;
a maintainer must label to escalate (keeps fork code off the board).

## Benchmarking

For performance-critical changes:

```bash
# All workspace benchmarks
make bench

# One crate
cargo bench -p edgefirst-image
cargo bench -p edgefirst-decoder
cargo bench -p edgefirst-tensor

# One binary
cargo bench -p edgefirst-image --bench pipeline_benchmark
```

These use the workspace's own `edgefirst-bench` harness (`harness = false`), not
Criterion. [BENCHMARKS.md](BENCHMARKS.md) lists every binary and the per-platform
baselines to compare against.

## Documentation Guidelines

### Inline Documentation

Doc examples are compiled and run by the `doc-tests` CI job, so they have to work.
Use `# ` to hide setup lines and `no_run` when the example needs a file or a GPU that
CI does not have. This one is lifted from `ImageProcessor::new` in
`crates/image/src/lib.rs`:

````rust
/// Creates a new `ImageProcessor` instance, initializing available
/// hardware converters based on the system capabilities and environment
/// variables.
///
/// # Examples
/// ```rust,no_run
/// # use edgefirst_image::{ImageProcessor, Rotation, Flip, Crop, ImageProcessorTrait};
/// # use edgefirst_codec::{peek_info, ImageDecoder, ImageLoad};
/// # use edgefirst_tensor::{CpuAccess, PixelFormat, DType, Tensor, TensorMemory};
/// # fn main() -> Result<(), edgefirst_image::Error> {
/// let image = std::fs::read("zidane.jpg")?;
/// // The codec emits the source's native format (a colour JPEG decodes to
/// // NV12) and configures the destination tensor during the decode.
/// let info = peek_info(&image).expect("peek");
/// let mut src = Tensor::<u8>::image(info.width, info.height, info.format,
///                                    Some(TensorMemory::Mem), CpuAccess::ReadWrite)?;
/// let mut decoder = ImageDecoder::new();
/// src.load_image(&mut decoder, &image).expect("decode");
/// let mut converter = ImageProcessor::new()?;
/// let mut dst =
///     converter.create_image(640, 480, PixelFormat::Rgb, DType::U8, None, CpuAccess::ReadWrite)?;
/// converter.convert(&src.into(), &mut dst, None)?;
/// # Ok(())
/// # }
/// ```
pub fn new() -> Result<Self> {
````

For functions whose failure modes matter to the caller, add `# Arguments` and
`# Errors` sections naming the concrete error variants.

### README Updates

When adding new features:
- Update the Features section
- Add usage examples
- Update architecture diagrams if needed
- Add to the appropriate crate's documentation

## Hardware Platform Considerations

When contributing hardware-specific code:

- Test on actual hardware when possible
- Provide fallback implementations for non-accelerated platforms
- Document hardware requirements clearly
- Use feature flags for platform-specific code
- Consider power efficiency and performance trade-offs

### Known Issues and Workarounds

When the HAL works around a bug or a slow path in a driver, OS, library or hardware, or knowingly departs from a spec because implementations disagree with it, the workaround is tracked as a known issue. A path that works but is slow or inexact enough that a platform prefers not to use it counts too, and its issue records why. [`ISSUES.md`](ISSUES.md) lists them all. Something a platform clearly doesn't support, such as a DMA heap it lacks or a format a driver refuses, isn't a known issue: ordinary capability checks handle it.

- **Adding one:** open an issue with the **Known issue** form, which applies the `known-issue` label. Use one issue per root cause. On its own comment line directly above the check that detects the problem and above the code the workaround changes, add the tag `known-issue: https://github.com/EdgeFirstAI/hal/issues/<N>`. The tag is the whole comment, and the reasoning goes in the issue. Then add the issue's row to `ISSUES.md`.
- **Giving it a probe:** add an `#[ignore]`d `known_issue_*` test to the crate's `tests/known_issue_*.rs` that passes with the workaround on and shows the documented failure with it off, a switch at the workaround site (`edgefirst_tensor::known_issue::workaround_off(<N>)`) when no override turns it off already, and an entry in `known-issues/probes.json`. With the workaround off, the probe must reach the bug the way the library does in ordinary use: through the same public calls, inputs a camera, decoder or model produces, and the sizes and buffer layouts they come in. A scenario only a hostile caller would build is not a probe. A slow or inexact path gets a benchmark probe. See [TESTING.md § Known-issue audit](TESTING.md#known-issue-audit).
- **Skipping or relaxing a test because of one:** tag the test too, and make sure the library's default on that platform doesn't use the path the test skips.
- **Retiring one:** remove the workaround, its tags and its `ISSUES.md` row in the same PR, and close the issue from that PR. A vendor fix alone doesn't retire it while a supported platform still runs an affected version.

`make lint` runs `scripts/check-known-issues.sh --offline`, which warns when a tag is malformed or the tags and `ISSUES.md` disagree. In CI it also warns when a referenced issue is closed or isn't labelled `known-issue`. The warnings show on the PR and never fail the build, so fix them in the PR that caused them.

## Pull Request Review Process

### What to Expect

1. **Automated Checks**: CI will run tests, linting, and formatting checks
2. **Initial Review**: A maintainer will review within 5 business days
3. **Feedback**: Address comments and suggestions
4. **Approval**: Once approved, a maintainer will merge

### Review Criteria

- Code quality and style compliance
- Test coverage (minimum 70%)
- Documentation completeness
- No breaking changes (unless discussed)
- Performance considerations
- Security implications

## Getting Help

- **Questions**: Use [GitHub Discussions](https://github.com/EdgeFirstAI/hal/discussions)
- **Bug Reports**: Open an [issue](https://github.com/EdgeFirstAI/hal/issues)
- **Security**: Follow [SECURITY.md](SECURITY.md) — do not open a public issue

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0. No additional contributor agreement is required.

All contributed code must be:
- Your original work or properly attributed
- Compatible with Apache-2.0 license
- Free of proprietary dependencies (unless optional)

## Recognition

Contributors are recognized in the release notes, the CHANGELOG, and the GitHub
contributor graph.

Thanks for contributing to EdgeFirst HAL.
