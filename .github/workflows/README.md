# GitHub Actions Workflows

HAL uses the three-tier CI model from
[CICD Pipelines](https://au-zone.atlassian.net/wiki/spaces/EAM/pages/2750906369/CICD+Pipelines).
Reusable jobs live in [EdgeFirstAI/.github](https://github.com/EdgeFirstAI/.github)
and are pinned by commit SHA in `uses:`.

## Tiers

| Tier | When | What |
|------|------|------|
| **Quick** | every non-draft PR push, and push to `main` | fmt (hard gate), clippy, nextest, ruff, dependency license — one Linux job, ~20 min budget |
| **Full** | reviewer adds `ci:full` (sticky on later pushes), `workflow_dispatch`, or merge queue | host matrix, HAL extras (iOS/Android/software-GL/C-API/Python), coverage, scancode, Sonar |
| **Hardware** | `ci:hardware` (or `ci:full`) on a same-repo PR | on-target tests on imx8mp-evk, imx95-evk, rpi5, orin-nano and iq9075-evk; their coverage reaches Sonar with `ci:full` |
| **Nightly** | 03:17 UTC if `main` moved since the last nightly that reached a verdict | Full + differential + Sonar `main` baseline |
| **Advisories** | 03:17 UTC, every night, gated or not | `cargo audit`. Ungated on purpose: the RustSec database moves whether the code does or not |
| **Mutation** | 04:47 UTC, every night | one rotating slice of the mutant corpus on four legs (Linux x86_64/arm64, macOS, Windows), fanned across free runners; red on any legitimate survivor |
| **Release build** | push to `release/X.Y.Z` | wheels, C-API, SBOM, provenance — built and uploaded, nothing published |
| **Publish** | `vX.Y.Z` tag from `tag-release.yml` | PyPI, crates.io, GitHub Release, from the artifacts the release build produced |

Draft PRs run nothing. Open as draft, mark ready when you want Quick.

Add **`ci:full`** before approving when the PR touches the build system, `unsafe`, FFI/C-API, GL/G2D/DMA, platform `cfg`, dependencies, or public API. Skip it for docs and comment-only changes. Release PRs (`release/X.Y.Z` → `main`) must carry `ci:full`.

`ci-gate` is the only required status check (org `protect-main-ci` ruleset). Docs-only PRs skip Quick/Full; the gate still passes. hal is in the org `protect-main` / `protect-main-ci` / `protect-release-tags` rulesets.

## Workflows

| File | Role |
|------|------|
| `ci.yml` | Gate + Quick + Full callers |
| `hal-full.yml` | HAL-only Full lanes (`workflow_call`) |
| `nightly.yml` | Change-gated nightly. Also calls the ungated shared `advisories.yml` |
| `mutants.yml` | Mutation testing. Own schedule, sharded across parallel free runners, gates nothing else |
| `differential.yml` | static vs. dynamic backend comparison; nightly and manual only |
| `release.yml` | Release **build**, on push to `release/X.Y.Z`. Wheels, C-API archives, SBOM, provenance. Publishes nothing. |
| `tag-release.yml` | Shared caller: merged `release/X.Y.Z` → annotated `vX.Y.Z`, and only if `release.yml` is green for the release-branch head being merged (`require-build`). |
| `publish.yml` | Release **deploy**, on a `vX.Y.Z` tag. Resolves the `release.yml` run, binds it by tree SHA, and publishes to PyPI, crates.io and GitHub Releases. Compiles nothing. Filename and `pypi` environment stay here — PyPI Trusted Publishing cannot use a reusable workflow in another repo. |
| `sbom.yml` | Caller of the shared full scancode SBOM. `release.yml` runs it; `publish.yml` attaches its artifact. |
| `sonar.yml` | Coverage upload, called by both `ci.yml` (PR decoration) and `nightly.yml` (`main` baseline) |
| `hardware-test.yml` | `workflow_dispatch` only. HAL's whole on-target suite plus the C-API gates on the boards named, one job per board entry; see [On-demand hardware runs](#on-demand-hardware-runs) |
| `hardware-bench.yml` | `workflow_dispatch` only. Every benchmark case on the boards named, summarised across boards |

**A tag deploys; it never builds.** A build failure shows as a red release PR, before any tag exists. Rehearse `publish.yml` with its `workflow_dispatch` before the first tag after any change to it — it verifies everything and publishes nothing.

Mutation testing lives in its own workflow rather than the nightly. The corpus is ~6,900 mutants and roughly 39 hours of work, so it cannot finish in one sitting; the workflow tests a rotating window of shards each night across parallel free runners, sweeping the corpus and rolling over. Parallelism is a matrix of runners, not cargo-mutants' `--jobs`, which is incompatible with `--in-place` because each parallel job needs its own tree and target directory.

The sweep has four legs, because a mutant in code a target does not compile passes there by construction: `ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-latest` and `windows-latest`. `edgefirst-tensor` (16 shards, 2 a night) runs on all four; decoder + tracker + kernels (48 shards, 6 a night) have no `target_os` code and run on the Linux legs only. The plan job emits one `include` matrix of `{corpus, shard, total, runner, packages, timeout}`, and every leg runs the same shard indices of a corpus on the same night, so the roll-up can merge legs by mutant name. `timeout-minutes` is per runner (120 x86_64, 180 arm64, 150 macOS, 240 Windows); the macOS and Windows values are starting points to tune from measured shard wall times. The Linux legs open the runner's DMA heap first (`sudo chmod a+rw /dev/dma_heap/system`) and record it as `open`, `denied` or `absent` in the leg's report. Each test binary checks the heap itself, so where the heap allocates the DMA tests run and fail where they cannot, and a lost heap fails the baseline instead of turning DMA-only mutants into silent survivors. The Windows leg pins the D3D11 WARP adapter.

The roll-up (`.github/scripts/mutants_summary.py`, tested by `tests/test_mutants_summary.py`) classifies each mutant per leg as unbuilt when the build left the crate `Fresh` or the mutated line is cfg'd out for that leg's target and features, then merges: caught anywhere wins, built nowhere is listed but never counted, otherwise it survived if every leg that built it missed it. It **fails** on any such survivor, and when a leg leaves unbuilt a file its target compiles (a broken leg). Equivalent mutants are marked with `#[cfg_attr(test, mutants::skip)]` or listed in `.cargo/mutants.toml` `exclude_re`; see [TESTING.md § Mutation Testing](../../TESTING.md#mutation-testing).

Never tag by hand. Do not introduce `-xlarge` / `-8core` labels unless a Full lane measured over 20 minutes on a standard runner; record that exception.

## Test runs

Every lane runs each test once, in parallel: nextest at its default thread count, with no `-j 1`. When the Full tier runs, Quick builds the tests without running them, since Full runs the same suite on x86_64 Linux under coverage. A test that fails in parallel is fixed, not serialized; see [TESTING.md § Parallel Execution](../../TESTING.md#parallel-execution).

- **macOS** (`hal-full.yml`) runs `scripts/test-macos.sh --profile ci` with `COVERAGE=1`. The script builds the instrumented test binaries once, signs every one with `entitlements.plist` so they can load ANGLE, runs nextest over that build without rebuilding, and writes the LCOV report. The `ci` profile does not stop at the first failure, so the report covers the whole run.
- **Windows** (`hal-full.yml`) runs the whole workspace once under coverage and the `ci` profile, with ANGLE on the D3D11 WARP adapter.
- **Linux x86_64** runs the workspace once, in the shared `rust-full` linux lane under coverage, except `edgefirst-image`: the `ci` nextest profile leaves that crate out on x86_64 Linux, and the software-GL lane (`hal-full.yml`) runs all of it on Mesa llvmpipe under coverage. The Linux extras lane runs the Python suite, the doctests and the C-API leaves, not the Rust workspace suite. The Linux extras and software-GL lanes open the runner's DMA heap first (`sudo chmod a+rw /dev/dma_heap/system`), and the `linux-dma-layouts` lane runs `make test-no-dma` and `make test-dma-layouts`, which rebuild `/dev/dma_heap` as missing, closed, broken and CMA-only layouts in a user namespace, so every heap layout the library falls back across runs on each Full pass.
- **Linux aarch64** runs the whole workspace once, in the shared linux-arm lane under coverage.
- **GPU**: the shared `gpu` lane is off (`ci.yml` passes no `gpu-args`). If it is turned on, it runs `--profile ci` on x86_64 Linux and so inherits the filter that leaves out `edgefirst-image`.
- **Mutation** runs each mutant's tests at libtest's default thread count.
- **Boards** in the Full tier run each `board-binaries` entry as one process with one test thread; the shared `board-run` action in `EdgeFirstAI/.github` sets that. The on-demand `hardware-test.yml` runs `scripts/on-target-run.sh`, which runs each binary at libtest's default thread count (`HAL_ONTARGET_TEST_THREADS` sets another).

Benchmarks are not part of any tier. `ci.yml` only type-checks them, and `hardware-bench.yml` runs them one case at a time, on demand.

## Shared pin

Callers pin one commit of `EdgeFirstAI/.github`. The SHA appears only in `uses:` lines, which is what Dependabot bumps; neither the file headers nor this document repeat it, so a bump cannot leave a stale second copy behind. The shared workflows find their own composite actions through `job.workflow_repository` / `job.workflow_sha`, so there is no second value to keep in sync there either.

The license policy lives in `EdgeFirstAI/.github` and is the only copy. `make sbom` fetches it at the pinned commit (`.github/scripts/fetch-ci-scripts.sh`), so local runs and CI enforce the same policy.

## Runners

What each tier optimises for differs, so the runner class differs with it.

| Tier | Optimise for | Runners |
|------|--------------|---------|
| **Quick** | cost **and** speed | free standard (`ubuntu-24.04`). Never bills — this is the per-push path |
| **Full** | speed, cost accepted | `ubuntu-24.04-xlarge` / `-arm-xlarge`, `macos-latest-xlarge` |
| **Nightly** | speed, cost accepted | same as Full, including the differential |
| **Advisories** | cost, absolutely | free standard, hard-coded. It runs every night, so it must never land on a billed class |
| **Mutation** | cost, absolutely | free standard. Nothing waits on it, so speed buys nothing worth billing for |
| **Release** | speed, cost accepted | xlarge build matrices; publish/verify stay standard (registry I/O, not CPU) |

Full and Release run once per PR or per tag, so spend follows review cadence, not typing. macOS stays billed because there is no free equivalent.

**Windows stays on `windows-latest`.** The organisation has no Windows larger runner provisioned (`orgs/EdgeFirstAI/actions/hosted-runners` lists Linux images only), so `windows-latest-8-cores` would queue until the job timed out. Provisioning one is the remaining lever on hal's wall-clock floor.

The on-target lane runs one job per board identity: `imx8mp-evk` (Vivante, G2D), `imx95-evk` (Mali, G2D), `rpi5` (V3D), `orin-nano` (Tegra, Ubuntu 22.04), `iq9075-evk` (Adreno), `sl1680-luna` (PowerVR, Common Torizon OS), `rk3588-cm3588` (Mali, Debian) and `mt8390-tungsten` (Mali, MediaTek RITY). An identity runs on that board every time, where a bare family label such as `imx8mp` can land on a carrier without the vendor BSP the tests expect. `rpi5` is the family label, which is the whole board: the Hailo-8L on the fleet's Pi carries the equipment label `rpi5-hailo8l`, and HAL does not use the NPU. orin-nano's glibc is 2.35, so Full and Nightly pass `archive-glibc: "2.35"` and the archive is linked against that floor. Each test binary checks its board when it starts, and `hardware-test.yml` sets `HAL_TEST_REQUIRE_DMA` per board from its `BOARD_DMA` table and `HAL_TEST_REQUIRE_GL` from its `require-gpu` input. Do not put a Quick lane on a billed runner; the org runner audit exists to catch exactly that.

## On-demand hardware runs

`hardware-test.yml` and `hardware-bench.yml` run on the boards you name, when you run them. Neither is part of any tier or gate.

- **Boards are runner labels.** Each comma-separated entry is one job; `+` joins labels one runner must all carry, so `imx95-frdm+ara240` selects an FRDM board fitted with an Ara240. The default, `imx8mp-evk, imx95-evk, rpi5, orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588, mt8390-tungsten`, is one board per SoC for general HAL work: the EVK where the family has other carriers, because FRDM boards are kept for Ara240 work and vendor carriers (Phytec, Ezurio, Verdin) for vendor tests. Which physical boards carry which labels is on the Confluence page "Self-Hosted Runner Fleet Inventory"; the label convention is `EdgeFirstAI/.github`'s `runner-groups.md`.
- **Unavailable boards are reported, not queued.** The plan job uses the shared `resolve-boards` action. With the `FLEET_RUNNERS_TOKEN` organisation secret (a token with read access to organisation self-hosted runners) it drops entries no online runner carries and lists them in the summary, instead of scheduling a job that waits 24 hours and then fails. Without the secret every entry is scheduled and the plan warns.
- **Crashes leave a trace.** A test binary killed by a signal gets `<binary>.crash.txt` in the results: the signal, plus a backtrace from `coredumpctl` or from a core file and gdb when the board has them. `diagnostics.txt` records which the board has. The `gdb` input runs every test binary under gdb instead, which logs each thread's backtrace when one crashes.
- **One bundle, built once.** A free hosted runner cross-builds an aarch64 bundle at the glibc 2.35 floor with `scripts/on-target-bundle.sh`; each board unpacks it and runs its board-side script (`scripts/on-target-run.sh` or `scripts/on-target-bench.sh`), the same bundle and scripts `scripts/on-target-test.sh` uses over ssh.
- **The summary names the runner.** Each board entry's row records which runner ran it. A board that failed or produced no result makes the run red; an unavailable one does not, and a run that scheduled no board at all is red. The roll-up is `.github/scripts/fleet_summary.py`, tested by `tests/test_fleet_summary.py`.
