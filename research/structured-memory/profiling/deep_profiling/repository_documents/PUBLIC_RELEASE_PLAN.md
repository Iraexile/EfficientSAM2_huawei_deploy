# EfficientSAM2 Huawei Deploy — Public Release Plan

## 1. Purpose and decision

This document defines the second-stage preparation for publishing a reviewed snapshot to the public repository:

- Repository: `Iraexile/EfficientSAM2_huawei_deploy`
- Public branch: `main`
- Release model: **sanitized, allowlist-based public snapshot**
- Local model: **complete research history and raw evidence remain local**

The public snapshot is not, and must never be described as, the original local Git history. It will contain reviewed source code, reports, derived evidence and documentation only. The original commits and tags remain authoritative local provenance records.

This review made no Git metadata changes and performed no commit, merge, push, reset, rebase or history rewrite. Existing experimental source files were not modified.

## 2. Immutable local provenance anchors

The following local objects must remain intact and must not be rewritten:

| Purpose | Local object | Required handling |
|---|---|---|
| CPU baseline | `5d3d33de0d157ca4587f99bfacf06735bb109afc` | Retain locally; record as a provenance identifier in public documentation only. |
| CPU baseline tag | `cpu-baseline-20261124` | Retain locally; do not push it to the Public repository because its reachable history includes raw files outside the public allowlist. |
| K01 strict GPU baseline | `1307c725674171579ef45dee0ff87b2fe2d2c18a` | Retain locally; verify before and after snapshot creation. |
| K01 strict GPU tag | `k01-strict-gpu-verified-20261124` | Retain locally; do not push it to the Public repository for the same reachability reason. |

Recording a SHA in a Markdown provenance table does not publish the corresponding Git object. This distinction is intentional: pushing either original tag would make all objects reachable from that tag candidates for public transfer.

## 3. Privacy review of historical files

### 3.1 Review method and limitations

The named files were read locally and classified without reproducing matching values. Checks covered network-address patterns, URLs, package/bundle identifiers, device-identifier labels, user paths, authentication terms, common credential forms and private-key headers. This is a risk review, not a proof that arbitrary secret formats are absent.

The `pc/device_results/` files and their `handoff/device_results/` counterparts have matching content hashes for every reviewed pair. Publishing both copies would add no evidentiary value and would duplicate the privacy exposure.

Some pattern counts are deliberately treated as indicators rather than exact findings. In particular, colon-rich timestamps and trace syntax can resemble IPv6, while package-like strings can include framework identifiers. The release decision is therefore based on the class of information present, not on a claim that every regex match is a real address or third-party application.

### 3.2 File-by-file decision

| Files | Observed risk classes | Public decision | Safe replacement |
|---|---|---|---|
| `pc/device_results/hilog_nnrt.txt` and duplicate under `handoff/` | Network-address/URL indicators; device/serial terminology; system and third-party package identifiers; runtime topology, process and scheduling context; a small number of authentication-related words that require context review. No private-key header was detected. | **Exclude raw files.** | Publish a purpose-built diagnostic excerpt containing only the relevant NNRT error chain, with addresses, identifiers, unrelated package names, timestamps and process/thread IDs normalized. Prefer a structured failure table over log prose. |
| `pc/device_results/hilog_tail.txt` and duplicate under `handoff/` | Large volume of system/application package identifiers and runtime process context. No high-confidence credential marker was detected. | **Exclude raw files.** | Publish only minimal error-window excerpts after line-by-line review, or a structured summary citing the local evidence manifest. |
| `layout.json`, `layout2.json`, `layout_npu.json` in both trees | UI text, control IDs/keys, bounds, bundle/package identity and full UI hierarchy. These can reveal installed applications, device state and screen content. | **Exclude all raw layout dumps.** | If UI evidence is necessary, publish a hand-authored state diagram or a minimized synthetic JSON fixture containing only project-owned nodes and normalized bounds. |
| `pc/curl_args.txt` | Thirteen URL occurrences across three hosts; no literal-IP host, URL-embedded credential, query string, header/cookie/auth option, or data option was detected by the review. URLs still disclose dependency and network workflow details and may become stale. | **Exclude the historical file by default.** | Replace with a documented dependency manifest containing package name, version, official source page and checksum. Keep executable download commands in a reviewed setup script only when reproducibility requires them. |

### 3.3 Redaction rules for any derived log evidence

Redaction must be deterministic and performed on a copy, never on the local original. At minimum:

1. Replace all non-loopback network addresses and hostnames with typed placeholders such as `<REDACTED_HOST>`.
2. Replace device serials, UUIDs, hardware identifiers and personally distinguishing device names with `<REDACTED_DEVICE_ID>`.
3. Retain only the project bundle name when it is necessary to understand the trace; replace unrelated application bundle/package names with `<OTHER_APP>`.
4. Normalize absolute user/workspace paths to repository-relative paths.
5. Normalize process IDs, thread IDs, ports and wall-clock timestamps unless causally necessary.
6. Remove unrelated UI text and all non-project UI-tree nodes.
7. Never use broad search-and-replace alone as approval. Review the final derived file line by line and run a second secret/privacy scan.
8. Label every excerpt `SANITIZED DERIVATIVE`; include the source evidence ID and transformation version, not the raw content.

## 4. Public release allowlist

The release process must start from an empty staging directory and copy only reviewed allowlisted paths. It must not start by copying the repository and deleting known-bad files.

### 4.1 Proposed public structure

```text
EfficientSAM2_huawei_deploy/
├── README.md
├── PROJECT_STATUS.md
├── EXPERIMENT_PLAN.md
├── LICENSE                  # after provenance/licence review
├── THIRD_PARTY_NOTICES.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEPLOYMENT.md
│   ├── DECISIONS.md
│   ├── SOURCE_PROVENANCE.md
│   └── SECURITY_AND_PRIVACY.md
├── src/
│   ├── cpu/
│   ├── gpu/
│   └── npu/
├── experiments/
│   ├── phase-01-cpu/
│   ├── phase-02-gpu/
│   └── phase-03-npu/
├── profiling/
│   ├── gpu/
│   └── npu/
└── tests/
```

This is a public-facing organization, not a requested refactor of the local research tree. The mapping should be performed when producing the release snapshot, after the current experiments are safely committed to a local-only branch.

### 4.2 Allowlisted content classes

| Class | Include only when |
|---|---|
| Project source | It is project-owned, builds without private paths/credentials, and its third-party provenance is documented. CPU source is copied from the verified baseline, not reimplemented. |
| GPU/Vulkan implementation | It contains the ncnn/Vulkan execution path, explicit no-fallback checks and required HarmonyOS integration, but no generated model binaries, signed packages or device-specific configuration. |
| 21-graph tools | Conversion, inventory, preparation, device orchestration and profiling scripts are reviewed, deterministic where practical, and use relative/configurable paths. |
| CPU/GPU/NPU reports | Conclusions are evidence-backed; pending work remains marked pending; raw private system logs are not embedded. Framework limitations are not represented as chip limitations. |
| Numerical evidence | Compact CSV/JSON/Markdown summaries with graph name, tensor shape, dtype, tolerance, maximum error, violation count and reference provenance. Raw tensors are excluded. |
| Profiling evidence | Compact per-graph/per-operator tables with timing semantics and limitations. Device serials, unrelated processes and raw system traces are excluded. |
| Architecture/deployment docs | They describe reproducible commands, supported versions and proof criteria without personal paths or unpublished dependencies. |
| Tests | Small synthetic fixtures and validation code only; no production weights or raw device captures. |

Every candidate file needs an entry in a release manifest with: public path, local source path, source SHA-256, transformation (`verbatim`, `relocated`, or `sanitized`), reviewer status and licence/provenance status.

## 5. Mandatory exclusions

The following are denied by default even if Git size limits would allow them:

- Raw `hilog`, logcat/system traces, complete UI hierarchy dumps and unrelated application inventories.
- Personal network topology, hosts, addresses, ports, proxy settings and download-history artifacts.
- Device serials, UUIDs, account identifiers, hardware identifiers beyond the minimum public model/GPU description needed for the experiment.
- Model weights and generated models: ONNX, MindSpore `.ms`, ncnn `.bin`, checkpoint and weight formats.
- Raw inputs/outputs, `.npy`/`.npz`, multi-gigabyte tensor dumps, generated oracle directories and intermediate conversion artifacts.
- HAP/APK packages, build trees, caches, SDK/driver installers, wheels and copied runtime libraries.
- Signing material, certificates, keystores, `.env`, tokens, cookies, credentials and personal configuration.
- Absolute local paths and editor/IDE state.
- Third-party source or documentation whose licence and redistribution terms have not been confirmed.

Git LFS is not the solution for excluded scientific artifacts or secrets. LFS may be evaluated later only for a small, intentionally public dataset with clear licensing and a demonstrated reproducibility need.

## 6. Provenance between local history and public snapshot

### 6.1 Two-ledger model

Maintain two independent ledgers:

1. **Local provenance ledger**: the original Git history, tags, raw evidence, signed artifacts and recovery bundles. It remains non-public.
2. **Public release ledger**: a new allowlisted history rooted in the existing public README history. It contains sanitized source snapshots and public evidence only.

The two histories are related by documentation and cryptographic file manifests, not by a Git merge that makes all local objects reachable.

### 6.2 Public provenance record

`docs/SOURCE_PROVENANCE.md` should state:

- the exact original CPU baseline SHA;
- the exact original K01 strict GPU SHA and local tag name;
- the local-only 21-graph preservation commit/tag once created;
- the snapshot preparation date and tool/script version;
- a release-manifest checksum;
- a clear statement: `This public commit is a reviewed derivative snapshot, not the original research commit.`

Do not claim that the public commit hash equals or replaces an original baseline. Do not create public tags using the same names as the local baseline tags unless those tags point to the original objects—and those original objects must not be published under the selected privacy model. Prefer public release tags such as `public-v0.1.0` with a documented provenance table.

### 6.3 Integrity checks retained locally

Before and after snapshot work, a future authorized procedure should record locally:

- `git rev-parse` results for the CPU and K01 commits/tags;
- `git fsck --full` result;
- SHA-256 manifest for raw evidence and recovery bundles;
- a Git bundle containing the local-only branches and tags, stored outside the public snapshot;
- at least one independently verified backup copy.

These actions are a future preservation step and were not executed in this audit.

## 7. Preservation plan for the uncommitted 21-graph work

The current workspace contains three modified tracked integration files and fifteen untracked 21-graph/report/audit files at the time of review. The experiment set includes app entry points, graph conversion/inventory/server scripts, native GPU execution code, a generalized RoPE layout, build/preparation logs and an inventory JSON. It must be preserved before any snapshot export.

### 7.1 Local-only preservation sequence (future authorized action)

1. Stop active experiment processes cleanly and record their final status; do not discard partially produced evidence.
2. Create a timestamped SHA-256 manifest covering:
   - all modified/untracked source files;
   - compact logs and inventory metadata;
   - ignored device outputs, converted models and raw tensors retained locally;
   - toolchain/framework versions and the device run identifier.
3. Review generated logs for privacy. Separate them into:
   - `local/raw/`: original, never public;
   - `local/derived/`: sanitized compact evidence candidates;
   - `public/`: only files that pass the allowlist review.
4. Commit the complete experiment implementation and appropriate compact evidence on a **local-only preservation branch**, based on the K01 baseline, using an explicit message such as `preserve 21-graph GPU deployment work`. Create a distinct local-only tag after verification. Do not push that branch or tag to the Public repository.
5. Store large ignored artifacts outside Git with their manifest and create a verified recovery archive. A Git bundle alone does not contain ignored/untracked artifacts.
6. Rebuild/re-run from the preservation commit where practical. Record which results are reproducible and which are device-only observations.
7. Export reviewed files from that frozen commit into a clean public-snapshot staging directory using the release manifest. Never export directly from a changing worktree.

### 7.2 Minimum evidence to retain publicly

For each of the 21 graphs, retain a compact row containing:

- graph name and source/conversion identity;
- input/output shapes and dtypes;
- preparation/conversion status;
- GPU execution status and explicit CPU-fallback audit;
- reference type and tolerance formula;
- maximum absolute error and violation count, when measured;
- total and measurable phase timings with timing limitations;
- requested buffer/workspace measurements and their limitations;
- blocker/root-cause category and next action.

An unexecuted graph must remain `NOT EXECUTED` or `BLOCKED`; a converted or loadable graph is not a GPU execution pass. Raw tensors and full system logs stay local.

## 8. Proposed release workflow after approval

No step below has been executed.

1. Complete and freeze the local-only 21-graph preservation commit and backups.
2. Create a clean temporary public-snapshot workspace outside the research worktree.
3. Seed it from the existing public `main` so the remote README history is preserved.
4. Copy only release-manifest allowlisted files; review the remote README and integrate its useful content into the expanded public README.
5. Run source, secret, privacy, licence and large-file scans on both the working tree and every object to be published.
6. Build/test the snapshot from documented commands. Record exclusions and known limitations.
7. Create a normal public snapshot commit on a publication branch based on public `main`; inspect its diff and object inventory.
8. Submit the publication branch for review. After approval, use a normal merge/fast-forward workflow without force push, reset, rebase or grafting the private history.
9. Push only public release tags. Never use `--mirror`, `--all`, or `--follow-tags` without an explicit allowlist of refs.

Because the local and public histories intentionally remain separate, the earlier `--allow-unrelated-histories` merge proposal is no longer appropriate for publishing the local research branch under Plan B.

## 9. Release gates

Publication is blocked until all gates pass:

- [ ] Local CPU and K01 SHAs/tags re-verified and backed up.
- [ ] 21-graph work preserved on a local-only commit plus non-Git artifact manifest.
- [ ] Public release manifest is complete and reviewed.
- [ ] Raw device logs/layout dumps and `curl_args.txt` are absent.
- [ ] No model weights, generated models, raw tensors, signed packages or build caches are present.
- [ ] Secret/privacy scan passes over the complete public object set.
- [ ] Third-party licence and redistribution review passes.
- [ ] Reports distinguish GPU execution, conversion, load, correctness and profiling evidence.
- [ ] Absolute paths and device identifiers are removed or normalized.
- [ ] Public README clearly labels the repository as a sanitized derivative snapshot.
- [ ] Final diff, file-size inventory and ref allowlist receive human approval before any push.

## 10. Current conclusion

Plan B is feasible and is the safer publication model. The raw historical logs and layout dumps should not enter the Public repository. The original CPU and K01 identities can be retained accurately as documented provenance without transferring their Git objects. The immediate prerequisite for public snapshot construction is to freeze and back up the current 21-graph work locally; only then should an allowlist export and final public-object audit begin.
