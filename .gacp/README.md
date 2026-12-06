# GACP workspace

Project: https://github.com/Iraexile/EfficientSAM2_huawei_deploy  
Repository ID: `1470223827`  
Reviewed branch: `main`

Start with [Context](context.md), then review [Project policy](project.json) and [Bootstrap source lock](bootstrap.json). Task definitions and effective events are authoritative in [GitHub Issues](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues); this directory does not duplicate them as a second task store.

The protocol source is `Iraexile/GACP` at fixed Commit `7cb657f255f51423e608fca3f0fa49d08f4b9202`. Bootstrap records the raw-byte SHA-256 of the four fixed protocol files and the immutable Policy／Context commits. Policy is fixed first, Context references that Policy Commit, and Bootstrap is added afterward; no file contains its own future Commit SHA.

This workspace is a draft until the Policy, Context and Bootstrap commits are reviewed, merged and independently read back. Read-only recovery uses:

```bash
gacp bootstrap --repo https://github.com/Iraexile/EfficientSAM2_huawei_deploy --json
gacp recover --repo https://github.com/Iraexile/EfficientSAM2_huawei_deploy --json
```

The repository is public. Publish only reviewed small text and public evidence references. Do not add credentials, models, datasets, raw device logs, user directories or undisclosed internal research details. Historical reports and ordinary artifacts are not formal GACP Results. Autonomous Claim, Approval, execution and task-state advancement remain closed; separate user authorization is required for every write or research task.
