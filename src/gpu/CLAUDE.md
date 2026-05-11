# Project Rules (CLAUDE.md)

## Token Optimization (Cost Saving)
- **Lazy Reading**: Never `read` an entire file if it exceeds 100 lines. Use `grep` or `ls` first to locate logic.
- **Precision Read**: Always use line ranges (e.g., `read_file(path, start_line=10, end_line=50)`) when exploring.
- **Silent Success**: If a Bash command or file edit is successful, do not provide a long summary. A simple "Task complete" is enough.
- **No Redundant Snippets**: Do not re-read files immediately after editing them to "verify". Trust your `str_replace` logic.
- **Context Pruning**: Ignore any Git history or environment issues unless they cause a build failure.

## Technical Context
- **Domain**: High-Definition (HD) Map processing & 3D Gaussian Splatting (gsplat).
- **Style**: Architect-level refactoring. Prioritize modularity and GPU performance.
- **Environment**: Linux/Ubuntu, NVIDIA A800/T4 GPUs.
