# Link-prediction helper (`app`)

A small C++17 program that proposes synthetic intra-class edges for ST-GPA's
structure (SP) and combined (LF & SP) certificates. Within each class it greedily
connects the most confident node pairs first, which densifies the sparse
per-partition subgraphs before the base classifiers are retrained.

## Build

```bash
cmake -S . -B build
cmake --build build
```

Produces `build/app` (`build/app.exe` on Windows). OpenMP is linked when found;
otherwise the helper builds and runs single-threaded. The Python side resolves the
binary at `build/app` relative to this directory, or from `ST_GPA_LINKPRED_BIN`.

## Interface

The Python ensemble writes a scores file (per-partition softmax confidences and,
per class, the nodes predicted as that class ranked by descending confidence) and
invokes the binary in one of two modes:

| Mode | Command | Output |
|------|---------|--------|
| Per-partition | `app <scores> <target_num> <partition_idx>` | `<scores><partition_idx>.new.txt` (one line) |
| All-partition | `app <scores> <target_num>` | `<scores>.new.txt` (one line per partition) |

`target_num` caps the number of edges added per partition. Each output line is
whitespace-separated `[u,v]` tokens with no internal space (a valid Python list
literal); both directions of every edge are emitted. Within a class each node pair
is proposed at most once, in descending summed-confidence order.
