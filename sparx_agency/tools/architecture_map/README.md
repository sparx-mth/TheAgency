# architecture_map: a clickable map of the ZSON algorithm

Shows the ZSON object search as blocks, one map per version. Open a block to see
its files, open a file to see its classes and functions, and jump from any of
them to the code. The viewer is [LikeC4](https://likec4.dev).

| version | finds the target | closes on it | run with |
|---|---|---|---|
| 1. ASCENT closing (the MP3D default) | ASCENT's detectors | ASCENT | `--preset ascent` |
| 2. Our closing | ASCENT's detectors | our `TargetClosing` | `--preset ascent-legacy-closing` |
| 3. Perfect perception, our closing (upper bound) | the simulator | our `TargetClosing` | `--perception ground-truth` |
| 4. Perfect perception, ASCENT closing (upper bound) | the simulator | ASCENT | `--perception ground-truth --detector-backend ascent --policy-config …/presets/ascent.json` |

All four share the same exploration. Blocks that differ are green.

```bash
sparx_agency/tools/architecture_map/run.sh        # then open http://localhost:5180
```

The first run installs LikeC4 into `node_modules/` here (Node 22). Every run
rebuilds the map from the code first. To refresh a map that is already open:

```bash
python3 -m sparx_agency.tools.architecture_map.generate
```

## Finding your way

| to | do |
|---|---|
| see what is inside a box | click the magnifier at the bottom of the box |
| see only what touches a box | double-click it |
| see everything that uses it, or that it uses | click the arrows icon beside the magnifier |
| read its description or open the code | click the card icon in its top right corner |
| go back up | the path at the top, or the back arrow |
| find a class or function | Ctrl+K |
| see how a closing works | open a green closing box and press Start, then Next; its stages open to the functions, or link to ASCENT's source |
| play the algorithm in order | open a version and press Start, then Next |

Orange arrows are data moving at run time, or one stage leading to the next. Dotted arrows are one file importing
another. Grey arrows between functions are calls.

## What is written by hand and what is generated

| file | holds |
|---|---|
| `model/zson.c4` | **by hand**: the blocks and the data between them |
| `model/versions.c4` | **by hand**: the versions, and the steps each one plays |
| `model/closings.c4` | **by hand**: the stages of both closings, the steps each one plays, and the functions behind ours |
| `blocks.py` | **by hand**: which files belong to which block |
| `model/spec.c4` | the kinds of box and arrow, and their colours |
| `model/generated.c4` | **generated**, not in git: files, classes, functions, imports, calls |

`generate.py` fails when a file under `core/planning/object_search` is on no
block, when a file named in `blocks.py` is gone, or when a stage points at a
function that was renamed.

The version maps are checked by `tests/test_real_run.py`. It runs the real policy
through a small made-up home, with stand-ins for the networks, and fails if an
arrow has no call behind it or the blocks come in another order. Nothing checks
the texts, the thresholds or the stages of the closings: when those change in the
code, update the `.c4` files.

**To add a version**, add its box and its steps to `versions.c4`, and its settings
to `build_policy` in `tests/synthetic_run.py`.

Limits:

- Calls are found within one file. A call through another object, such as
  `self.mapping.update()`, shows as an import between the files, not as a call.
- ASCENT itself is outside this repository, so its map stops at its stages.
- The map shows what the code can do, not what a given run did.

## Asking Copilot about the map

LikeC4 is also an MCP server. To let the Copilot CLI and app read the map, run
this from the repository root:

```bash
copilot mcp add zson-map -- node "$PWD/sparx_agency/tools/architecture_map/node_modules/.bin/likec4" \
    mcp --stdio --read-only "$PWD/sparx_agency/tools/architecture_map/model"
```

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest sparx_agency/tools/architecture_map   # about 40 s
```
