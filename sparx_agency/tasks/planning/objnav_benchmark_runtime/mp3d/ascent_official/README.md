# The released ASCENT on full MP3D ObjectNav v1 val

Runs [ASCENT 8f7bbf90](https://github.com/Zeying-Gong/ascent/tree/8f7bbf906c84) end to end: its own exploration,
floor and area planner (Qwen2.5-7B), BLIP-2 value map, detectors and PointNav. This is not the `--preset ascent` of
[`ascent_native`](../ascent_native/README.md), which runs only its target handling under our explorer.

## Run and resume

Provision the checkout, weights and interpreter as in [`ascent_native`](../ascent_native/README.md#provision-once-outside-this-repository),
plus Qwen2.5-7B-Instruct in `pretrained_weights/Qwen2.5-7b` with its hub download metadata. From the repository root:

```bash
M=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official.campaign
$ASCENT_PY -m $M prepare --root runs/<name> --ascent-root $ASCENT_ROOT --dataset <objectnav/mp3d/v1>
cd runs/<name>/source && $ASCENT_PY -m $M run --root $(realpath ..) [--publish]
```

`prepare` checks revisions, every weight's SHA-256, the split (2,195 episodes) and the release's composed config
against [`protocol.py`](../protocol.py), then copies the source the run executes. `run` is the whole job: to resume
after any interruption, run it again. For a run that survives logout and reboot, put that second line in a systemd
user service with `Restart=on-failure`, `WantedBy=default.target`, and `loginctl enable-linger`.

## Under the run root

| path | content |
|---|---|
| `journals/<scene>.jsonl` | one fsynced row per finished episode; this is the checkpoint |
| `status.json` | episodes done, running SR/SPL, ETA |
| `logs/` | host and worker output, including every Qwen prompt and answer |
| `crashes.json` | episodes the release crashed on; after 4 crashes one is scored as a failure |
| `results/` | `summary.md`, `episodes.csv`, `run.json`, written when all episodes are in |

## Fitting one 24 GB GPU

The host ([`host.py`](host.py)) uses about 19.5 GB and each worker about 1.7 GB, so two workers fit beside a
desktop. RedNet and Places365 are shared through the host, and Qwen's token table and output head are kept in CPU
RAM. What this changes and what it does not is listed in every `summary.md`.
