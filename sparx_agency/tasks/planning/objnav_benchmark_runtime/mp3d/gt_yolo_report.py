"""Human- and machine-readable paired results. No model or simulator imports."""
from collections import Counter
import csv
import io
import json

import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically

DETECTOR_LABELS = {'yolo': 'YOLO-World', 'dfine': 'D-FINE 0.55 + Grounding DINO'}
METRICS = ('success', 'spl', 'dtg_m', 'steps', 'coverage_pct', 'end_coverage_pct', 'revisits', 'vlm_calls',
           'locks', 'false_locks', 'unjudged_locks', 'first_report_dtg_m', 'first_detection_dtg_m', 'first_detection_range_m')
MODES = ('false_stop', 'step_limit_target_missed', 'step_limit_target_not_visible', 'step_limit_after_detection')


def aggregates(rows):
    result: dict = {'n': len(rows)}
    for k in METRICS:
        values = [r[k] for r in rows if r[k] is not None]
        result[k] = float(np.mean(values)) if values else None
        result[k+'_n'] = len(values)
    return result


def write_csv(path, rows):
    out = io.StringIO(); writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    write_atomically(path, out.getvalue().rstrip('\n'))


def plots(root, grid, totals, by, det='yolo'):
    ARMS, label = ('gt', det), DETECTOR_LABELS[det]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    height, width = grid.mask.shape[1:]; x, y = grid.origin
    extent = (x, x+width*grid.cell, y, y+height*grid.cell)
    images = []
    for layer, title in enumerate(('Trajectory cell entries', 'Revisits after leaving a cell')):
        a, b = (totals[arm][layer] for arm in ARMS)
        high = max(int(a.max()), int(b.max()), 1); diff = b-a; bound = max(int(np.abs(diff).max()), 1)
        for i, z in enumerate(grid.heights):
            fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
            for ax, panel, data in zip(axes, ('GT', label, f'{label} − GT'), (a, b, diff)):
                ax.imshow(grid.mask[i], cmap=ListedColormap(['white', 'lightgray']), vmin=0, vmax=1,
                          origin='lower', extent=extent, interpolation='nearest')
                delta = panel == f'{label} − GT'
                im = ax.imshow(np.ma.masked_equal(data[i], 0), cmap='RdBu_r' if delta else 'magma',
                               vmin=-bound if delta else 0, vmax=bound if delta else high, origin='lower',
                               extent=extent, interpolation='nearest')
                ax.set(title=panel, xlabel='East (m)', ylabel='North (m)'); ax.set_aspect('equal')
                fig.colorbar(im, ax=ax, shrink=.65)
            fig.suptitle(f'{title} · storey {i+1} ({z:.2f} m) · summed over matched episodes')
            name = f'{("trajectories", "revisits")[layer]}_floor_{i+1}.png'; images.append(name)
            fig.savefig(root/name, dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, k, label in zip(axes, ('steps', 'coverage_pct', 'revisits'), ('Actions', 'House explored (%)', 'Cell revisits')):
        groups = [[r[k] for r in by[arm]] for arm in ARMS]
        bins = np.histogram_bin_edges(np.concatenate(groups), bins='auto')
        for arm, values in zip(ARMS, groups):
            ax.hist(values, bins=bins, alpha=.55, label=arm.upper())
        ax.set(xlabel=label, ylabel='Episodes'); ax.legend()
    fig.savefig(root/'distributions.png', dpi=150); plt.close(fig)
    return images+['distributions.png']


def publish(root, manifest, grid, totals, by, det='yolo'):
    ARMS, label = ('gt', det), DETECTOR_LABELS[det]
    ids = [e['episode_id'] for e in manifest['episodes']]
    if any([r['episode_id'] for r in by[a]] != ids for a in ARMS):
        raise ValueError('Cannot publish unpaired or reordered rows')
    root.mkdir(exist_ok=True, parents=True)
    rows = by['gt']+by[det]; pairs = []
    for a, b in zip(by['gt'], by[det]):
        pairs.append(dict(episode_id=a['episode_id'], target=a['target'], **{
            f'{det}_minus_gt_'+k: b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in METRICS}))
    write_csv(root/'episodes.csv', rows); write_csv(root/'paired_deltas.csv', pairs)
    groups = {}; failures = {}; categories = []
    for arm, arm_rows in by.items():
        groups[arm] = {name: aggregates([r for r in arm_rows if flag is None or r['success'] == flag])
                       for name, flag in (('overall', None), ('successes', 1), ('failures', 0))}
        counts = Counter(r['failure_mode'] for r in arm_rows)
        failures[arm] = {m: counts[m] for m in MODES}
        failures[arm].update(max_steps=sum(counts[m] for m in MODES if m.startswith('step_limit')),
                             target_missed=sum(r['target_missed'] for r in arm_rows))
        for target in sorted({r['target'] for r in arm_rows}):
            categories.append(dict(arm=arm, target=target, **aggregates([r for r in arm_rows if r['target']==target])))
    write_csv(root/'by_category.csv', categories)
    np.savez_compressed(root/'house_grids.npz', origin_enu=grid.origin, cell_m=grid.cell,
                        floor_heights=grid.heights, navigable=grid.mask,
                        **{f'{arm}_{kind}':totals[arm][k] for arm in ARMS for k, kind in enumerate(('entries','revisits'))})
    images = plots(root, grid, totals, by, det)
    n = len(ids); delta = aggregates([{k:r[f'{det}_minus_gt_'+k] for k in METRICS} for r in pairs])
    raster_area = float(grid.mask.sum()*grid.cell**2)
    result = dict(scene=manifest['scene'], seed=manifest['seed'], pairs=n, groups=groups, failure_counts=failures,
                  paired_mean_difference=delta, raster_navigable_area_m2=raster_area,
                  navmesh_surface_area_m2=manifest['navmesh_area_m2'], cell_m=grid.cell, images=images)
    write_atomically(root/'summary.json', json.dumps(result, indent=2, allow_nan=False))

    def fmt(x):
        return '—' if x is None else f'{x:.3f}'

    lines = [f"# GT vs {label} · {manifest['scene']}", '', f'{n} paired MP3D v1 validation starts, seed {manifest["seed"]}. '
             f'Both arms use box depth (segmentation off). Positive Δ means {label} minus GT.', '',
             '| Arm / subset | N | SR | SPL | Final DTG (m) | Mean actions | House explored (%) | Revisits |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for name, g in groups[arm].items():
            vals = [fmt(g[k]) for k in ('success','spl','dtg_m','steps','coverage_pct','revisits')]
            lines.append(f'| {arm.upper()} / {name} | {g["n"]} | '+ ' | '.join(vals)+' |')
    differences = [fmt(delta[k]) for k in ('success','spl','dtg_m','steps','coverage_pct','revisits')]
    lines.append(f'| Paired Δ / overall | {n} | '+' | '.join(differences)+' |')
    lines += ['', f'{label} used more actions on {sum(r[f"{det}_minus_gt_steps"] > 0 for r in pairs)}/{n} starts '
              f'and made more revisits on {sum(r[f"{det}_minus_gt_revisits"] > 0 for r in pairs)}/{n}.']
    lines += ['', f'| Detector / behavior metric (mean per episode) | GT | {label} | Paired Δ |', '|---|---:|---:|---:|']
    for k, title in (('vlm_calls','Frontier VLM call attempts'), ('locks','Confirmed locks'), ('false_locks','False-positive locks'),
                     ('unjudged_locks','Locks without judging evidence'), ('first_report_dtg_m','DTG at first target-class report (m)'),
                     ('first_detection_dtg_m','DTG at first matched target detection (m)'),
                     ('first_detection_range_m','Camera range to first matched target (m)')):
        stats = [groups[a]['overall'] for a in ARMS]+[delta]
        lines.append('| '+title+' | '+' | '.join(f'{fmt(s[k])} (n={s[k+"_n"]})' for s in stats)+' |')
    lines += ['', f'| Failure counts | GT | {label} |', '|---|---:|---:|']
    for k in (*MODES, 'max_steps', 'target_missed'):
        lines.append(f'| {k} | {failures["gt"][k]} | {failures[det][k]} |')
    lines += ['', 'The first four failure rows partition the failures. Max steps and target missed are overlapping totals. '
              'A miss requires a failed episode with a visible annotated goal but no matched detection; never-visible is separate.', '',
              f'Coverage: ever-observed free cells through the first matched detection (or episode end), divided by the '
              f'whole house’s {raster_area:.2f} m² of rasterized navigable area on all storeys '
              f'({grid.cell:g} m cells). See episodes.csv for terminal coverage. Trajectories and revisits cover the full episode; '
              f'turns in place do not count as re-entries. Warm colors on the difference maps mean more {label} entries, not proof of waste.', '',
              'Detection uses accepted target aliases at the policy detection threshold. Matching requires box IoU ≥ 0.5 '
              'with a visible published goal instance in pose-checked semantic replay. A confirmed lock is judged once, using '
              'its box on the evidence frame, not where it eventually stops. DTG is geodesic to the nearest goal viewpoint; '
              'camera range is median 3-D distance to valid depth on the matched instance. Missing observations are not zero.', '',
              'Per-episode metrics: [CSV](episodes.csv) · [paired differences](paired_deltas.csv) · [category breakdown](by_category.csv).', '']
    lines.extend(f'![{p}]({p})' for p in images)
    write_atomically(root/'report.md', '\n'.join(lines))
