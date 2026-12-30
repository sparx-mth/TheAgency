"""Join recorded VLM revisions, actual solver calls, and command ownership without replaying decisions."""
from collections import Counter, defaultdict

from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_score_distribution import distribution, score_events


def p_text(p):
    if p is None:
        return 'unscored'
    short = format(p, '.6g')
    return short if float(short) == p else '~'+short


def held_frontier_goal(info, search, ledger, step):
    """Validate a committed command whose cluster is absent from this extraction."""
    i = info['frontier_id']
    goal = info.get('frontier_goal')
    record = ledger.get(str(i), {})
    events = [h for h in record.get('history', ()) if h['step'] <= step]
    if (i != search['current'] or goal is None or goal != search.get('committed_goal') or not events
            or events[-1]['probability'] != info.get('probability')
            or any(record.get(k) is not None and record[k] <= step for k in ('retired_step', 'visited_step'))):
        raise ValueError(f'no valid committed frontier {i} at step {step}')
    return goal


class FrontierDecisionTrace:
    def __init__(self, policy, model):
        self.ledger = policy['frontier_search']['nodes']
        self.model = model
        self.solves = policy['solver_records']
        self.by_step = defaultdict(list)
        self.counts = Counter()
        self.all_counts = Counter()
        for _, _, h in score_events(policy):
            self.by_step[h['step']].append(h['probability'])
            self.all_counts[h['probability']] += 1
        self.calls = policy['frontier_search']['calls']
        self.solve_step, self.serial, self.step = None, 0, -1

    def decision(self, row, nodes):
        step, method = row['step'], row['method']
        if step != self.step+1:
            raise ValueError('frontier decision trace must be read in order')
        self.step = step
        search, counters = method['search'], method['control_counters']
        serial = counters['rpt']
        if not self.serial <= serial <= len(self.solves):
            raise ValueError(f'invalid RPT* call counter at step {step}')
        fresh = serial > self.serial
        if fresh:
            self.solve_step = step
        self.serial = serial
        solve = self.solves[serial-1] if serial else None
        order = solve['order'] if solve else []
        live_order = search['order']
        if live_order != [i for i in order if i in live_order] or len(set(order)) != len(order):
            raise ValueError(f'stored frontier order differs from solver record at step {step}')

        snapshots = {n['id']:n for n in search['frontier_nodes']}
        for n in nodes:
            i = n['id']
            rev = snapshots[i]['score_revision']
            history = self.ledger[str(i)]['history']
            if not 0 <= rev <= len(history) or (rev < len(history) and history[rev]['step'] <= step):
                raise ValueError(f'inconsistent bid revision on ID {i} at step {step}')
            h = history[rev-1] if rev else None
            if ((h is not None and h['step'] > step) or (h['probability'] if h else None) != n['probability']
                    or (h and h['frames'] != snapshots[i]['frames'])):
                raise ValueError(f'displayed bid does not match the accepted VLM answer: ID {i} at {step}')
            n.update(score_revision=rev, score_step=h['step'] if h else None, score_views=len(h['frames']) if h else 0,
                     previous_p=history[rev-2]['probability'] if rev>1 else None,
                     recorded_rank=order.index(i)+1 if i in order else None, in_stored_order=i in live_order)

        cmd = row['command'] or {}
        info = cmd.get('info', {})
        selected = info.get('frontier_id')
        goal = info.get('frontier_goal')
        if selected is not None:
            if selected not in snapshots:
                goal = held_frontier_goal(info, search, self.ledger, step)
            elif snapshots[selected]['probability'] is None or info['probability'] != snapshots[selected]['probability']:
                raise ValueError(f'commanded frontier/bid differs from the live snapshot at step {step}')
            else:
                goal = goal or snapshots[selected].get('xy')
        self.counts.update(self.by_step.get(step, ()))
        answered = sum(self.counts.values())
        if answered > counters['frontier_vlm']:
            raise ValueError('score history exceeds the number of submitted VLM calls')
        return dict(model=self.model, owner=info.get('kind') or method['state'], state=method['state'],
                    selected_id=selected, cached_id=search['current'], selected_p=info.get('probability') if selected is not None else None,
                    selected_goal=goal, navigation_goal=cmd['waypoints'][-1] if cmd.get('waypoints') else None,
                    selected_path=cmd['waypoints'] if selected is not None else [],
                    solve_number=serial, solve_step=self.solve_step, new_solve=fresh, solver_order=list(order),
                    stored_order=list(live_order), source=solve['source'] if solve else None,
                    route_source=solve['route_source'] if solve else None, guarantee=solve['guarantee'] if solve else None,
                    reason=solve['reason'] if solve else None, attempted=counters['frontier_vlm'], answered=answered,
                    reply_counts=[dict(p=p,count=c) for p,c in sorted(self.counts.items())])

    def finish(self):
        if self.serial != len(self.solves) or self.counts != self.all_counts:
            raise ValueError('incomplete solver or score history at the end of the recording')
        return dict(model=self.model, attempts=self.calls, **distribution(self.counts))


def terminal_context(context):
    """Only the pose is new. No navigation command, model request, or solver call happened here."""
    return dict(context, owner='terminal', state='terminal', selected_id=None, selected_p=None,
                selected_goal=None, navigation_goal=None, selected_path=[], new_solve=False)
