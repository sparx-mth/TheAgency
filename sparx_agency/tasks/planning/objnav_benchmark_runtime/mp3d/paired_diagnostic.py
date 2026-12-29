"""One fresh process per actor/path. Forced paths are diagnostics, never scores."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from sparx_agency.core.planning.objnav.agent.headless_agent import HeadlessObjNavAgent
from sparx_agency.core.planning.objnav.agent.params import HeadlessAgentParams
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from ..component_trace import snapshot
from ..inference_trace import trace_action
from ..visualization import method_snapshot
from ..frontier_cluster_geometry import frontier_cluster_geometry
from . import run
from .ascent_native import pipeline
from .ascent_native.evidence import array_id
from .component_run import capture


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


def feedback(native, action):
    """Replace a shadow proposal in ASCENT history, not the observed sensor state."""
    actor = native.actor
    actor.history_action[0][-1] = pipeline.PENDING
    actor._pitch_angle[0] = native.input_pitch
    nav = actor.evidence.pointnav
    if nav.calls and 'action' in nav.calls[-1] and int(action) < 4:
        with native.torch.inference_mode():
            nav.controller.pointnav_prev_actions.fill_(int(action))


class AscentAdapter:
    def __init__(self, args, episode):
        self.native = native = pipeline.NativePipeline(args)
        native.reset(episode)
        actor = native.actor

        def explore(observations, env, masks):
            # Call the pinned upstream implementation, not the RPT delegation stub.
            if actor.evidence.mode != 'navigate':
                actor.evidence.mode = 'explore'
            return native.base._explore(actor, observations, env, masks)

        actor._explore = explore

    def decide(self, obs, forced):
        # Keep original exploration, stairs, camera and STOP proposals intact.
        with patch.object(pipeline, '_owned_action', lambda actor, index, pitch: DiscreteAction(index)):
            result = self.native.step(obs)
        proposal = result.action
        executed = proposal if forced is None else forced
        if executed != proposal:
            feedback(self.native, executed)
        self.native.emitted(executed)
        trace = result.trace
        closing = dict(trace=trace, phase=trace['mode'], confirmed=trace['confirmed'], range_m=trace['range_m'])
        return proposal, dict(method=dict(target_closing=closing, state=trace['mode'], floor_id=trace['floor']),
                              decision=dict(action=proposal.name), command=None), {}


class ZsonAdapter:
    def __init__(self, policy, labels, episode):
        self.policy = policy
        self.agent = HeadlessObjNavAgent(policy, labels, HeadlessAgentParams(converter=policy.converter_params),
                                         name=policy.name)
        self.agent.reset(episode)
        self.native = policy.ascent

    def decide(self, obs, forced):
        policy = self.policy
        notify = policy.notify_action

        def emitted(observation, proposed):
            if forced is not None and proposed != forced:
                feedback(self.native, forced)
                self.agent._converter.record_emitted_action(observation.pose, forced)
            notify(observation, proposed if forced is None else forced)

        with patch.object(policy, 'notify_action', emitted), capture(policy) as calls:
            decision = self.agent.act(obs)
        return decision.action, dict(method=method_snapshot(policy), command=asdict(policy._decision_command),
                                     frontier_geometry=frontier_cluster_geometry(policy),
                                     decision=dict(action=decision.action.name, info=decision.info)), calls


def validate_driver(event, eid, target, step, sensors):
    if (event['episode'], event['target'], event['step']) != (eid, target, step):
        raise ValueError('Driver episode, target or step mismatch')
    if event['inputs'] != sensors:
        raise ValueError(f'Sensor mismatch before decision {step}')
    return DiscreteAction[event['executed']]


def execute(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    eid = args.episode
    opts = run.parser().parse_args(['--version', 'v1', '--split', 'val', '--seed', '17',
        '--scenes', eid.split('/')[0], '--episode-ids', eid, '--output', str(out), '--validate-starts',
        '--detector-url', args.detector_url, '--detector-backend', 'ascent', '--segmentation',
        '--allow-shared-gpu', '--record-log-only', '--record-frontier-clusters'])
    env, policy, labels, config, issues = run.prepare(opts)
    if issues or not policy.native_closing or config['selected_episode_ids'] != [eid]:
        raise RuntimeError(f'Invalid scenario: {issues}')
    try:
        episode, obs = env.reset(eid)
        actor = AscentAdapter(opts, episode) if args.actor == 'ascent' else ZsonAdapter(policy, labels, episode)
        target = episode.target_category
        manifest = dict(actor=args.actor, episode=eid, target=target, forced=bool(args.driver),
                        source=str(args.driver) if args.driver else None, runtime=actor.native.receipt,
                        service=actor.native.identity, simulator=env._simulator.active, seed=opts.seed,
                        method=config.get('method') if args.actor == 'zson' else 'native ASCENT')
        write(out / 'manifest.json', manifest)
        driver = None
        if args.driver:
            ref = json.loads((args.driver / 'manifest.json').read_text())
            if ref['forced'] or ref['actor'] == args.actor or not (args.driver / 'result.json').exists():
                raise ValueError('Require completed independent opposite driver')
            for key in ('simulator', 'service', 'runtime', 'episode', 'target', 'seed'):
                if ref[key] != json.loads(json.dumps(manifest[key])):
                    raise ValueError(f'Mismatched {key}')
            driver = (args.driver / 'components.jsonl').open()
        differences = {}
        with (out / 'components.jsonl').open('w') as stream:
            while not env.episode_over:
                inputs = {k: array_id(v) for k, v in obs.sensors.items()}
                inputs.update(rgb=array_id(obs.rgb), metric_depth=array_id(obs.depth_m), pose=asdict(obs.pose))
                inputs = json.loads(json.dumps(inputs))
                previous = json.loads(next(driver)) if driver else None
                forced = validate_driver(previous, eid, target, obs.step, inputs) if previous else None
                with trace_action(None) as audit:
                    proposal, row, calls = actor.decide(obs, forced)
                action = proposal if forced is None else forced
                row.update(step=obs.step, pose=asdict(obs.pose), audit=audit)
                event = snapshot(row, eid, target, revision=args.actor,
                                 dtg=env.evaluation_diagnostics()['distance_to_goal_m'])
                event.update(inputs=inputs, proposed=proposal.name, executed=action.name, calls=calls)
                if args.actor == 'ascent':
                    for key in ('mapping','floor_guard','extraction','registry','views','ledger','vlm','rpt',
                                'route','fallback','tracking'):
                        event['components'].pop(key, None)
                line = json.dumps(event, allow_nan=False, separators=(',', ':'))
                if previous:
                    current = json.loads(line)
                    if proposal != forced:
                        differences.setdefault('proposal', obs.step)
                    for key in ('depth','detector','segmentation','memory','blip','verification','pointnav'):
                        a, b = previous['components'][key], current['components'][key]
                        if a['input'] != b['input']:
                            differences.setdefault(key + '.input', obs.step)
                        elif a['output'] != b['output']:
                            differences.setdefault(key + '.output', obs.step)
                stream.write(line + '\n')
                stream.flush()
                obs = env.step(action)
        if driver:
            if driver.readline():
                raise ValueError('Replay ended before driver')
            driver.close()
        result = dict(episode=eid, actor=args.actor, target=target, forced=bool(driver), steps=obs.step,
                      first_differences=differences, matched_sensor_steps=obs.step if driver else None)
        if not driver:
            measurement = env.measure()
            result.update(success=measurement.success, spl=measurement.native_metrics.get('spl'),
                          dtg=measurement.final_distance_to_goal_m, path=measurement.path_length_m)
        write(out / 'result.json', result)
        print(result, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--actor', choices=('ascent', 'zson'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--driver', type=Path)
    parser.add_argument('--detector-url', default='http://127.0.0.1:18093')
    execute(parser.parse_args())
