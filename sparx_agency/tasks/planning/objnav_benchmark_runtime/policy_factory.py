"""Build the one search policy every benchmark entrypoint runs, and prove its services are the ones recorded.

A benchmark adapter (Gibson today; HM3D, MP3D or another simulator tomorrow)
owns its dataset, protocol, scorer and label table. What it must NOT own is
how the method is assembled: which services it needs, how their identities
are pinned, which settings override which, and what the frozen configuration
records about it. Two entrypoints carrying a copy each of this function is
exactly how the *same* algorithm stops being the same across benchmarks; there
is one builder, and an adapter's CLI calls :func:`build_policy` with the one
thing that differs per dataset -- its label table, whose ``vocabulary()`` the
detector service must have been started with.

Order of precedence, lowest first: ``RPTSettings`` defaults < ``defaults``
(the entrypoint's: a development protocol lifting ``allow_stair_traversal``)
< ``--policy-config`` < the explicit command-line switches (``--explorer``,
``--segmentation``), which must agree with the policy config when both are
given.

``--perception ground-truth`` swaps the two perception services for the
simulator's own annotations (``ground_truth/``): the adapter passes the
:class:`~sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source.GroundTruthSource`
its environment publishes frames to, the detector and the segmenter are built
on it, ``segmentation`` is on unless the policy config says otherwise (the
instance masks are the point), and the run is **non-publishable**: it is the
method's upper bound under ideal perception, not a benchmark result.
With ``--detector-backend ascent`` (MP3D) the same oracle answers the released
ASCENT actor's own detector and mask calls (``mp3d/ascent_native/ground_truth.py``),
so its memory, verification, PointNav and STOP run on ideal perception.

RPT's frontier VLM reads from its episode frame log. ``OBJNAV_FRAME_LOG_DIR=<dir>``
puts the frames on disk instead of in RAM. With another agent the disk override
is refused, not ignored.

Importing this module loads no service client, model or simulator; the HTTP
clients are imported when a policy is built.
"""
from __future__ import annotations

from dataclasses import asdict
import json

from sparx_agency.core.planning.exploration.frontier_partitions import PARTITIONS
from sparx_agency.core.planning.objnav.types.command import NavigationCommand
from sparx_agency.core.planning.object_search.perception.target_prompts import target_mask_floor, target_stair_prompts
from sparx_agency.tasks.planning.objnav_benchmark_runtime.detector_options import (
    FRONTIER_SCORER_BLIP2, FRONTIER_SCORER_VLM, PERCEPTION_GROUND_TRUTH, PERCEPTION_SERVICE, STANDARD_DETECTOR)
from sparx_agency.tasks.planning.objnav_benchmark_runtime import preset_services

#: The ``--agent`` choices every adapter CLI offers, and what each is.
AGENT_CHOICES = ("rpt", "rpt_room_llm", "falcon-yolo", "stop")
AGENT_HELP = ("rpt: target/stair detector and VLM-scored geometric frontiers. "
              "rpt_room_llm: full detector vocabulary, watershed rooms and text LLM + RPT*. falcon-yolo: the "
              "exploration baseline -- goal-free planar FALCON, the same YOLO perception and the same "
              "closing, no LLM (core/planning/object_search/baselines/falcon_yolo.py). stop: the plumbing diagnostic")


class StopDiagnostic:
    """Non-privileged plumbing check, never labelled as the search method."""
    name = "diagnostic-stop"

    def reset(self, episode, target):
        pass

    def plan(self, observation):
        return NavigationCommand.stop_here()


def detector_vocabulary(agent, mapper):
    """Server vocabulary: a prompt allowlist for visual RPT, the fixed inference vocabulary otherwise."""
    if agent != "rpt":
        return mapper.vocabulary()
    return tuple(dict.fromkeys(prompt for c in mapper.categories() for prompt in target_stair_prompts(mapper.target_labels(c))))


def build_policy(args, label_mapper, defaults=None, ground_truth=None):
    """The policy and its frozen description.

    Args:
        args: Parsed CLI with the method options (``agent``, ``policy_config``, ``explorer``,
            ``seed``, the detector options of ``detector_options.add_detector_options``);
            ``--policy-config`` JSON overrides every default.
        label_mapper: The benchmark's :class:`~sparx_agency.core.planning.objnav.labels.table_mapper.TableLabelMapper`;
            its ``vocabulary()`` is what the detector service must have been started with, in that order.
        defaults: ``RPTSettings`` fields an entrypoint sets below the policy
            config -- the multi-storey development protocol lifts
            ``allow_stair_traversal``, whose benchmark default is False. A
            nested group (``target_closing``) merges field by field with the
            config's own: the config overrides the fields it names, no more.
        ground_truth: With ``--perception ground-truth``, the
            :class:`~...ground_truth.source.GroundTruthSource` the adapter's
            environment publishes semantic frames to. Required then, refused
            otherwise.

    Returns:
        ``(policy, method)``: the :class:`~sparx_agency.core.planning.objnav.interfaces.policy.SearchPolicy`
        and the ``method`` entry of the frozen configuration (its settings, the services'
        identities, ``publishable``).

    Raises:
        ValueError: Options that contradict each other or the policy config; or ``OBJNAV_FRAME_LOG_DIR`` set
            for an agent that keeps no frame log.
        RuntimeError: A service is unreachable, misconfigured or hides the detections the
            method needs; or ground-truth perception was asked of an adapter that cannot
            publish semantic frames.
    """
    from sparx_agency.core.planning.object_search.frame_log.episode_frame_log import FRAME_LOG_DIR_ENV, EpisodeFrameLog
    frame_log = EpisodeFrameLog.from_env()             # disk override; RPT supplies episode RAM otherwise
    if args.agent not in AGENT_CHOICES:
        raise ValueError("Unknown ObjectNav agent: %r" % args.agent)
    visual = args.agent == "rpt"
    if frame_log is not None and args.agent not in ("rpt", "rpt_room_llm"):
        raise ValueError("%s is set, but only rpt and rpt_room_llm keep a frame log; this run asked for --agent %s; "
                         "unset it for this run" % (FRAME_LOG_DIR_ENV, args.agent))
    if args.agent == "stop":
        return StopDiagnostic(), {"method": "diagnostic-stop", "publishable": False}
    baseline = args.agent == "falcon-yolo"
    oracle = getattr(args, "perception", PERCEPTION_SERVICE) == PERCEPTION_GROUND_TRUTH
    if oracle and ground_truth is None:
        raise RuntimeError("--perception ground-truth needs an environment that publishes the simulator's semantic "
                           "frames (the HM3D or MP3D adapter); this entrypoint has none to offer")
    if ground_truth is not None and not oracle:
        raise ValueError("a ground-truth source was given but --perception is %r" % (args.perception,))
    if oracle and getattr(args, "segmenter_url", None):
        raise ValueError("--perception ground-truth reads its masks from the simulator; --segmenter-url contradicts it")
    blip_frontiers = getattr(args, "frontier_scorer", FRONTIER_SCORER_VLM) == FRONTIER_SCORER_BLIP2
    if blip_frontiers and not (oracle and visual):
        raise ValueError("--frontier-scorer blip2 is for --agent rpt --perception ground-truth "
                         "(service runs take BLIP-2 from the ASCENT preset)")
    if blip_frontiers != bool(getattr(args, "frontier_blip_url", None)):
        raise ValueError("--frontier-scorer blip2 and --frontier-blip-url go together")
    from sparx_agency.core.planning.object_search.settings import RPTSettings
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import public_service_url
    overrides = json.loads(args.policy_config.read_text()) if args.policy_config else {}
    if not isinstance(overrides, dict):
        raise ValueError("--policy-config must hold a JSON object")
    native = visual and args.detector_backend == 'ascent'
    if native and blip_frontiers:
        raise ValueError("The ASCENT host already scores frontiers with BLIP-2; drop --frontier-scorer")
    if native:
        overrides.setdefault('segmentation', True)
        closing = overrides.setdefault('target_closing', {})
        if not isinstance(closing, dict):
            raise ValueError('ASCENT target_closing must be a JSON object')
        if closing.setdefault('method', 'ascent') == 'ascent' and set(closing) != {'method'}:
            raise ValueError('ASCENT uses the pinned actor; target_closing tuning overrides are not supported')
    if not visual and 'frontier_lifecycle' in overrides:
        raise ValueError('frontier_lifecycle is only supported by --agent rpt')
    clustering_block = getattr(args, "clustering_block", None)
    if clustering_block is not None:
        if clustering_block not in PARTITIONS:
            raise ValueError("unknown frontier partition %r; choose from %s" % (clustering_block, ", ".join(PARTITIONS)))
        if not visual:
            raise ValueError("--clustering-block is only supported by --agent rpt")
        lifecycle_overrides = overrides.get("frontier_lifecycle")
        if lifecycle_overrides is not None and not isinstance(lifecycle_overrides, dict):
            raise ValueError("--policy-config frontier_lifecycle must be a JSON object")
        existing_partition = (lifecycle_overrides or {}).get("partition")
        if existing_partition is not None and existing_partition != clustering_block:
            raise ValueError("--clustering-block (%r) disagrees with --policy-config frontier_lifecycle.partition (%r)"
                             % (clustering_block, existing_partition))
        overrides["frontier_lifecycle"] = dict(lifecycle_overrides or {}, partition=clustering_block)
    baseline_overrides = overrides.pop("baseline", None)
    if baseline_overrides is not None and not baseline:
        raise ValueError("--policy-config holds a \"baseline\" object, which only --agent falcon-yolo reads")
    if baseline:
        # The baseline explores with planar FALCON and nothing else: no --explorer frontier under it.
        if (args.explorer or "falcon") != "falcon" or overrides.get("local_exploration", "falcon") != "falcon":
            raise ValueError("--agent falcon-yolo explores with FALCON; --explorer / local_exploration cannot be frontier")
        overrides["local_exploration"] = "falcon"
    elif args.explorer is not None:
        if overrides.get("local_exploration", args.explorer) != args.explorer:
            raise ValueError("--explorer disagrees with --policy-config")
        overrides["local_exploration"] = args.explorer
    if getattr(args, "segmentation", None):
        if overrides.get("segmentation", True) is not True:
            raise ValueError("--segmentation disagrees with --policy-config")
        overrides["segmentation"] = True
    if oracle:
        # The exact instance masks are what the oracle adds over boxes; a policy config saying
        # segmentation=false is honoured (ground-truth boxes read the old way), never silently flipped.
        overrides.setdefault("segmentation", True)
    merged = dict(defaults or {})
    for key, value in dict(overrides, seed=args.seed).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = dict(merged[key], **value)      # the config's keys over the entrypoint's, field by field
        else:
            merged[key] = value
    settings = RPTSettings(**merged)
    pigeon_arm = preset_services.check_selection(settings, args, label_mapper, oracle)
    config = client = answers = exclusive = None
    services = []
    if visual:
        settings.validate_frontier_method()
    if blip_frontiers:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.blip2_frontier import Blip2FrontierClient
        client = Blip2FrontierClient(args.frontier_blip_url, timeout_s=getattr(args, "detector_timeout_s", 30.0))
        services.append(("VLM", client))
    elif not baseline and not native:
        from sparx_agency.core.mapping.topology.llm_client import LLMClient, LLMConfig
        from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import VerifiedLLMClient, VerifiedRoomClient
        from sparx_agency.core.mapping.topology.llm_answer_cache import LLMAnswerStore
        from sparx_agency.core.mapping.topology.llm_exclusive import ExclusiveColdStart
        config = LLMConfig.from_env(vision=visual)
        config.seed = args.seed
        answers = LLMAnswerStore.from_env()          # LLM_ANSWERS_RECORD / LLM_ANSWERS_REPLAY
        exclusive = ExclusiveColdStart.from_env(config.base_url) if config.backend == "ollama" else None
        llm = LLMClient(config, answers=answers, validate_answer=frontier_probability if visual else None)
        llm.exclusive = exclusive
        client = VerifiedLLMClient(llm) if visual else VerifiedRoomClient(llm)
        services.append(("VLM" if visual else "LLM", client))
    ascent = segmenter = None
    if oracle:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import (
            DEFAULT_MIN_PIXELS, DEFAULT_ON_OBJECT_M, GroundTruthDetector, GroundTruthSegmenter)
        min_pixels = getattr(args, "ground_truth_min_pixels", None)
        on_object = getattr(args, "ground_truth_on_object_m", None)
        detector = GroundTruthDetector(ground_truth, DEFAULT_MIN_PIXELS if min_pixels is None else min_pixels,
                                       on_object_m=DEFAULT_ON_OBJECT_M if on_object is None else on_object,
                                       episode_scoped=visual, judge_beyond_range=native)
        services.append(("detector", detector))
        if settings.segmentation:
            segmenter = GroundTruthSegmenter(detector)
            services.append(("segmenter", segmenter))
        if native:
            from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.ground_truth import GroundTruthClients
            from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import NativePipeline
            ascent = client = NativePipeline(args, legacy=settings.target_closing.method == 'legacy',
                                             ground_truth=GroundTruthClients(detector, segmenter))
            services = [('ascent', ascent)]
            oracle_identity = dict(detector=detector.health(), segmenter=segmenter.health())
    else:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector
        if getattr(args, "ground_truth_min_pixels", None) is not None:
            raise ValueError("--ground-truth-min-pixels is the oracle's; --perception is %r" % (args.perception,))
        if getattr(args, "ground_truth_on_object_m", None) is not None:
            raise ValueError("--ground-truth-on-object-m is the oracle's; --perception is %r" % (args.perception,))
        scoped_backends = ((STANDARD_DETECTOR,) if getattr(args, "standard_inputs", False)
                           else ("yolo_world", "grounding_dino", "llmdet", "closed_open", "pigeon", "ascent"))
        if visual and args.detector_backend not in scoped_backends:
            raise ValueError("--agent rpt requires %s for episode-specific service prompts in this input mode"
                             % (" or ".join(scoped_backends),))
        if args.detector_backend == 'ascent':
            from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import NativePipeline
            ascent = NativePipeline(args, legacy=settings.target_closing.method == 'legacy')
            client = ascent
            detector = None
            services.append(('ascent', ascent))
        else:
            detector = HttpDetector(public_service_url(args.detector_url), detector_vocabulary(args.agent, label_mapper),
                                    expected_backend=args.detector_backend,
                                    timeout_s=getattr(args, "detector_timeout_s", 30.0), **({"episode_scoped": True} if visual else {}))
            services.append(("detector", detector))
        if settings.segmentation and ascent is None:
            from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_segmenter import HttpSegmenter
            if not getattr(args, "segmenter_url", None):
                raise RuntimeError("segmentation is on (--segmentation / policy config) but no --segmenter-url was given; "
                                   "start segmentation_server.py and name it, or turn the setting off")
            segmenter = HttpSegmenter(public_service_url(args.segmenter_url), timeout_s=getattr(args, "segmenter_timeout_s", 30.0),
                                      expected_model=getattr(args, "segmenter_model", None))
            services.append(("segmenter", segmenter))
    problems, identities = [], {}
    for name, service in services:
        try:
            identities[name] = service.health()
            if hasattr(service, "probe"):
                service.probe()            # a real request per route; nothing of it enters the frozen identity
        except Exception as exc:
            problems.append("%s: %s" % (name, exc))
    if problems:
        raise RuntimeError("; ".join(problems))
    if ascent is not None:
        host = identities.pop('ascent')
        identities.update({key: host[key] for key in ('detector', 'segmenter', 'blip2', 'ram')})
        if identities['detector']['metadata']['backend'] != 'ascent':
            raise RuntimeError('Wrong ASCENT model host')
    backend = identities["detector"]["metadata"].get("backend")
    if pigeon_arm:
        preset_services.check_pigeon_services(identities, detector, settings.target_closing)
    if visual and settings.target_closing.method == "pigeon":
        preset_services.probe_pigeon(client, llm, settings)
    if baseline:
        from sparx_agency.core.planning.object_search.baselines.falcon_yolo import BaselineSettings, FalconYoloBaseline
        if baseline_overrides is not None and not isinstance(baseline_overrides, dict):
            raise ValueError("--policy-config \"baseline\" must be a JSON object of BaselineSettings fields")
        policy = FalconYoloBaseline(detector, settings, segmenter=segmenter,
                                    baseline=BaselineSettings(**(baseline_overrides or {})))
        floor = settings.detection_confidence
    elif visual:
        from sparx_agency.core.planning.object_search.policy import RPTSearchPolicy
        # The native actor owns the oracle: RPT reads its targets and masks from the actor's update, never beside it.
        own = (None, None) if ascent is not None else (detector, segmenter)
        policy = RPTSearchPolicy(own[0], client, settings, segmenter=own[1], frame_log=frame_log, ascent=ascent)
        floor = target_mask_floor(settings)
    else:
        from sparx_agency.core.planning.object_search.rooms.legacy_policy import LegacyRoomSearchPolicy
        policy = LegacyRoomSearchPolicy(detector, client, settings, segmenter=segmenter, frame_log=frame_log)
        floor = min(settings.detection_confidence, policy.door_settings.confidence)
    emitted = preset_services.detector_emission_floor(identities["detector"]["metadata"])
    if backend == "ascent":
        floor = preset_services.check_ascent_services(identities, floor)
    if emitted > floor:
        raise RuntimeError("Detector emission threshold hides required detections; use --conf <= %.2f" % floor)
    info = policy.configuration()
    if pigeon_arm:
        preset_services.configure_pigeon(policy, info)
    elif backend == "ascent":
        preset_services.configure_ascent(policy, info)
    if not visual:
        info.get('adaptation', {}).pop('frontier_lifecycle', None)
    info["pipeline_variant"] = args.agent
    if frame_log is not None:
        info["frame_log"] = frame_log.describe()
    if blip_frontiers:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.services import blip2_frontier as blip
        info['frontier_search'].update(model=blip.FRONTIER_MODEL, caption=blip.FRONTIER_PROMPT,
                                       prompt=blip.FRONTIER_PROMPT_VERSION, valuation='boxed sheet ITC clipped to [0,1]')
        info.update(llm=dict(backend='blip2', model=blip.FRONTIER_MODEL, base_url=client.url),
                    llm_identity=identities['VLM'], frontier_scorer=FRONTIER_SCORER_BLIP2,
                    episode_detector_prompts={c: policy.episode_prompts(label_mapper.target_labels(c))
                                              for c in label_mapper.categories()})
    if config is not None:
        llm_config = asdict(config)
        llm_config.pop("api_key", None)
        if llm_config.get("vision_think") is None:
            llm_config.pop("vision_think", None)  # unchanged frozen configuration on resume
        identity = identities["VLM" if visual else "LLM"]
        info.update(llm=llm_config, llm_identity=identity)
        if visual:
            info["frontier_search"]["model"] = identity["model"]
            info["episode_detector_prompts"] = {c: policy.episode_prompts(label_mapper.target_labels(c))
                                                for c in label_mapper.categories()}
        else:
            name = identity.get("reasoning_model", config.reasoning_model)
            info["node_oracle"]["model"] = {"name": name, "digest": identity.get("models", {}).get(name, {}).get("digest"),
                                             "prompt_tuned_on_it": info["node_oracle"]["prompt"]["tuned_on"] == name}
        # Only when set, so a run recorded before they existed still resumes against its frozen config.
        if answers is not None:
            info.update(llm_answers=answers.describe())
        if exclusive is not None:
            info.update(llm_exclusive=exclusive.describe())
    if ascent is not None and oracle:
        # The native host still serves BLIP-2 and RAM++; its detector and mask models are loaded but never asked.
        host_identity, identities = identities, dict(identities, **oracle_identity)
        info['ascent_host'] = {name: host_identity[name]['model'] for name in ('detector', 'segmenter')}
    if oracle:
        # No service, no URL, no timeout: the identity says what answered. A perception upper
        # bound is a diagnostic of the method, never a benchmark result -- publishable=False,
        # like the stop diagnostic and Gibson's target override. A service run's record gains no
        # key here: a resume compares the recorded config verbatim, and runs recorded before the
        # oracle existed must stay resumable.
        info.update(perception=PERCEPTION_GROUND_TRUTH, detector=identities["detector"], detector_url=None,
                    publishable=False,
                    ground_truth={"bypassed": ["detector", "segmenter"] if segmenter is not None else ["detector"],
                                  "min_pixels": detector.min_pixels, "on_object_m": detector.on_object_m, "confidence": 1.0,
                                  "goal_instances": "the publisher's goal object ids per scene and category",
                                  "context_labels": "stairs only" if visual else ground_truth.categories.context_labels,
                                  "category_table_sha256": identities["detector"]["metadata"]["checkpoint_sha256"]})
        if segmenter is not None:
            info.update(segmenter=identities["segmenter"], segmenter_url=None)
        if ascent is None:
            return policy, info
    if ascent is not None:
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.pipeline import FRONTIER_MODEL, FRONTIER_PROMPT
        info['frontier_search'].update(model=FRONTIER_MODEL, caption=FRONTIER_PROMPT)
        info.update(llm=dict(backend='blip2', model=FRONTIER_MODEL, base_url=ascent.url),
                    llm_identity=dict(model=FRONTIER_MODEL, digest=identities['blip2']['weights']['blip2_pretrained.pth']),
                    episode_detector_prompts={c: policy.episode_prompts(label_mapper.target_labels(c))
                                              for c in label_mapper.categories()})
        info.update(detector=identities['detector'], segmenter=identities['segmenter'], blip2=identities['blip2'],
                    ram=identities['ram'], **({'ascent_url': ascent.url} if oracle else
                                              {'detector_url': ascent.url, 'segmenter_url': ascent.url}))
        return policy, info
    info.update(detector=identities["detector"], detector_url=args.detector_url, detector_timeout_s=detector.timeout_s)
    if segmenter is not None:
        info.update(segmenter=identities["segmenter"], segmenter_url=args.segmenter_url, segmenter_timeout_s=segmenter.timeout_s)
    return policy, info
