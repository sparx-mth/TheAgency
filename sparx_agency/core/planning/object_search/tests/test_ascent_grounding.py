"""Instance-local terminal and mask receipts. No simulator geometry."""
from dataclasses import replace
import math

import numpy as np

from sparx_agency.core.mapping.objects.ascent_cloud import AscentCloud
from sparx_agency.core.planning.environment import OccupancyGrid2D
from sparx_agency.core.planning.object_search.closing.ascent_motion import alternative_view
from sparx_agency.core.planning.object_search.closing.ascent_observation import mask_cluster
from sparx_agency.core.planning.object_search.closing.ascent_verifier import candidate_view
from sparx_agency.core.planning.object_search.frontier_views.scoring import WIRE_CODEC
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.object_search.tests.pigeon_fixtures import at
from sparx_agency.core.planning.object_search.tests.test_ascent_closing import build
from sparx_agency.core.planning.object_search.tests.test_ascent_instance_recovery import LEFT, RIGHT
from sparx_agency.core.planning.objnav.camera_geometry import project_to_image


def test_large_neighbor_cannot_own_the_cloud_of_a_different_prompt():
    """The larger of two SAM components is outside the prompted box. O(pixels)."""
    p, ep, det, _ = build()
    det.detect = lambda rgb: [LEFT]
    obs = at(ep, 1)
    mask = np.zeros_like(obs.depth_m, dtype=bool)
    mask[210:270, 140:200] = True
    mask[120:320, 410:560] = True
    p.segmenter.segment = lambda rgb, boxes: [mask]
    p.plan(obs)
    t = p.closing.track
    assert t.anchor[1] > 0 and t.cloud.terminal_xyz[1] > 0
    assert p.closing.trace['boxes'][0]['outside_box_px'] == 30000
    pixels, _ = project_to_image(t.cloud.trusted[0], obs.camera, obs.pose)
    assert np.all((pixels[:, 0] >= LEFT.xyxy[0]) & (pixels[:, 0] < LEFT.xyxy[2]))
    assert mask.sum() == 33600, 'do not edit shared masks'


def test_swapped_mask_never_drives_verification_or_steering():
    """Disjoint SAM response must not be replaced by unmasked box depth. O(pixels)."""
    p, ep, det, _ = build()
    det.detect = lambda rgb: [LEFT]
    segment = p.segmenter.segment
    p.segmenter.segment = lambda rgb, boxes: segment(rgb, [RIGHT.xyxy])
    p.plan(at(ep, 1))
    assert not p.closing.bank.tracks and not p.closing.verifier.calls
    assert p.closing.trace['boxes'][0]['drop'] == 'mask_disjoint'


def test_verification_crop_excludes_distractor_but_context_retains_it():
    """Only the mask owns the candidate panel; the source RGB remains immutable. O(pixels)."""
    rgb = np.full((240, 320, 3), 230, np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[:, :160] = True
    image = WIRE_CODEC.decode(candidate_view(rgb, (0, 0, 320, 240), mask))
    assert image[120, 80].mean() > 210 and image[120, 240].mean() < 120
    assert image[120, 560].mean() > 210 and (rgb == 230).all()


def test_stored_verified_arrival_names_both_sources():
    """A detection gap is not counterevidence. O(frames)."""
    p, ep, det, _ = build(.99)
    p.plan(at(ep, 1))
    det.confidence = 0.
    cmd = p.plan(at(ep, 2, x=1.5))
    trace = p.closing.trace
    assert cmd.stop and trace['seen'] == 1
    assert trace['range_source']['track_id'] == trace['goal_source']['track_id'] == cmd.info['track_id']
    assert trace['range_source']['step'] == cmd.info['verified_view'] == 1


def test_disconnected_new_surface_cannot_verify_an_old_nearer_point():
    """Overlap in the image and proximity to the anchor alone are not depth agreement. O(pixels)."""
    p, ep, det, _ = build(.99, .99)
    p.plan(at(ep, 1))
    # Same box, a new surface 35 cm behind it. Both were valid, but on approach
    # only the old surface would authorize STOP, not the newly checked one.
    obs = at(ep, 2)
    p.plan(replace(obs, depth_m=obs.depth_m + .35))
    det.confidence = 0.
    arrival = p.plan(at(ep, 3, x=1.5))
    assert not arrival.stop
    assert p.closing.distance > .8 and p.closing.goal_xy[0] > 2.3


def test_interpolation_is_not_a_range_measurement():
    """An imputed foreground must not crowd out valid background or become a STOP. O(pixels)."""
    p, ep, _, _ = build()
    obs = at(ep, 1)
    mask = np.zeros_like(obs.depth_m, dtype=bool)
    mask[200:280, 280:360] = True
    depth = obs.depth_m.copy()
    depth[mask] = 1.1
    filled = mask.copy()
    p.plan(replace(obs, depth_m=depth, depth_filled=filled))
    assert not p.closing.bank.tracks and p.closing.trace['boxes'][0]['drop'] == 'depth'
    assert p.closing.trace['boxes'][0]['filled_px'] == 70 * 70
    depth[220:255, 310:345] = 2.0
    filled[220:255, 310:345] = False
    mixed = replace(obs, depth_m=depth, depth_filled=filled)
    cloud, _, _ = mask_cluster(mixed, mask, np.random.default_rng(17), {})
    assert len(cloud) == 35 * 35 and np.allclose(cloud[:, 0], 2.0)


def test_low_sink_score_needs_the_same_partner_and_explicit_opt_in():
    """Neither box order nor another goal's score can authorize a weak sink. O(frames)."""
    p, ep, det, _ = build(category='sink', confidence=.6)
    box = (280, 200, 360, 280)
    pair = dict(closed_label='sink', closed_score=.6, bbox=box, open_label='sink', open_score=.5,
                open_bbox=box, iou=1.)
    det.last_diagnostics = {'goal_filter': {'sink': {'sources': ['agreement'], 'agreement': pair}}}
    p.plan(at(ep, 1))
    assert not p.closing.active
    p.ascent_agreement = 'sink'
    pair['open_bbox'] = (0, 0, 150, 80)
    p.plan(at(ep, 2))
    assert not p.closing.active
    pair['open_bbox'] = box
    p.plan(at(ep, 3))
    assert p.closing.active and p.closing.track.confidence == .6
    assert p.closing.trace['range_source']['branch'] == 'agreement'


def test_pruned_steering_point_cannot_survive_hysteresis():
    """A provisional source may disappear before a nearby trusted one is picked. O(groups)."""
    cloud = AscentCloud()
    origin = np.zeros(3)
    cloud.add(np.array([[2., 0., 0.]]), np.array([True]), origin, source={'step': 0})
    cloud.select(origin)
    cloud.add(np.array([[2.05, 0., 0.]]), np.array([False]), origin, source={'step': 1})
    cloud.prune(origin, 0., math.pi / 2, 5.)
    assert cloud.select(origin)[0] == (2.05, 0.)
    assert cloud.goal_source == cloud.terminal_source == {'step': 1}


def test_no_side_view_uses_only_reachable_observed_progress_after_verification(monkeypatch):
    """GdvgFV5R1Z5/83: a cabinet is visible across a deep occupied footprint. O(grid)."""
    p, ep, _, _ = build(.99)
    p.plan(at(ep, 1))
    obs = at(ep, 2)
    p.plan(obs)
    c, original = p.closing, p.last_world
    assert c.locked
    grid = np.full_like(original.grid, original.values.unknown)
    x, y = original.world_to_grid(0., 0.)
    grid[y-3:y+4, x-3:x+13] = original.values.free
    grid[y-4:y+5, x+13:x+21] = original.values.occupied
    world = OccupancyGrid2D(grid, original.params, values=original.values)
    monkeypatch.setattr(p.floor_guard, 'goal_allowed', lambda *a: True)
    c.locked = False
    assert alternative_view(c, obs, world).goal is None
    c.locked = True
    monkeypatch.setattr(p.floor_guard, 'goal_allowed', lambda *a: False)
    assert alternative_view(c, obs, world).goal is None
    monkeypatch.setattr(p.floor_guard, 'goal_allowed', lambda *a: True)
    c.motion.no_routes = c.motion.no_route_limit
    cmd = c.plan(obs, world)
    assert cmd is not None and cmd.waypoints and not cmd.stop
    assert c.view and .35 < c.view.goal[0] < 1.1 and abs(c.view.goal[1]) <= world.resolution
    assert c.walk.target.standing_floor(obs, world).contains(c.view.goal)
    assert c.min_view_step == obs.step + 1 and not c.locked and not c.track.verified
    assert not p.route_memory.kind.startswith('frontier')


def test_whole_frame_photograph_cannot_create_a_track_but_may_refine_one():
    """X7HyMhZNoso/96: no depthless or placed takeover of the entire frame. O(pixels)."""
    p, ep, det, _ = build(.95, .95, category='picture')
    det.last_diagnostics = {'goal_filter': {'picture': {'sources': ['photograph_alias']}}}
    box = Detection('picture', .58, (2., 2., 638., 478.))
    det.detect = lambda rgb: [box]
    for step in (1, 2):
        obs = at(ep, step)
        p.plan(obs if step == 1 else replace(obs, depth_m=np.full_like(obs.depth_m, np.inf)))
        assert not p.closing.active and not p.closing.bank.tracks
        assert p.closing.trace['boxes'][0]['drop'] == 'unlocalized_alias'
    localized = (150., 80., 490., 400.)
    det.detect = lambda rgb: [Detection('picture', .7, localized)]
    p.plan(at(ep, 3))
    old = p.closing.track
    assert old is not None
    # The *prompt* expands but SAM still segments the same object.
    segment = p.segmenter.segment
    p.segmenter.segment = lambda rgb, boxes: segment(rgb, [localized])
    det.detect = lambda rgb: [box]
    p.plan(at(ep, 4))
    assert p.closing.track is old and old.seen == 4
    obs = at(ep, 5)
    p.plan(replace(obs, depth_m=obs.depth_m + 1.))
    assert len(p.closing.bank.tracks) == 1 and old.seen == 4
    assert p.closing.trace['boxes'][0]['drop'] == 'unlocalized_alias'

