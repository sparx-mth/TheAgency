from sparx_agency.tasks.planning.falcon_fleet.search_report import (
    kaplan_meier, landmark_dwell, no_gain_streaks, survival_quantile, xy_at)
from sparx_agency.tasks.planning.falcon_fleet.sphera_zones import ZoneObject


def sample(t, x=0.0, known=0.0, source="falcon"):
    return {"t": t, "pose": [x, 0.0, 1.5, 0.0], "own_known_m2": known,
            "target": None if source is None else [1.0, 1.0, source]}


def test_unfound_runs_are_censored_not_failures():
    # finds at 100 and 300; one run censored at 200 leaves 2 at risk at 300
    curve = kaplan_meier([100.0, 200.0, 300.0, 600.0], [True, False, True, False])
    assert curve == [(100.0, 0.75), (300.0, 0.375)]
    assert survival_quantile(curve, 0.5) == 300.0


def test_a_quantile_never_reached_is_none():
    curve = kaplan_meier([100.0, 600.0, 600.0], [True, False, False])
    assert survival_quantile(curve, 0.5) is None
    assert survival_quantile(kaplan_meier([600.0], [False]), 0.5) is None


def test_no_gain_fires_after_a_full_window_of_local_targets_without_map_growth():
    samples = [sample(t, known=10.0 + (0.5 if t > 20 else 0.0)) for t in range(0, 41, 2)]
    assert no_gain_streaks(samples, window_s=25.0, min_gain_m2=2.0) == [(26, 40)]


def test_map_growth_or_a_global_target_resets_the_window():
    growing = [sample(t, known=float(t)) for t in range(0, 41, 2)]
    assert no_gain_streaks(growing, window_s=25.0, min_gain_m2=2.0) == []
    broken = [sample(t, known=10.0, source="frontier" if t == 20 else "falcon") for t in range(0, 41, 2)]
    assert no_gain_streaks(broken, window_s=25.0, min_gain_m2=2.0) == []


def test_landmark_dwell_counts_time_until_the_next_sample():
    landmark = ZoneObject(name="Zone_Iskander", type="Iskander", xy=(0.0, 0.0))
    samples = [sample(0.0, x=1.0), sample(2.0, x=5.0), sample(4.0, x=20.0), sample(6.0, x=1.0)]
    assert landmark_dwell(samples, [landmark], radius_m=6.0) == {"Zone_Iskander": 4.0}


def test_the_finder_pose_is_interpolated_at_the_find_time():
    samples = [sample(0.0, x=0.0), sample(2.0, x=4.0), sample(4.0, x=4.0)]
    assert xy_at(samples, 1.5) == (3.0, 0.0)
    assert xy_at(samples, 9.0) == (4.0, 0.0)
