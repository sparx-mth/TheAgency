import pytest

from scripts.ascent150_report import score


@pytest.fixture
def panel():
    ref = {str(i): dict(target='chair', scene='s', ascent_success=int(i < 60),
                        ascent_spl='0.5' if i < 60 else '0') for i in range(150)}
    rows = {k: dict(category='chair', scene='s', success=bool(r['ascent_success']),
                    spl=float(r['ascent_spl']), steps=100, wall_s=1, calls=1, stop='target')
            for k, r in ref.items()}
    return rows, ref


def test_strict_joint_improvement(panel):
    rows, ref = panel
    assert not score(rows, ref)['beat_both']
    rows['0']['spl'] = 0.6
    assert not score(rows, ref)['beat_both']
    rows['60'].update(success=True, spl=0.1)
    assert score(rows, ref)['beat_both']
    rows['0']['spl'] = 0.4
    assert not score(rows, ref)['beat_both']


def test_identity(panel):
    rows, ref = panel
    rows['0']['category'] = 'bed'
    with pytest.raises(ValueError):
        score(rows, ref)
    del rows['0']
    with pytest.raises(ValueError):
        score(rows, ref)
