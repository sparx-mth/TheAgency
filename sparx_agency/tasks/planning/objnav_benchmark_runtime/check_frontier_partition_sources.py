"""Check frontier *membership* against author code. No network, Habitat, models, or episodes."""
import argparse
import ast
from importlib import import_module
import inspect
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from sparx_agency.core.planning.exploration.frontier_partitions import partition_cells
from sparx_agency.core.planning.exploration.frontier_partitions.apexnav import pca_parts
from sparx_agency.core.planning.exploration.frontier_partitions.vlfm import contour_to_frontiers

VLFM_DEP = '8523aa857e4b81d15e14a506fe94a77d5f2e7d5d'
APEX = '049971b613fcd2554b034bd4a853d79cc1e61613'
SEED = 20261208


def source(repo, revision, path):
    # Read the reviewed object, not the current branch or a modified working file.
    return subprocess.check_output(['git', '-C', str(repo), 'show', revision + ':' + path], text=True)


def contour_reference(repo) -> Tuple[Callable, Callable]:
    namespace: Dict[str, Any] = {'np': np}
    for path, names in [('utils/bresenham_line.py', ('_bresenhamline_nslope', '_bresenhamlines', 'bresenhamline')),
                        ('frontier_detection.py', ('interpolate_contour', 'contour_to_frontiers'))]:
        tree = ast.parse(source(repo, VLFM_DEP, 'frontier_exploration/' + path))
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        for node in functions:
            node.decorator_list = []  # references need neither the Habitat package nor Numba
            if node.name == 'contour_to_frontiers':
                assert ast.dump(node) == ast.dump(ast.parse(inspect.getsource(contour_to_frontiers)).body[0])
        exec(compile(ast.Module(body=functions, type_ignores=[]), path, 'exec'), namespace)
    return namespace['interpolate_contour'], namespace['contour_to_frontiers']


def check_masks(repo):
    cv2 = import_module('cv2')
    label = import_module('skimage.measure').label
    interpolate, split = contour_reference(repo)
    rng = np.random.default_rng(SEED)
    for i in range(256):
        free = rng.random((15, 29)) > rng.uniform(.25, .8)
        unknown = ~free & (rng.random(free.shape) > .25)
        frontier = free & binary_dilation(unknown)
        expected, claimed = set(), set()
        for contour in cv2.findContours(free.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            for segment in split(interpolate(contour), frontier):
                cells = frozenset((y, x) for x, y in segment[:, 0, :]) - claimed
                if cells:
                    expected.add(cells)
                    claimed.update(cells)

        def result(name):
            return {frozenset(zip(y, x)) for y, x in partition_cells(name, frontier, free, unknown, .1)}

        assert result('vlfm_contour') == expected, ('VLFM', i)
        labels = label(np.repeat(frontier[:, :, None], 3, axis=2), connectivity=2)
        keep = np.flatnonzero(np.bincount(labels.ravel())[1:] > 12) + 1
        assert result('cognav_cc') == {frozenset(zip(*np.where(labels[:, :, 0] == k))) for k in keep}, ('CogNav', i)


# Private build harness, not a copy of the GPL functions. Use the actual Eigen
# implementations from the pinned tree without ROS, its mapper or its solver.
_HEADER = '''#include <Eigen/Eigenvalues>
#include <iostream>
#include <list>
#include <map>
#include <vector>
using namespace std; using namespace Eigen;
struct Frontier2D { vector<Vector2d> cells_; Vector2d average_, box_min_, box_max_; };
struct FrontierMap2D { double cluster_size_xy_=0.65; void computeFrontierInfo(Frontier2D&);
  bool splitHorizontally(const Frontier2D&, list<Frontier2D>&); };
'''
_MAIN = '''int main() { int n; double res; FrontierMap2D mapper;
  while (cin >> n >> res) { Frontier2D parent; map<pair<double,double>, int> index;
    for (int i=0,x,y; i<n; ++i) { cin >> x >> y; Vector2d p(x*res,y*res);
      parent.cells_.push_back(p); index[{p.x(),p.y()}]=i; }
    mapper.computeFrontierInfo(parent); list<Frontier2D> groups;
    if (!mapper.splitHorizontally(parent,groups)) groups.push_back(parent);
    vector<int> labels(n); int k=0;
    for (const auto& g:groups) { ++k; for (auto p:g.cells_) labels[index[{p.x(),p.y()}]]=k; }
    for (int id:labels) cout << id << ' '; cout << '\\n'; } }
'''


def check_pca(repo, eigen_include):
    text = source(repo, APEX, 'src/planner/plan_env/src/frontier_map2d.cpp')
    code = _HEADER
    for fn in ('bool FrontierMap2D::splitHorizontally', 'void FrontierMap2D::computeFrontierInfo'):
        start = text.index(fn)
        code += text[start:text.index('\n}', start) + 2] + '\n'
    rng = np.random.default_rng(SEED)
    cases = [(res, np.unique(np.cumsum(rng.integers(-1, 2, (96, 2)), axis=0), axis=0))
             for res in (.1, .125) for _ in range(128)]
    data = ''.join(f'{len(xy)} {res} ' + ' '.join(map(str, xy.ravel())) + '\n' for res, xy in cases)
    flags = (['-I', str(eigen_include)] if eigen_include else
             shlex.split(subprocess.check_output(['pkg-config', '--cflags-only-I', 'eigen3'], text=True)))
    with tempfile.TemporaryDirectory() as working:
        exe = str(Path(working) / 'reference')
        subprocess.run(['c++', '-std=c++14', '-O1', *flags, '-x', 'c++', '-o', exe, '-'],
                       input=code + _MAIN, text=True, check=True)
        lines = subprocess.check_output([exe], input=data, text=True).splitlines()
    assert len(lines) == len(cases)
    for i, ((res, xy), line) in enumerate(zip(cases, lines)):
        labels = np.fromstring(line, sep=' ', dtype=int)
        expected = {frozenset(map(tuple, xy[labels == k])) for k in np.unique(labels)}
        start = xy.min(axis=0)
        px, py = (xy - start).T
        mask = np.zeros((py.max() + 1, px.max() + 1), bool)
        mask[py, px] = True
        groups = {frozenset(zip(x + start[0], y + start[1])) for y, x in pca_parts(mask, res)}
        assert groups == expected, ('ApexNav', i)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O: assertions check reference membership.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, help='Directory containing frontier_exploration/ and ApexNav/ git trees')
    parser.add_argument('--eigen-include', type=Path, help='Override pkg-config eigen3 include path')
    args = parser.parse_args()
    check_masks(args.sources / 'frontier_exploration')
    check_pca(args.sources / 'ApexNav', args.eigen_include)
    print('PASS: pinned splitter body; 256 VLFM masks; 256 CogNav masks; 256 ApexNav components.')
