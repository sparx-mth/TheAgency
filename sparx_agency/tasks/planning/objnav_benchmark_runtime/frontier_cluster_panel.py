"""North-up, cell-exact frontier map with non-overlapping callouts for both ends of each ID."""
import math
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from sparx_agency.tasks.planning.objnav_benchmark_runtime.floor_panels import FloorPanels
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_decision_trace import p_text

WIDTH, RAIL, TOP, FOOT = 1600, 248, 245, 72
BACK, FIELD, TEXT = (22, 23, 24), (35, 38, 41), (240, 240, 240)
UNKNOWN, FREE, WALL = (95, 78, 64), (220, 225, 225), (22, 20, 20)
NEW, TRAIL = (30, 222, 255), (170, 95, 38)
SELECTED, MUTED = (140, 250, 96), (170, 173, 176)
RANK_COLUMNS = 12


def id_palette(active_sets):
    """Assign one stable color per ID, maximizing perceptual separation from its co-visible neighbors."""
    peers = {}
    for ids in active_sets:
        for i in ids:
            peers.setdefault(i, set())
        for i, j in combinations(ids, 2):
            peers[i].add(j)
            peers[j].add(i)
    hsv = np.uint8([(h, s, v) for h in range(0, 180, 4) for s in (180, 248) for v in (155, 210, 250)])
    colors = cv2.cvtColor(hsv[None, :, :], cv2.COLOR_HSV2BGR)[0]
    backgrounds = np.uint8([UNKNOWN, FREE, WALL])
    lab = cv2.cvtColor(np.concatenate((colors, backgrounds))[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    distance = np.linalg.norm(lab[:len(colors), None] - lab[None, :], axis=2)
    base = distance[:, len(colors):].min(axis=1)
    choices = {}
    for i in sorted(peers, key=lambda k: (-len(peers[k]), k)):
        adj = [choices[j] for j in peers[i] if j in choices]
        score = np.minimum(base, distance[:, adj].min(axis=1)) if adj else base.copy()
        used = list(choices.values())
        if len(set(used)) < len(colors):
            score[used] = -1
        score[adj] = -1
        if score.max() < 0:
            raise ValueError('not enough distinct colors for simultaneous frontiers')
        choices[i] = int(np.argmax(score))
    return {i: tuple(map(int, colors[j])) for i, j in choices.items()}


def text(img, words, xy, scale=.52, color=TEXT, thickness=1):
    cv2.putText(img, words, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def fit_text(img, words, xy, width, scale=.52, color=TEXT, thickness=1):
    used = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    text(img, words, xy, min(scale, scale*width/max(1, used)), color, thickness)


class ClusterPanel:
    def __init__(self, maps, bounds, palette, peak, longest_order=0):
        self.maps, self.bounds, self.palette = maps, bounds, palette
        extra = 33*max(0, math.ceil(longest_order/RANK_COLUMNS)-1)
        self.map_top = TOP + extra
        self.size = (WIDTH, max(1080+extra, self.map_top + FOOT + 38*(peak + 1)))
        x0, y0, x1, y1 = bounds
        self.scale = min((WIDTH-2*RAIL-12)//(x1-x0), (self.size[1]-self.map_top-FOOT)//(y1-y0))
        if self.scale < 1:
            raise ValueError('viewport too large for cell-exact rendering')
        self.width, self.height = (x1-x0)*self.scale, (y1-y0)*self.scale
        self.left = (WIDTH-self.width)//2
        self.top = self.map_top+(self.size[1]-self.map_top-FOOT-self.height)//2

    def px(self, xy):
        x0, _, _, y1 = self.bounds
        ox, oy = self.maps.origin
        res = self.maps.resolution
        return (round(self.left+((xy[0]-ox)/res-x0)*self.scale),
                round(self.top+(y1-(xy[1]-oy)/res)*self.scale))

    def _callouts(self, img, nodes, side, step, decision):
        is_anchor = side == 'anchor_xy'
        edges = sorted(((self.px(n[side]), n) for n in nodes), key=lambda v: (v[0][1], v[1]['id']))
        top, bottom, gap = self.map_top+18, self.size[1]-FOOT-18, 37
        previous = top-gap
        for j, (point, n) in enumerate(edges):
            y = max(previous+gap, min(point[1], bottom-(len(edges)-j-1)*gap))
            previous = y
            i = n['id']
            color = self.palette[i]
            xa = 9 if is_anchor else WIDTH-RAIL+9
            xb = xa+RAIL-20
            start = (xb if is_anchor else xa, y)
            mid = (start[0]+(14 if is_anchor else -14), y)
            cv2.polylines(img, [np.int32([start, mid, point])], False, tuple(int(.37*x+47) for x in color), 1, cv2.LINE_AA)
            fresh = n['birth_step'] == step
            active = i == decision['selected_id']
            cv2.rectangle(img, (xa, y-16), (xb, y+16), (52, 70, 37) if active else (61, 58, 38) if fresh else FIELD, -1)
            cv2.rectangle(img, (xa, y-16), (xa+5, y+16), color, -1)
            if fresh or active:
                cv2.rectangle(img, (xa, y-16), (xb, y+16), SELECTED if active else NEW, 2 if active else 1)
            score = p_text(n['probability'])
            lab = f"{'A' if is_anchor else 'G'}{i}   {n['cell_count']}c   p={score}"
            fit_text(img, lab, (xa+10, y-1), xb-xa-(53 if fresh or active else 15), .45)
            if fresh:
                text(img, 'NEW', (xb-34, y-1), .39, NEW)
            elif active:
                text(img, 'NEXT', (xb-38, y-1), .39, SELECTED, 1)
            pieces = '1 raw part' if n['parts'] == 1 else f"{n['parts']} parts: " + '+'.join(map(str, n['part_sizes']))
            if is_anchor and n['score_step'] is not None:
                pieces += f" | bid @{n['score_step']}"
            if not is_anchor:
                rank = n['recorded_rank']
                prefix = (f'Rank {rank}' if decision['source'] == 'rpt_star' else 'Fallback pick') if (
                    rank is not None and n['in_stored_order']) else 'Not ranked'
                pieces = f'{prefix} | {pieces}'
            fit_text(img, pieces, (xa+10, y+12), xb-xa-15, .38, (202, 205, 210))

    def draw(self, observed, mask, nodes, pose, trail, *, step, episode, target, floor, action, decision, terminal=False):
        x0, y0, x1, y1 = self.bounds
        w, h = self.size
        img = np.full((h, w, 3), BACK, np.uint8)
        grid = observed[y0:y1, x0:x1]
        cell = mask[y0:y1, x0:x1]
        if np.count_nonzero(cell) != np.count_nonzero(mask):
            raise ValueError('viewport clips active frontier cells')
        surface = np.full((*grid.shape, 3), UNKNOWN, np.uint8)
        surface[grid == 0], surface[grid == 100] = FREE, WALL
        rect = img[self.top:self.top+self.height, self.left:self.left+self.width]
        rect[:] = cv2.resize(surface[::-1], (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        points = np.int32([self.px(xy) for xy in trail])
        if len(points) > 1:
            cv2.polylines(img, [points], False, TEXT, 5, cv2.LINE_AA)
            cv2.polylines(img, [points], False, TRAIL, 3, cv2.LINE_AA)
        path = np.int32([self.px(xy) for xy in decision['selected_path']])
        if len(path) > 1:
            cv2.polylines(img, [path], False, (15, 20, 15), 5, cv2.LINE_AA)
            cv2.polylines(img, [path], False, SELECTED, 2, cv2.LINE_AA)
        for side in ('anchor_xy', 'xy'):
            self._callouts(img, nodes, side, step if not terminal else -1, decision)
        for n in nodes:
            surface[cell == n['id']+1] = self.palette[n['id']]
        colors = cv2.resize(surface[::-1], (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        occupied = cv2.resize((cell != 0).astype(np.uint8)[::-1], (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        rect[occupied != 0] = colors[occupied != 0]
        self._markers(img, nodes, step if not terminal else -1, decision)
        here, yaw = self.px((pose['x'], pose['y'])), float(pose['yaw'])
        poly = np.int32([(here[0]+d*math.cos(yaw+a), here[1]-d*math.sin(yaw+a))
                         for a, d in ((0, 14), (2.5, 9), (-2.5, 9))])
        cv2.fillConvexPoly(img, poly, (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(img, [poly], True, (10, 10, 10), 2, cv2.LINE_AA)
        caption = f'{episode}   |   {target}   |   Floor {floor}   |   Step {step:03d}   |   {action}'
        text(img, 'FRONTIER CLUSTERS', (16, 33), .88, TEXT, 2)
        text(img, caption, (304, 31), .65)
        self._decision_header(img, nodes, decision, target)
        text(img, f"{len(nodes)} active IDs   |   {sum(n['parts']>1 for n in nodes)} multi-part   |   " +
             ('terminal pose; last evaluated frontiers held' if terminal else
              f"{sum(n['birth_step']==step for n in nodes)} newly born"), (304, self.map_top-32), .5)
        text(img, f"Robot: ({pose['x']:.2f}, {pose['y']:.2f}) m   yaw {math.degrees(yaw):+.0f} deg",
             (1080, self.map_top-32), .47)
        text(img, 'BIRTH ANCHORS  (ring)', (12, self.map_top-9), .50)
        text(img, 'CANDIDATE GOALS  (+)', (w-RAIL+12, self.map_top-9), .50)
        text(img, 'NORTH UP     +Y north / +X east', (RAIL+18, self.map_top-9), .45)
        self._legend(img)
        return img

    def _decision_header(self, img, nodes, d, target):
        i, order = d['selected_id'], d['solver_order']
        cv2.rectangle(img, (10, 43), (714, 119), FIELD, -1)
        cv2.rectangle(img, (10, 43), (15, 119), SELECTED if i is not None else MUTED, -1)
        text(img, 'NAVIGATION COMMAND THIS STEP', (25, 62), .42, MUTED)
        if i is not None:
            title = f'NEXT FRONTIER: ID {i}'
            choice = ('fallback selection' if d['source'] == 'fallback' else
                      f'visit rank {order.index(i)+1}/{len(order)}' if i in order else 'not in last solver output')
            note = f'{choice}   |   raw p={p_text(d["selected_p"])}   |   green diamond and issued route on map'
        else:
            if d['owner'] == 'target_closing':
                title = f'OBJECT TARGET: {target}'
            elif d['owner'] == 'warmup':
                title = 'INITIAL PANORAMIC SCAN'
            elif d['navigation_goal'] is not None:
                x, y = d['navigation_goal']
                title = f'NAVIGATION GOAL: ({x:.2f}, {y:.2f}) m'
            else:
                title = d['owner'].replace('_', ' ').upper()
            note = f'Motion owner: {d["owner"]} / {d["state"]}'
            if d['cached_id'] is not None:
                note += f'   |   cached ID {d["cached_id"]} is not commanded'
        text(img, title, (25, 88), .72, SELECTED if i is not None else TEXT, 2)
        fit_text(img, note, (25, 110), 673, .45)

        cv2.rectangle(img, (723, 43), (WIDTH-10, 119), FIELD, -1)
        text(img, f"RAW VLM ANSWERS   |   {d['model']}   |   one independent probability per frontier",
             (736, 62), .44, MUTED)
        mode = max(d['reply_counts'], key=lambda x:x['count']) if d['answered'] else None
        frequent = (f"Most frequent: p={p_text(mode['p'])} ({100*mode['p']:.4g}%) on {mode['count']}/{d['answered']} replies so far"
                    if mode else 'No valid VLM answer yet')
        fit_text(img, frequent, (736, 88), WIDTH-756, .64, TEXT, 1)
        counts = Counter(n['probability'] for n in nodes)
        unscored = counts.pop(None, 0)
        values = ',  '.join(f'{p_text(p)} x {n}' for p,n in sorted(counts.items()))
        fit_text(img, f'Live bids: {values or "none"}   |   {unscored} unscored (not zero)', (736, 110), WIDTH-756, .46)

        fallback = d['source'] == 'fallback'
        if d['source'] is None:
            text(img, 'RPT* VISIT ORDER   |   No solve yet', (17, 146), .58, TEXT, 1)
            text(img, 'No order to display; a frontier probability is not a navigation command.', (18, 179), .51, MUTED)
            return
        title = ('FALLBACK PICK - NOT AN RPT* TOUR' if fallback else
                 'RPT* BUDGET FALLBACK ORDER' if d['route_source']=='fallback' else 'RPT* VISIT ORDER')
        status = 'NEW SOLVE' if d['new_solve'] else 'LAST SOLVE'
        source = (d['reason'].split(':', 1)[0] if fallback else d['guarantee'])
        label = f"{title}   |   {status} #{d['solve_number']} at step {d['solve_step']}   |   {source}"
        fit_text(img, label, (17, 146), WIDTH-34, .57, NEW if fallback else TEXT)
        active = {n['id'] for n in nodes}
        for index, nid in enumerate(order):
            col, row = index % RANK_COLUMNS, index // RANK_COLUMNS
            x, y = 16+130*col, 157+33*row
            live = nid in active and nid in d['stored_order']
            fill = (55, 81, 43) if nid==i else FIELD if live else BACK
            cv2.rectangle(img, (x, y), (x+121, y+27), fill, -1)
            cv2.rectangle(img, (x, y), (x+121, y+27), SELECTED if nid==i else (90, 90, 90), 2 if nid==i else 1)
            if live:
                cv2.rectangle(img, (x+2, y+2), (x+6, y+25), self.palette[nid], -1)
            fit_text(img, ('pick' if fallback else f'#{index+1}')+f'  ID {nid}', (x+11,y+19), 105,
                     .49, SELECTED if nid==i else TEXT if live else MUTED)
        footer = ('Recorded fallback: RPT* did not produce an order.' if fallback else
                  'Visit order uses travel costs and VLM bids, not descending probability.')
        text(img, footer+'  Dim chips are no longer live/in the stored plan.', (18, self.map_top-48), .44, MUTED)

    def _markers(self, img, nodes, step, decision):
        placed = []
        selected = decision['selected_id']
        goal = self.px(decision['selected_goal']) if decision['selected_goal'] is not None else None
        if goal is not None:
            FloorPanels._label(img, f'NEXT ID {selected}', goal, (28, 85, 25), placed, .53)
        for n in nodes:
            i, color = n['id'], self.palette[n['id']]
            a, g = self.px(n['anchor_xy']), self.px(n['xy'])
            if step == n['birth_step']:
                cv2.circle(img, a, 11, NEW, 2, cv2.LINE_AA)
            for col, thickness in (((15, 15, 15), 4), (color, 2)):
                cv2.circle(img, a, 6, col, thickness, cv2.LINE_AA)
                cv2.drawMarker(img, g, col, cv2.MARKER_CROSS, 13, thickness, cv2.LINE_AA)
            if math.dist(a, g) < 10:
                FloorPanels._label(img, f'A/G{i}', a, (25,25,25), placed, .37)
            else:
                for point, prefix in ((a, 'A'), (g, 'G')):
                    FloorPanels._label(img, f'{prefix}{i}', point, (25,25,25), placed, .37)
        if goal is not None:
            x,y = goal
            diamond = np.int32([(x,y-17),(x+17,y),(x,y+17),(x-17,y)])
            for col, thickness in (((12,21,12),6),(SELECTED,3)):
                cv2.polylines(img, [diamond], True, col, thickness, cv2.LINE_AA)

    def _legend(self, img):
        y = self.size[1]-47
        for x, label, col in ((18, 'Unknown', UNKNOWN), (160, 'Free floor', FREE), (312, 'Wall / obstacle', WALL)):
            cv2.rectangle(img, (x, y-12), (x+18, y+3), col, -1)
            cv2.rectangle(img, (x, y-12), (x+18, y+3), (150,150,150), 1)
            text(img, label, (x+25, y+2), .50)
        text(img, 'Colored cells: membership   |   Blue: robot trail   |   Green: selected goal and frontier route   |   Triangle: pose',
             (545, y+2), .52)
        text(img, 'A = fixed birth anchor   G = candidate standing point   c = live cells   p = raw VLM answer, not rank   NEW = born this step',
             (18, y+29), .52)
        bar = round(self.scale/self.maps.resolution)
        cv2.line(img, (WIDTH-25-bar, y+24), (WIDTH-25, y+24), TEXT, 3)
        text(img, '1 m', (WIDTH-27-bar, y+12), .42)
