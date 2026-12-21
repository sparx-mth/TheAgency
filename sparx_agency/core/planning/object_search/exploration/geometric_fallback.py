"""Same bounded recovery ladder, with geometric frontier utility and no semantic or inter-storey destinations."""
from sparx_agency.core.planning.object_search.exploration.exploration_fallback import ExplorationFallback


class GeometricFallback(ExplorationFallback):
    def _inventory(self):
        return self.policy.frontiers.inventory

    def _frontier_world(self, world):
        if self.policy.frontier_gaps is None:
            return world
        return self.policy.sight.gap_overlay(world)

    def _floor_exit(self, obs, world, reason):
        floors = getattr(self.policy, "visual_floors", None)
        if floors is not None and floors.active:
            return floors.arbitrate(obs, world, "fallback")
        return None

    def _exits(self, world, goals, obs=None):
        # The inventory is already ranked on size, heading and geodesic distance.
        gaps = self.policy.frontiers.gaps
        self.last_demoted = []
        if not gaps:
            return goals, []
        exits, demoted = [], []
        for goal in goals:
            probe = gaps.get(goal.cell)
            if probe is None:
                exits.append(goal)
                continue
            demoted.append(goal)
            self.last_demoted.append(dict(xy=goal.xy, size_cells=goal.size_cells,
                                          why=f"gap: {probe.depth_m:.2f} m deep, {probe.width_m:.2f} m wide"))
        self.stats['gaps_demoted'] = self.stats.get('gaps_demoted', 0) + len(demoted)
        return exits, demoted
