"""Exploration agents for SLAMEnv. ``DQNAgent`` needs torch, so import it from ``dqn_agent``."""
from sparx_agency.tasks.planning.slam_simulator.agents.base import SLAMAgent
from sparx_agency.tasks.planning.slam_simulator.agents.frontier_agent import FrontierAgent
from sparx_agency.tasks.planning.slam_simulator.agents.hybrid_agent import HybridAgent
from sparx_agency.tasks.planning.slam_simulator.agents.random_agent import RandomAgent

__all__ = ['SLAMAgent', 'FrontierAgent', 'HybridAgent', 'RandomAgent']
