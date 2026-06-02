"""
Self-Triggered Stackelberg Games - Adversarial Buffer Control
==============================================================
Implementation of the case study from IFAC paper.
"""

from .system_dynamics import BufferSystem, AugmentedState
from .cost_functions import CostFunctions
from .neural_networks import StackelbergNetworks, ValueNetwork, PolicyNetwork
from .bellman_operator import BellmanOperator, ValueIteration
from .stackelberg_solver import StackelbergSolver
from .simulation import Simulator, PeriodicBaseline, plot_results, plot_training_history

__all__ = [
    'BufferSystem',
    'AugmentedState',
    'CostFunctions',
    'StackelbergNetworks',
    'ValueNetwork',
    'PolicyNetwork',
    'BellmanOperator',
    'ValueIteration',
    'StackelbergSolver',
    'Simulator',
    'PeriodicBaseline',
    'plot_results',
    'plot_training_history',
]

__version__ = '1.0.0'
