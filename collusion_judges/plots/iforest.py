import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from collections import deque
from dataclasses import dataclass
from pathlib import Path

@dataclass
class SplitRule:
    axis: int
    value: float
    depth: int
    bounds: tuple
    number: int = 0


@dataclass
class TreeNode:
    group: str
    depth: int
    size: int
    rule: SplitRule | None = None
    false: 'TreeNode | None' = None
    true: 'TreeNode | None' = None


class IsolationTreeIllustration:
    def __init__(self, palette, split_color, seed=177, max_depth=4,
                 max_splits=4, min_points=3):
        self.palette = palette
        self.split_color = split_color
        self.rng = np.random.default_rng(seed)
        self.max_depth = max_depth
        self.max_splits = max_splits
        self.min_points = min_points
        self.root = None
        self.splits = []

    def generate_points(self, n_normal=70, n_anomalous=8):
        center = (0.25, 0.75)
        normal = self.rng.normal(center, (0.045, 0.045), (n_normal, 2))
        anomalous = self.rng.normal(center, (0.19, 0.17), (n_anomalous, 2))
        points = pd.DataFrame(np.vstack((normal, anomalous)), columns=['X', 'Y'])
        points['is_anomaly'] = [False] * n_normal + [True] * n_anomalous
        points['group'] = ''
        return points

    @staticmethod
    def assign_groups(points, axis, threshold):
        """Mark every point as False (0) or True (1) for one split."""
        return np.array(['1' if point[axis] > threshold else '0'
                         for point in points])

    def split_once(self, points, depth):
        """Choose a random usable axis and a threshold in this node's range."""
        if depth >= self.max_depth or len(points) < self.min_points:
            return None
        usable_axes = np.flatnonzero(np.ptp(points, axis=0) > 0)
        if not len(usable_axes):
            return None
        axis = int(self.rng.choice(usable_axes))
        values = points[:, axis]
        threshold = float(self.rng.uniform(values.min(), values.max()))
        groups = self.assign_groups(points, axis, threshold)
        return axis, threshold, groups

    @staticmethod
    def child_bounds(bounds, axis, threshold):
        x0, x1, y0, y1 = bounds
        if axis == 0:
            return (x0, threshold, y0, y1), (threshold, x1, y0, y1)
        return (x0, x1, y0, threshold), (x0, x1, threshold, y1)

    def _grow(self, frame, group, depth, bounds, budget):
        node = TreeNode(group, depth, len(frame))
        if budget == 0:
            return node, frame
        result = self.split_once(frame[['X', 'Y']].to_numpy(), depth)
        if result is None:
            return node, frame
        axis, threshold, labels = result
        false_data = frame.loc[labels == '0'].copy()
        true_data = frame.loc[labels == '1'].copy()
        if false_data.empty or true_data.empty:
            return node, frame
        false_data['group'], true_data['group'] = group + '0', group + '1'
        node.rule = SplitRule(axis, threshold, depth, bounds)
        false_bounds, true_bounds = self.child_bounds(bounds, axis, threshold)
        remaining = budget - 1
        node.false, false_data = self._grow(
            false_data, group + '0', depth + 1, false_bounds, (remaining + 1) // 2,
        )
        node.true, true_data = self._grow(
            true_data, group + '1', depth + 1, true_bounds, remaining // 2,
        )
        return node, pd.concat((false_data, true_data)).sort_index()

    def _nodes(self):
        queue = deque([self.root])
        while queue:
            node = queue.popleft()
            yield node
            if node.rule is not None:
                queue.extend((node.false, node.true))

    def build_tree(self, data):
        pad = 0.06
        bounds = (data.X.min() - pad, data.X.max() + pad,
                  data.Y.min() - pad, data.Y.max() + pad)
        self.root, grouped = self._grow(
            data.copy(), '', 0, bounds, self.max_splits,
        )
        self.splits = [node.rule for node in self._nodes() if node.rule is not None]
        for number, rule in enumerate(self.splits, 1):
            rule.number = number
        return grouped

    def plot_points(self, data, path):
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        for flag, label in ((False, 'Regular judges'), (True, 'Anomalous judges')):
            subset = data.loc[data['is_anomaly'].eq(flag)]
            ax.scatter(subset.X, subset.Y, s=90 if flag else 48,
                       c=self.palette[flag], edgecolors='none', linewidths=0,
                       alpha=0.9, label=label, zorder=3)
        for rule in self.splits:
            x0, x1, y0, y1 = rule.bounds
            if rule.axis == 0:
                ax.plot((rule.value, rule.value), (y0, y1), '--',
                        color=self.split_color, linewidth=2, zorder=2)
                fraction = 0.08 if rule.depth >= 2 else 0.28
                anchor = (rule.value, y0 + fraction * (y1 - y0))
            else:
                ax.plot((x0, x1), (rule.value, rule.value), '--',
                        color=self.split_color, linewidth=2, zorder=2)
                anchor = ((x0 + x1) / 2, rule.value)
            ax.annotate(f'Split № {rule.number}', anchor, xytext=(6, 8),
                        textcoords='offset points', color=self.split_color,
                        fontsize=15, fontweight='bold',
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8})
        ax.set_xlim(self.root.rule.bounds[:2])
        ax.set_ylim(self.root.rule.bounds[2:])
        ax.set_xlabel('X', fontsize=18, fontweight='bold')
        ax.set_ylabel('Y', fontsize=18, fontweight='bold')
        ax.legend(frameon=False, fontsize=15)
        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches='tight')
        plt.show()
        return fig

    def _tree_positions(self):
        positions = {}

        def leaves(node):
            if node.rule is None:
                return [node]
            return leaves(node.false) + leaves(node.true)

        leaf_nodes = leaves(self.root)
        for i, node in enumerate(leaf_nodes):
            positions[node.group] = (0.08 + 0.84 * (i + 0.5) / len(leaf_nodes),
                                     0.86 - 0.19 * node.depth)

        def place(node):
            if node.rule is None:
                return positions[node.group][0]
            x = (place(node.false) + place(node.true)) / 2
            positions[node.group] = (x, 0.86 - 0.19 * node.depth)
            return x

        place(self.root)
        return positions

    def group_names(self):
        groups = sorted(node.group for node in self._nodes() if node.rule is None)
        return {group: f'Group {chr(65 + i)}' for i, group in enumerate(groups)}

    def plot_tree(self, path):
        positions = self._tree_positions()
        group_names = self.group_names()
        fig, ax = plt.subplots(figsize=(12, 8))
        for node in self._nodes():
            if node.rule is None:
                continue
            for branch, child in ((False, node.false), (True, node.true)):
                start, end = positions[node.group], positions[child.group]
                ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                             mutation_scale=19, linewidth=1.8,
                             color=self.split_color, shrinkA=38, shrinkB=38))
                ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2,
                        str(branch), fontsize=12, fontweight='bold',
                        ha='center', va='center',
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85})
        for node in self._nodes():
            x, y = positions[node.group]
            internal = node.rule is not None
            ax.scatter(x, y, s=7600 if internal else 5700,
                       facecolor='#E8EEF6' if internal else 'white',
                       edgecolor=self.split_color, linewidth=2.2, zorder=3)
            label = (f'Split {node.rule.number}\n'
                     f'{"XY"[node.rule.axis]} > {node.rule.value:.2f}'
                     if internal else f'{group_names[node.group]}\nn = {node.size}')
            ax.text(x, y, label, fontsize=13, fontweight='bold',
                    ha='center', va='center', linespacing=1.35, zorder=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches='tight')
        plt.show()
        return fig
