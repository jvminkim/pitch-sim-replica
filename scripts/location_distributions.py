import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Method adapted from PitchSim (https://github.com/caldred/PitchSim), MIT License, see its LICENSE.

# Plate locations in feet, from the catcher's view, every 0.2 ft. Same grid as PitchSim.
GRID_X = np.linspace(-2.7, 2.7, 28)
GRID_Z = np.linspace(-1, 5.4, 33)
COUNTS = [(balls, strikes) for balls in range(4) for strikes in range(3)]
HANDS = ["p_throws", "stand"]

# Heatmap colors. Any matplotlib colormap name works.
COLORMAP = "magma"


class location_distributions:
    """Where each cluster is thrown, by count, pitcher hand and batter hand.

    One step at a time, using the output of fc.predict():
        ld = location_distributions(fc.names)
        ld.fit_locations(df)       # 1. where each cluster goes in each count
        ld.fit_usage(df)           # 2. how often each cluster is thrown in each count
        ld.combine()               # 3. one count-and-location distribution per cluster and matchup
        ld.plot_dist("R", "L")     #    see the result for every cluster
        ld.save("location_distributions.joblib")

    Results are stored by (p_throws, stand, cluster), for example ld.dist["R", "L", "sweeper"].
    Each is an array of 12 counts x 28 plate_x x 33 plate_z, in the order of COUNTS, GRID_X and GRID_Z.
    """

    def __init__(self, clusters, bandwidth=0.1):
        """
        clusters: the cluster column names, from fc.names.
        bandwidth: smoothing in feet. Higher gives smoother locations.
        """
        self.clusters = list(clusters)
        self.bandwidth = bandwidth

    # Step 1
    def fit_locations(self, df):
        """Smoothed density of pitch location for each cluster, matchup and count.

        Every pitch counts toward every cluster, weighted by its membership in that cluster.
        """
        d = self._clean(df)
        shape = (len(COUNTS), len(GRID_X), len(GRID_Z))
        self.locations = {
            (p, s, c): np.zeros(shape) for p in "RL" for s in "RL" for c in self.clusters
        }
        for (p, s, balls, strikes), g in d.groupby(HANDS + ["balls", "strikes"]):
            density = self._density(g["plate_x"].to_numpy(), g["plate_z"].to_numpy(), g[self.clusters].to_numpy())
            for i, c in enumerate(self.clusters):
                self.locations[p, s, c][COUNTS.index((balls, strikes))] = density[i]
        return self.locations

    # Step 2
    def fit_usage(self, df):
        """Table of each cluster's share of pitches in each matchup and count, plus the number of pitches."""
        groups = self._clean(df).groupby(HANDS + ["balls", "strikes"])
        self.usage = groups[self.clusters].mean()
        self.usage["pitches"] = groups.size()
        return self.usage

    # Step 3
    def combine(self, weight="usage"):
        """Weight each count's locations and scale each cluster and matchup to add up to 1.

        weight: "usage" weights a count by the cluster's share of pitches in it, as PitchSim does. Every
            count then matters equally, however rarely it comes up.
            "pitches" weights a count by how many of the cluster's pitches were really thrown in it.
        """
        if weight not in ("usage", "pitches"):
            raise ValueError('weight must be "usage" or "pitches"')
        weights = self.usage[self.clusters]
        if weight == "pitches":
            weights = weights.mul(self.usage["pitches"], axis=0)
        self.dist = {}
        for (p, s, c), density in self.locations.items():
            rows = pd.MultiIndex.from_tuples([(p, s, b, k) for b, k in COUNTS], names=weights.index.names)
            by_count = weights[c].reindex(rows).fillna(0).to_numpy()
            combined = density * by_count[:, None, None]
            total = combined.sum()
            self.dist[p, s, c] = combined / total if total > 0 else combined
        return self.dist

    # Plot
    def plot_locations(self, cluster, p_throws="R", stand="R", count=None, height=None):
        """Heatmap of a cluster's location, from the catcher's view. Returns the figure.

        count: one count as text, like "1-1". None shows all 12, on the same color scale.
        height: height of the plot in inches. None uses 4.5 for one count and 6 for all 12.
        Brighter means more pitches. The box is an average strike zone.
        """
        density = self.locations[p_throws, stand, cluster]
        if count is not None:
            i = [f"{b}-{k}" for b, k in COUNTS].index(count)
            height = height or 4.5
            fig, ax = plt.subplots(figsize=(0.9 * height, height), layout="constrained")
            title = f"{cluster.replace('_', ' ')} {p_throws} vs {stand} {count}"
            self._heatmap(ax, density[i], density[i].max(), title)
            ax.set_xticks(range(-2, 3))
            ax.set_yticks(range(-1, 6))
            ax.set_xlabel("Plate_X (feet)")
            ax.set_ylabel("Plate_Z (feet)")
            return fig

        height = height or 6
        fig, axes = plt.subplots(3, 4, figsize=(height, height), sharex=True, sharey=True, layout="constrained")
        for i, (balls, strikes) in enumerate(COUNTS):
            image = self._heatmap(axes[strikes, balls], density[i], density.max(), f"{balls}-{strikes}")
        fig.colorbar(image, ax=axes, shrink=0.6, label="share of pitches per square foot")
        fig.suptitle(f"{cluster.replace('_', ' ')}: {p_throws}HP vs {stand}HB")
        return fig

    def plot_dist(self, p_throws="R", stand="R", height=4.5):
        """Heatmap of combine()'s result for every cluster in one matchup, with the 12 counts added together.

        From the catcher's view. Every panel uses the same color scale, so brighter means more concentrated.
        """
        maps = {c: self.dist[p_throws, stand, c].sum(axis=0) for c in self.clusters}
        top = max(m.max() for m in maps.values())
        rows = -(-len(maps) // 4)
        fig, axes = plt.subplots(
            rows, 4, figsize=(1.6 * height, height), sharex=True, sharey=True, squeeze=False, layout="constrained"
        )
        for ax, (cluster, m) in zip(axes.flat, maps.items()):
            image = self._heatmap(ax, m, top, cluster.replace("_", " "))
        for ax in axes.flat[len(maps):]:
            ax.set_visible(False)
        fig.colorbar(image, ax=axes, shrink=0.6, label="share of the cluster's pitches", format="{x:.1%}")
        fig.suptitle(f"Location by cluster: {p_throws}HP vs {stand}HB")
        return fig

    def _heatmap(self, ax, values, top, title):
        image = ax.pcolormesh(GRID_X, GRID_Z, values.T, cmap=COLORMAP, vmin=0, vmax=top)
        ax.add_patch(plt.Rectangle((-0.71, 1.55), 1.42, 1.85, fill=False, ec="green", lw=2))
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return image

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

    def _clean(self, df):
        missing = [c for c in self.clusters if c not in df]
        if missing:
            raise ValueError(f"df has no cluster columns {missing}; run df = fc.predict(df) first")
        d = df[HANDS + ["balls", "strikes", "plate_x", "plate_z"] + self.clusters].dropna()
        d = d[d["balls"].between(0, 3) & d["strikes"].between(0, 2)]
        numbers = {c: float for c in ["plate_x", "plate_z"] + self.clusters}
        return d.astype({"balls": int, "strikes": int, **numbers})

    def _density(self, x, z, weights):
        """Weighted Gaussian kernel density on the grid, one per column of weights.

        PitchSim draws 100,000 random pitches per cluster to do this. Using the weights directly gives
        what that sampling approximates, without the randomness and much faster.
        """
        h = self.bandwidth
        kx = np.exp(-0.5 * ((GRID_X[:, None] - x) / h) ** 2) / (h * np.sqrt(2 * np.pi))
        kz = np.exp(-0.5 * ((GRID_Z[:, None] - z) / h) ** 2) / (h * np.sqrt(2 * np.pi))
        return np.stack([(kx * w) @ kz.T / w.sum() for w in weights.T])
