import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Method adapted from PitchSim (https://github.com/caldred/PitchSim), MIT License, see its LICENSE.

# The pitch traits used for the clusters and for the CSW model that weights them. Location is left out on purpose.
STUFF_FEATURES = [
    "speed", "speed_diff", "lift", "lift_diff", "transverse_pit", "transverse_pit_diff",
    "release_pos_x_pit", "release_y", "release_pos_z", "vert_approach_angle_adj",
]
# These are missing when a pitcher threw no fastball that season.
DIFF_FEATURES = ["speed_diff", "lift_diff", "transverse_pit_diff"]

# Savant columns that must be present and not null for a pitch to be used.
REQUIRED = [
    "vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_z",
    "release_extension", "plate_z",
]

FASTBALLS = ("FF", "SI", "FT")
WHIFF_DESCRIPTIONS = ("swinging_strike", "swinging_strike_blocked", "foul_tip")

# Clusters that sit next to each other in movement get colors that are easy to tell apart.
CLUSTER_COLORS = {
    "high_slot_fastball": "#257de0", "low_slot_fastball": "#f2a600", "sinker": "#ee7fac",
    "offspeed": "#008a17", "cutter": "#ec4647", "gyro_slider": "#6a4ce2", "sweeper": "#00b894",
    "curveball": "#f47230",
}


class fuzzy_clusters:
    """Fuzzy c-means pitch clusters, weighted by what drives CSW.

    The CSW model itself is trained with ml_helpers. Fit, one step at a time:
        fc = fuzzy_clusters()
        df = fc.add_features(raw)             # 1. pitch traits and the csw target

        ml = ml_helpers(STUFF_FEATURES, "csw")
        ml.tune(df)                           # 2. XGBoost: traits -> csw
        ml.train(df)

        fc.set_importance(ml.model)           # 3. weight each trait by how much it drives csw
        X = fc.fit_transform(df)              # 4. scale, weight, PCA
        fc.fit_clusters(X)                    # 5. fuzzy c-means centers
        fc.name_clusters(df, X)               # 6. a readable name for each center
        fc.plot_movement_clusters(df)         #    see the clusters by movement
        fc.save("fuzzy_clusters.joblib")

    Predict, from any notebook:
        fc = fuzzy_clusters.load("fuzzy_clusters.joblib")
        out = fc.predict(raw)
    """

    def __init__(self, n_clusters=8, m=1.5, n_components=6, random_state=42):
        """
        n_clusters: number of pitch clusters.
        m: fuzziness. Close to 1 gives nearly hard clusters, higher gives more overlap.
        n_components: PCA components kept.
        """
        self.n_clusters = n_clusters
        self.m = m
        self.n_components = n_components
        self.random_state = random_state

    # Step 1
    def add_features(self, df):
        """Return a copy of df with the pitch traits and `csw` added.

        Drops pitches with missing tracking data. The index is kept, so results can be joined back.
        The *_diff columns compare a pitch to that pitcher's average fastball in the same season, using
        only the rows passed in. Pass full seasons (not one game, not only swings) for stable values.
        """
        df = df.dropna(subset=REQUIRED).copy()
        v = df[["vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        a = df[["ax", "ay", "az"]].to_numpy(dtype=float, copy=True)
        a[:, 2] += 32.174  # take gravity out, leaving drag and spin movement
        speed = np.sqrt((v ** 2).sum(axis=1))
        cross = np.cross(a, v) / speed[:, None]
        hand = np.where(df["p_throws"] == "R", 1, -1)

        df["speed"] = speed  # ft/s
        df["lift"] = cross[:, 0]  # ft/s^2, up is positive
        # ft/s^2, mirrored for lefties so arm side is positive
        df["transverse_pit"] = np.hypot(cross[:, 1], cross[:, 2]) * np.sign(cross[:, 2]) * hand
        df["release_pos_x_pit"] = df["release_pos_x"].astype(float) * hand
        df["release_y"] = 60.5 - df["release_extension"].astype(float)

        # Vertical approach angle at the plate, with the effect of pitch height taken out
        ay, az = a[:, 1], a[:, 2] - 32.174
        vy_plate = -np.sqrt(v[:, 1] ** 2 - 2 * ay * 50)  # vy0 is measured at y = 50 ft
        t = (vy_plate - v[:, 1]) / ay
        vaa = np.arctan((v[:, 2] + az * t) / vy_plate)
        df["vert_approach_angle_adj"] = vaa + df["plate_z"].astype(float) / df["release_y"]

        # Difference from the pitcher's average fastball that season (0 for fastballs)
        is_fb = df["pitch_type"].isin(FASTBALLS)
        for col in ("speed", "lift", "transverse_pit"):
            fb_avg = df[col].where(is_fb).groupby([df["pitcher"], df["game_year"]]).transform("mean")
            diff = df[col] - fb_avg
            if col != "transverse_pit":
                diff = diff.clip(upper=0)  # as in PitchSim, "more than the fastball" counts as equal
            df[f"{col}_diff"] = diff.where(~is_fb, 0.0)

        df["csw"] = df["description"].isin(("called_strike",) + WHIFF_DESCRIPTIONS).astype(int)
        return df

    # Step 3 (step 2, the CSW model, is in ml_helpers)
    def set_importance(self, model):
        """Weight each trait by its total gain in a fitted XGBoost model, scaled so the top one is 1."""
        # A feature the trees never used is missing from get_score, so it gets a weight of 0
        gain = model.get_booster().get_score(importance_type="total_gain")
        gain = pd.Series(gain).reindex(STUFF_FEATURES).fillna(0.0)
        if gain.max() == 0:
            raise ValueError("the model uses none of STUFF_FEATURES; train it on those columns")
        self.importance = (gain / gain.max()).sort_values(ascending=False)
        return self.importance

    # Step 4
    def fit_transform(self, df):
        """Fit the scaler and PCA on df and return the matrix that gets clustered."""
        self.scaler = StandardScaler().fit(df[STUFF_FEATURES])
        self.pca = PCA(self.n_components, random_state=self.random_state).fit(self._weighted(df))
        return self.transform(df)

    def transform(self, df):
        """Apply the fitted scaling, importance weights and PCA to df."""
        return self.pca.transform(self._weighted(df))

    def _weighted(self, df):
        X = pd.DataFrame(self.scaler.transform(df[STUFF_FEATURES]), columns=STUFF_FEATURES, index=df.index)
        X[DIFF_FEATURES] = X[DIFF_FEATURES].fillna(0.0)  # no fastball to compare to: use the average
        return (X * self.importance[STUFF_FEATURES]).to_numpy()

    # Step 5
    def fit_clusters(self, X, sample=100_000, n_init=5):
        """Run fuzzy c-means n_init times on a random sample and keep the best fit. Returns the centers."""
        rng = np.random.default_rng(self.random_state)
        best = np.inf
        for i in range(n_init):
            rows = rng.choice(len(X), size=min(sample, len(X)), replace=False)
            centers, *_ = fuzz.cmeans(
                X[rows].T, c=self.n_clusters, m=self.m, error=1e-4, maxiter=300, seed=self.random_state + i
            )
            # Score every run on the same rows so the runs are comparable
            if i == 0:
                score_rows = rows
            loss = self._loss(X[score_rows], centers)
            if loss < best:
                best, self.centers = loss, centers
        self.names = [f"cluster_{i + 1}" for i in range(self.n_clusters)]
        return self.centers

    # Step 6
    def name_clusters(self, df, X, names=None):
        """Name each cluster from its most common pitch type, and return a summary table.

        names: optional list of your own names, in the order of self.centers.
        If two clusters land on the same name, the later ones get a number ("cutter_2").
        """
        if names is not None and len(set(names)) != self.n_clusters:
            raise ValueError(f"names must be {self.n_clusters} different names")
        hard = self.memberships(X).argmax(axis=1)
        rows, auto = [], []
        for i in range(self.n_clusters):
            d = df[hard == i]
            top = d["pitch_type"].value_counts(normalize=True)
            name = self._pitch_name(top.index[0], d) if len(top) else "empty"
            auto.append(name)
            rows.append({
                "cluster": name if auto.count(name) == 1 else f"{name}_{auto.count(name)}",
                "pitches": len(d),
                "top_types": ", ".join(f"{k} {v:.0%}" for k, v in top.head(3).items()),
                "mph": d["speed"].mean() * 0.681818,
                "lift": d["lift"].mean(),
                "transverse_pit": d["transverse_pit"].mean(),
                "release_pos_z": d["release_pos_z"].mean(),
                "csw": d["csw"].mean(),
            })
        summary = pd.DataFrame(rows)
        if names is not None:
            summary["cluster"] = list(names)
        self.names = summary["cluster"].tolist()
        return summary

    def _pitch_name(self, pitch_type, d):
        if pitch_type == "FF":
            return "high_slot_fastball" if d["release_pos_z"].mean() >= 6 else "low_slot_fastball"
        if pitch_type in ("SL", "ST"):
            return "sweeper" if d["transverse_pit"].mean() <= -5.5 else "gyro_slider"
        if pitch_type in ("SI", "FT"):
            return "sinker"
        if pitch_type == "FC":
            return "cutter"
        if pitch_type in ("CU", "KC", "SV", "CS", "EP"):
            return "curveball"
        return "offspeed"

    # Predict
    def memberships(self, X, chunk=250_000):
        """Share of each pitch that belongs to each cluster (rows sum to 1), in the order of self.names."""
        parts = [self._memberships(self._distances(X[i:i + chunk], self.centers)) for i in range(0, len(X), chunk)]
        return np.vstack(parts) if parts else np.empty((0, self.n_clusters))

    def predict(self, df):
        """Run a fitted model on raw Statcast rows.

        Returns the pitches with the step 1 features plus: one membership column per cluster,
        `cluster` (the biggest membership) and `cluster_share` (its size).
        """
        df = self.add_features(df)
        u = pd.DataFrame(self.memberships(self.transform(df)), columns=self.names, index=df.index)
        df[self.names] = u
        df["cluster"] = u.idxmax(axis=1)
        df["cluster_share"] = u.max(axis=1)
        return df

    # Plot
    def plot_movement_clusters(self, df, max_rows=8000, height=4.5, ax=None):
        """Scatter of movement in inches, colored by each pitch's biggest cluster. Returns the axes.

        df: the output of add_features() or predict(), with pfx_x and pfx_z as Statcast has them.
        max_rows: pitches drawn, sampled at random. More than about 10,000 gets hard to read.
        height: height of the plot in inches. Lower it if you have to scroll.
        Lefties are mirrored here, so do not run flip_lefties() first.
        """
        d = df.dropna(subset=["pfx_x", "pfx_z"])
        d = d.sample(min(max_rows, len(d)), random_state=self.random_state)
        hard = self.memberships(self.transform(d)).argmax(axis=1)
        # Savant's pfx_x is in feet from the catcher's view, where a righty's arm side is negative
        x = d["pfx_x"].astype(float).to_numpy() * -12 * np.where(d["p_throws"] == "R", 1, -1)
        y = d["pfx_z"].astype(float).to_numpy() * 12

        spare = [c for name, c in CLUSTER_COLORS.items() if name not in self.names]
        spare += list(plt.get_cmap("tab20").colors)  # only reached with more than 8 clusters
        colors = [CLUSTER_COLORS[n] if n in CLUSTER_COLORS else spare.pop(0) for n in self.names]

        if ax is None:
            _, ax = plt.subplots(figsize=(1.4 * height, height), layout="constrained")
        ax.axhline(0, color="#a0a0a0", lw=3, zorder=0.8)
        ax.axvline(0, color="#a0a0a0", lw=3, zorder=0.8)
        # All points in one call, in random order, so no cluster is drawn on top of the others
        ax.scatter(x, y, c=[colors[i] for i in hard], s=14, alpha=0.55, linewidths=0)
        placed = []  # label centers, lowest first, moved up when they would cover another label
        shown = [i for i in range(self.n_clusters) if (hard == i).any()]
        for i in sorted(shown, key=lambda i: np.median(y[hard == i])):
            lx, ly = np.median(x[hard == i]), np.median(y[hard == i])
            for px, py in placed:
                if abs(lx - px) < 72 / height and ly - py < 14 / height:
                    ly = py + 14 / height
            placed.append((lx, ly))
            ax.text(
                lx, ly, self.names[i].replace("_", " "), ha="center", va="center",
                fontsize=9, fontweight="bold", color="#191919",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=colors[i], lw=1.5, alpha=0.9),
            )
        for i in sorted(shown, key=lambda i: -np.median(y[hard == i])):  # legend order matches the plot
            ax.scatter([], [], color=colors[i], s=50, label=self.names[i].replace("_", " "))
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_xticks(range(-20, 21, 10))
        ax.set_yticks(range(-20, 21, 10))
        ax.set_aspect("equal")
        ax.set_xlabel("Horizontal movement (in), arm side is right")
        ax.set_ylabel("Induced vertical movement (in)")
        ax.set_title(f"Pitch movement by cluster ({len(d):,} sampled pitches)", loc="left")
        ax.grid(color="#e7e7e7", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        return ax

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

    def _distances(self, X, centers):
        return np.maximum(((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), 1e-12)

    def _loss(self, X, centers):
        d2 = self._distances(X, centers)
        return float((self._memberships(d2) ** self.m * d2).sum())

    def _memberships(self, d2):
        # Closed-form c-means membership for fixed centers. Each row sums to 1.
        inv = d2 ** (-1.0 / (self.m - 1))
        return inv / inv.sum(axis=1, keepdims=True)
