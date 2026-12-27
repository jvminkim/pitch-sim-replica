import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from location_distributions import COUNTS, GRID_X, GRID_Z
from ml_helpers import ml_helpers

# Method and run values adapted from PitchSim (https://github.com/caldred/PitchSim), MIT License, see its LICENSE.

FEATURES = [
    "speed", "speed_diff", "lift", "lift_diff", "transverse", "transverse_pit", "transverse_bat",
    "transverse_pit_diff", "release_pos_x", "release_pos_x_pit", "release_pos_x_bat", "release_y", "release_pos_z",
    "vert_approach_angle_adj", "vert_approach_angle", "plate_x", "plate_x_pit", "plate_x_bat", "plate_x_abs",
    "plate_z", "plate_z_top", "plate_z_bot", "plate_dist", "balls", "strikes", "game_year",
]

# The parts of a pitch that do not change when it is moved to another location, count or batter.
PITCH_COLUMNS = [
    "p_throws", "speed", "speed_diff", "lift", "lift_diff", "transverse_pit", "transverse_pit_diff",
    "release_pos_x", "release_pos_x_pit", "release_y", "release_pos_z", "vert_approach_angle_adj", "game_year",
]

# One model per split in the tree, in order: target -> which pitches reach the split. The target is 1 or 0.
TREE = {
    "swing": "every pitch",
    "contact": "swings",
    "called_strike": "takes",
    "hbp": "takes that were not called strikes",
    "in_play": "contact",
    "air": "balls in play",
    "popup": "balls in the air",
    "home_run": "fly balls and line drives",
    "air_hit": "fly balls and line drives that stayed in the park",
    "outfield_gb": "ground balls",
    "infield_single": "ground balls fielded by an infielder",
    "xbh": "outfield hits, in the air or on the ground",
    "triple": "extra-base hits",
}

# Each end point of the tree, and the run value it uses.
EVENTS = {
    "swinging_strike": "strike", "called_strike": "strike", "ball": "ball", "hbp": "hbp", "foul": "foul",
    "pop_out": "out", "gb_out": "out", "caught": "out", "infield_single": "single", "single": "single",
    "double": "double", "triple": "triple", "home_run": "home_run",
}

# Runs added for the batting team by count.
RUN_VALUES = pd.DataFrame(
    [
        [0.038, -0.039, -0.039, 0.339, 0.468, 0.769, 1.039, 1.401, -0.262],
        [0.027, -0.054, -0.054, 0.378, 0.508, 0.809, 1.079, 1.441, -0.222],
        [0.023, -0.167, 0.001, 0.433, 0.563, 0.863, 1.133, 1.496, -0.167],
        [0.068, -0.05, -0.05, 0.302, 0.431, 0.732, 1.002, 1.364, -0.299],
        [0.05, -0.057, -0.057, 0.353, 0.482, 0.783, 1.053, 1.416, -0.248],
        [0.042, -0.19, 0.001, 0.411, 0.54, 0.841, 1.111, 1.473, -0.19],
        [0.155, -0.068, -0.068, 0.235, 0.364, 0.665, 0.935, 1.297, -0.366],
        [0.098, -0.064, -0.064, 0.304, 0.434, 0.734, 1.004, 1.367, -0.296],
        [0.093, -0.231, 0.001, 0.369, 0.499, 0.8, 1.07, 1.432, -0.231],
        [0.056, -0.125, -0.125, 0.081, 0.211, 0.511, 0.781, 1.144, -0.519],
        [0.181, -0.07, -0.07, 0.207, 0.336, 0.637, 0.907, 1.269, -0.394],
        [0.252, -0.323, 0.001, 0.278, 0.407, 0.708, 0.978, 1.34, -0.323],
    ],
    index=pd.MultiIndex.from_tuples(COUNTS, names=["balls", "strikes"]),
    columns=["ball", "strike", "foul", "hbp", "single", "double", "triple", "home_run", "out"],
)

IN_PLAY = ("hit_into_play", "hit_into_play_no_out", "hit_into_play_score")
WHIFFS = ("swinging_strike", "swinging_strike_blocked", "foul_tip")  # foul tips are whiffs, as in csw
NOT_REAL_SWINGS_OR_TAKES = (
    "foul_bunt", "missed_bunt", "bunt_foul_tip", "pitchout", "foul_pitchout", "swinging_pitchout", "intent_ball",
)
HITS = ("single", "double", "triple", "field_error")  # reaching on an error counts as a hit, as in PitchSim


class stuff_calculation:
    """Expected run value of a pitch, from one model for every split in the event tree.

    One step at a time, using the output of fc.predict():
        sc = stuff_calculation()
        df = sc.add_features(df)          # 1. location and count features, bunts dropped
        df = sc.add_targets(df)           # 2. a 0/1 column for each split, blank if the pitch never got there
        train, test = df[df["game_year"] < 2026], df[df["game_year"] == 2026]
        sc.train(train)                   # 3. tune and train the 13 models with ml_helpers
        sc.evaluate(test)                 # 4. each model against always guessing the average
        sc.plot_calibration(test)         #    do the predicted chances match what happened
        sc.save("stuff_calculation.joblib")

        events = sc.predict_events(test)  # 5. chance of each end point, at the real location and count
        stuff = sc.stuff_grade(test.sample(500), ld)  # 6. runs per 100 over typical locations and counts

    Grades are runs per 100 pitches for the batting team, so lower is better for the pitcher.
    Each trained model is an ml_helpers object, so sc.models["swing"].plot_shap(test) works.
    """

    def __init__(self, features=FEATURES, device="cpu", random_state=42):
        """device: "cpu", or "cuda" to use an NVIDIA GPU."""
        self.features = list(features)
        self.device = device
        self.random_state = random_state
        self.models = {}

    # Step 1
    def add_features(self, df):
        """Return a copy of df with FEATURES added. df is the output of fc.predict().

        Drops bunts, pitchouts, intentional balls and rows with no location or count.
        """
        in_play_bunt = df["events"].isin(["sac_bunt", "sac_bunt_double_play"])
        if "des" in df:
            described = df["des"].astype("string").str.contains(r"\bbunts?\b", case=False).fillna(False).astype(bool)
            in_play_bunt |= described & df["description"].isin(IN_PLAY)
        df = df[~in_play_bunt & ~df["description"].isin(NOT_REAL_SWINGS_OR_TAKES)]
        df = df.dropna(subset=["plate_x", "plate_z", "balls", "strikes", "stand", "p_throws"])
        df = df[df["balls"].between(0, 3) & df["strikes"].between(0, 2)]
        return self._location_features(df)

    def _location_features(self, df):
        """Everything that depends on the location or the batter's side. stuff_grade() uses this too."""
        df = df.copy()
        pit = np.where(df["p_throws"] == "R", 1, -1)
        bat = np.where(df["stand"] == "R", 1, -1)
        x, z = df["plate_x"].astype(float), df["plate_z"].astype(float)
        top, bot = df["sz_top"].astype(float), df["sz_bot"].astype(float)
        release_x = df["release_pos_x"].astype(float)

        df["transverse"] = df["transverse_pit"] * pit
        df["transverse_bat"] = df["transverse"] * bat
        df["release_pos_x_bat"] = release_x * bat
        df["plate_x_pit"] = x * pit
        df["plate_x_bat"] = x * bat
        df["plate_x_abs"] = x.abs()
        df["plate_z_top"] = z - top
        df["plate_z_bot"] = z - bot
        df["plate_dist"] = np.hypot(x, z - (top + bot) / 2)
        df["vert_approach_angle"] = df["vert_approach_angle_adj"] - z / df["release_y"]
        return df

    # Step 2
    def add_targets(self, df):
        """Return a copy of df with one column per split in TREE, named "y_swing", "y_contact" and so on.

        1 or 0 if the pitch reached that split, blank if it did not. ml_helpers leaves blanks out.
        """
        df = df.copy()
        description, event, bb_type = df["description"], df["events"], df["bb_type"]
        fielder = pd.to_numeric(df["hit_location"], errors="coerce")

        def split(reached, yes):
            return yes.astype(float).where(reached)

        in_play = description.isin(IN_PLAY)
        contact = in_play | description.isin(["foul"])
        swing = contact | description.isin(WHIFFS)
        called = description.isin(["called_strike"])
        ground = in_play & bb_type.isin(["ground_ball"])
        popup = in_play & bb_type.isin(["popup"])
        fly_or_liner = in_play & bb_type.isin(["fly_ball", "line_drive"])
        air = popup | fly_or_liner
        home_run = event.isin(["home_run"])
        in_park = fly_or_liner & ~home_run
        air_hit = in_park & event.isin(HITS)
        outfield_gb = ground & fielder.between(7, 9)
        infield_gb = ground & fielder.between(1, 6)
        outfield_hit = air_hit | outfield_gb
        xbh = outfield_hit & event.isin(["double", "triple"])

        df["y_swing"] = swing.astype(float)
        df["y_contact"] = split(swing, contact)
        df["y_called_strike"] = split(~swing, called)
        df["y_hbp"] = split(~swing & ~called, description.isin(["hit_by_pitch"]))
        df["y_in_play"] = split(contact, in_play)
        df["y_air"] = split(air | ground, air)
        df["y_popup"] = split(air, popup)
        df["y_home_run"] = split(fly_or_liner, home_run)
        df["y_air_hit"] = split(in_park, air_hit)
        df["y_outfield_gb"] = split(outfield_gb | infield_gb, outfield_gb)
        df["y_infield_single"] = split(infield_gb, event.isin(HITS))
        df["y_xbh"] = split(outfield_hit, xbh)
        df["y_triple"] = split(xbh, event.isin(["triple"]))
        return df

    # Step 3
    def train(self, df, splits=None, tune=True, n_iter=20, tune_rows=200_000):
        """Train one ml_helpers model per split. Returns the dict of models.

        splits: list of names from TREE to train only those. None trains all 13.
        tune: search for settings first, keeping each pitcher in one fold. False uses XGBoost's defaults.
        n_iter, tune_rows: passed to ml_helpers.tune(). Lower values are faster.
        """
        self.zone = (float(df["sz_top"].astype(float).mean()), float(df["sz_bot"].astype(float).mean()))
        for name in splits or TREE:
            target = f"y_{name}"
            rows = df.loc[df[target].notna(), self.features + [target, "pitcher"]]
            print(f"{name}: {len(rows):,} {TREE[name]}, {rows[target].mean():.1%} yes")
            ml = ml_helpers(self.features, target, device=self.device, random_state=self.random_state)
            if tune:
                ml.tune(rows, n_iter=n_iter, tune_rows=tune_rows, group="pitcher")
            ml.train(rows)
            self.models[name] = ml
        return self.models

    # Step 4
    def evaluate(self, df):
        """Print each model's scores on df. Use rows the models were not trained on."""
        print(f"{'':16}{'rows':>10}{'log loss':>10}{'baseline':>10}{'auc':>8}{'predicted':>11}{'actual':>9}")
        for name, ml in self.models.items():
            rows = df.loc[df[ml.target].notna(), self.features + [ml.target]]
            if rows.empty:
                print(f"{name:16}{0:>10}")
                continue
            m = ml.evaluate(rows)
            print(
                f"{name:16}{len(rows):>10,}{m.loc['log_loss', 'model']:>10.4f}{m.loc['log_loss', 'baseline']:>10.4f}"
                f"{m.loc['auc', 'model']:>8.3f}{ml.predict(rows).mean():>11.2%}{rows[ml.target].mean():>9.2%}"
            )

    def plot_calibration(self, df, splits=None, width=0.2):
        """ml_helpers.plot_calibration() for each model, side by side. Returns the figure. Use held-out rows.

        splits: list of names from TREE to plot only those. None plots every trained model.
        width: size of each prediction bin. Dots are scaled by rows within each model, not across models.
        """
        splits = list(splits or self.models)
        n_cols = min(5, len(splits))
        n_rows = -(-len(splits) // n_cols)
        size = min(4.5, 6 / n_rows, 11 / n_cols)  # inches per plot, small enough to see without scrolling
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(size * n_cols, size * n_rows), squeeze=False, layout="constrained"
        )
        for ax, name in zip(axes.flat, splits):
            ml = self.models[name]
            rows = df.loc[df[ml.target].notna(), self.features + [ml.target]]
            ml.plot_calibration(rows, width=width, ax=ax, max_dot=80 * size)
            ax.set_title(name, loc="left", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_xlabel("")
            ax.set_ylabel("")
        for ax in axes.flat[len(splits):]:
            ax.set_visible(False)
        fig.supxlabel("predicted chance", fontsize=10)
        fig.supylabel("actual rate", fontsize=10)
        return fig

    # Step 5
    def predict_events(self, df):
        """Chance of every end point of the tree, one column per name in EVENTS. Each row adds up to 1."""
        missing = [name for name in TREE if name not in self.models]
        if missing:
            raise ValueError(f"train these models first: {missing}")
        p = {name: self.models[name].predict(df).to_numpy(dtype=float) for name in TREE}

        take = 1 - p["swing"]
        no_strike = take * (1 - p["called_strike"])
        contact = p["swing"] * p["contact"]
        in_play = contact * p["in_play"]
        air = in_play * p["air"]
        ground = in_play * (1 - p["air"])
        fly_or_liner = air * (1 - p["popup"])
        in_park = fly_or_liner * (1 - p["home_run"])
        infield_gb = ground * (1 - p["outfield_gb"])
        outfield_hit = in_park * p["air_hit"] + ground * p["outfield_gb"]
        xbh = outfield_hit * p["xbh"]

        out = {
            "swinging_strike": p["swing"] * (1 - p["contact"]),
            "called_strike": take * p["called_strike"],
            "ball": no_strike * (1 - p["hbp"]),
            "hbp": no_strike * p["hbp"],
            "foul": contact * (1 - p["in_play"]),
            "pop_out": air * p["popup"],
            "gb_out": infield_gb * (1 - p["infield_single"]),
            "caught": in_park * (1 - p["air_hit"]),
            "infield_single": infield_gb * p["infield_single"],
            "single": outfield_hit * (1 - p["xbh"]),
            "double": xbh * (1 - p["triple"]),
            "triple": xbh * p["triple"],
            "home_run": fly_or_liner * p["home_run"],
        }
        return pd.DataFrame(out, index=df.index)[list(EVENTS)]

    def run_value(self, events, balls, strikes):
        """Expected runs per pitch from predict_events() and the count each row was thrown in."""
        counts = pd.MultiIndex.from_arrays([np.asarray(balls, dtype=int), np.asarray(strikes, dtype=int)])
        values = RUN_VALUES.reindex(counts)[list(EVENTS.values())].to_numpy()
        return pd.Series((events[list(EVENTS)].to_numpy() * values).sum(axis=1), index=events.index, name="xrv")

    # Step 6
    def stuff_grade(self, df, ld, vs_right=0.6, batch_size=50):
        """Runs per 100 for each pitch, averaged over where and in which counts its clusters are thrown.

        ld: a location_distributions object after combine(), built from the same clusters as df.
        vs_right: weight on right-handed batters in the combined grade. PitchSim uses 0.6.
        batch_size: pitches scored at once. Lower it if you run out of memory.
        Returns stuff_rv100_vsR, stuff_rv100_vsL and stuff_rv100, indexed like df.

        Every pitch is scored at up to 11,088 location and count combinations against each batter side, so
        this is slow. Pass a sample of pitches, not whole seasons.
        """
        out = pd.DataFrame(index=df.index)
        for stand in "RL":
            parts = [
                self._stuff_batch(df.iloc[i:i + batch_size], ld, stand) for i in range(0, len(df), batch_size)
            ]
            out[f"stuff_rv100_vs{stand}"] = 100 * np.concatenate(parts) if parts else np.empty(0)
        out["stuff_rv100"] = vs_right * out["stuff_rv100_vsR"] + (1 - vs_right) * out["stuff_rv100_vsL"]
        return out

    def _stuff_batch(self, df, ld, stand):
        """Expected runs per pitch against one batter side."""
        shape = (len(COUNTS), len(GRID_X), len(GRID_Z))
        share = df[ld.clusters].to_numpy(dtype=float)
        weights = np.empty((len(df), np.prod(shape)))
        for hand in "RL":
            rows = (df["p_throws"] == hand).to_numpy()
            dist = np.stack([ld.dist[hand, stand, c].ravel() for c in ld.clusters])
            weights[rows] = share[rows] @ dist  # blend the clusters' distributions by membership

        # Skip spots the pitch is almost never thrown to. Together they are at most about 0.1% of the weight.
        pitch, cell = np.nonzero(weights > 1e-7)
        w = weights[pitch, cell]
        count, x, z = np.unravel_index(cell, shape)

        grid = df[PITCH_COLUMNS].iloc[pitch].reset_index(drop=True)
        balls_strikes = np.array(COUNTS)[count]
        grid["stand"] = stand
        grid["balls"], grid["strikes"] = balls_strikes[:, 0], balls_strikes[:, 1]
        grid["plate_x"], grid["plate_z"] = GRID_X[x], GRID_Z[z]
        grid["sz_top"], grid["sz_bot"] = self.zone
        grid = self._location_features(grid)

        xrv = self.run_value(self.predict_events(grid), grid["balls"], grid["strikes"]).to_numpy()
        total = np.bincount(pitch, weights=w * xrv, minlength=len(df))
        return total / np.bincount(pitch, weights=w, minlength=len(df))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
