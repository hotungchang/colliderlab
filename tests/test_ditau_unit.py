"""ditau 子套件的快速測試：用小的合成資料檢查公式和演算法的性質（不讀真實資料、不做長訓練）。"""
import numpy as np
import pytest
import torch

from colliderlab.ditau import analysis, features, metrics
from colliderlab.ditau.data import M_H, M_TAU, Momenta, split_events, split_momenta, vecs
from colliderlab.ditau.experiments import EXPERIMENTS, resolve_names
from colliderlab.ditau.model import MLP, predict
from colliderlab.ditau.train import train
from colliderlab.ditau.trained import ExperimentConfig, TrainedModel, load_trained, save_trained


def toy_columns(n=600, n_duplicates=40, seed=0):
    """合成的 H→ττ 資料：兩顆 τ 大致背對背，REC = GEN × 隨機縮放；前 n_duplicates 列複製成重複事件。"""
    rng = np.random.default_rng(seed)
    cols = {}
    for i in (1, 2):
        direction = rng.normal(size=(n, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        gen = direction * rng.uniform(20, 60, size=(n, 1))
        rec = gen * rng.uniform(0.4, 0.8, size=(n, 1))
        for k, axis in enumerate("xyz"):
            cols[f"gen_p{axis}{i}"] = gen[:, k]
            cols[f"rec_p{axis}{i}"] = rec[:, k]
        cols[f"gen_m{i}"] = np.full(n, M_TAU)
        cols[f"rec_m{i}"] = rng.uniform(0.1, 1.2, size=n)
    # 重複事件：GEN 完全一樣，REC 不同（同一個事件配到不同的重建候選者）
    dup = {k: np.concatenate([v, v[:n_duplicates]]) for k, v in cols.items()}
    for k in ("rec_pz1", "rec_pz2"):
        dup[k][n:] = dup[k][n:] * 1.01
    return dup


def toy_momenta(n=300, seed=1):
    cols = toy_columns(n, 0, seed)
    return split_momenta(split_events(cols), "test"), cols


# ---------- data ----------

def test_split_sizes_and_no_group_is_split():
    data = split_events(toy_columns())
    sizes = {k: len(v) for k, v in data.index.items()}
    assert sum(sizes.values()) == data.n_events
    assert sizes["train"] / data.n_events == pytest.approx(0.70, abs=0.03)
    assert sizes["val"] / data.n_events == pytest.approx(0.15, abs=0.03)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(data.group[data.index[a]]) & set(data.group[data.index[b]])


def test_split_covers_every_event_exactly_once():
    data = split_events(toy_columns())
    all_idx = np.concatenate(list(data.index.values()))
    assert np.array_equal(np.sort(all_idx), np.arange(data.n_events))


def test_split_is_reproducible_and_depends_on_seed():
    cols = toy_columns()
    a, b, c = split_events(cols), split_events(cols), split_events(cols, seed=1)
    assert all(np.array_equal(a.index[k], b.index[k]) for k in a.index)
    assert not np.array_equal(a.index["train"], c.index["train"])


def test_duplicate_events_form_groups_of_two():
    data = split_events(toy_columns(n=600, n_duplicates=40))
    assert int((data.group_size > 1).sum()) == 40
    assert data.group_size.max() == 2


def test_vecs_stacks_components():
    cols = toy_columns(10, 0)
    p, m = vecs(cols, "rec", 2)
    assert p.shape == (10, 3)
    assert np.array_equal(p[:, 1], cols["rec_py2"]) and np.array_equal(m, cols["rec_m2"])


# ---------- metrics ----------

def test_tau_pair_mass_back_to_back_is_twice_the_energy():
    p = np.array([[0.0, 62.0, 0.0]])
    energy = np.sqrt(62.0**2 + M_TAU**2)
    assert metrics.tau_pair_mass(p, -p)[0] == pytest.approx(2 * energy)


def test_summarize_gaussian_sample():
    m = np.random.default_rng(0).normal(125.0, 5.0, size=200_000)
    s = metrics.summarize(m)
    assert s["mean"] == pytest.approx(125.0, abs=0.05)
    assert s["rms"] == pytest.approx(5.0, abs=0.05)
    assert s["s68"] == pytest.approx(5.0, abs=0.1)  # 高斯分佈的 σ68 就是 σ
    assert s["rel"] == pytest.approx(s["rms"] / s["mean"])


def test_tau_resolution_is_zero_for_exact_momenta():
    g = np.random.default_rng(0).normal(size=(50, 3)) * 30
    res = metrics.tau_resolution(g, 2 * g, g, 2 * g)
    assert res == {"p_rms": 0.0, "p_s68": 0.0}


def test_tau_resolution_constant_bias_has_zero_width():
    g = np.random.default_rng(0).normal(size=(50, 3)) * 30
    assert metrics.tau_resolution(1.2 * g, 1.2 * g, g, g)["p_rms"] == pytest.approx(0.0, abs=1e-12)


# ---------- features / targets / decode ----------

def test_local_frame_is_orthonormal_right_handed():
    p = np.random.default_rng(0).normal(size=(100, 3)) * 20
    u, e1, e2 = features.local_frame(p)
    for a, b in ((u, e1), (u, e2), (e1, e2)):
        assert np.abs((a * b).sum(1)).max() < 1e-12
    for v in (u, e1, e2):
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.allclose(np.cross(e1, e2), u)


@pytest.mark.parametrize("kind", ["ratio", "log"])
def test_decode_inverts_magnitude_targets(kind):
    mom, _ = toy_momenta()
    t = features.targets(mom.r1, mom.r2, mom.g1, mom.g2, kind)
    pc1, pc2 = features.decode(t, mom.r1, mom.r2, kind)
    # REC 和 GEN 同方向，所以只修大小就能完全還原 GEN
    assert np.allclose(pc1, mom.g1) and np.allclose(pc2, mom.g2)


def test_decode_inverts_local3d_targets_when_not_clipped():
    rng = np.random.default_rng(3)
    r = rng.normal(size=(200, 3)) * 30
    u, e1, e2 = features.local_frame(r)
    tilt1, tilt2 = rng.uniform(-0.05, 0.05, 200), rng.uniform(-0.05, 0.05, 200)
    g = rng.uniform(20, 50, 200)[:, None] * (u + tilt1[:, None] * e1 + tilt2[:, None] * e2)
    t = features.targets(r, r, g, g, "local3d")
    pc1, _ = features.decode(t, r, r, "local3d")
    assert np.allclose(pc1, g)


def test_local3d_target_is_clipped_for_wrong_direction():
    r = np.array([[3.0, 0.0, 10.0]])
    g = np.array([[30.0, 0.0, -9.0]])  # GEN 和 REC 垂直（內積 0）：沿 REC 的分量是 0
    t = features.targets(r, r, g, g, "local3d")
    assert np.abs(t[0, [1, 2]]).max() <= 0.1 + 1e-15


def test_phys_features_are_invariant_under_rotation_about_beam():
    mom, _ = toy_momenta()
    phi = 0.7
    rot = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    a = features.features(mom.r1, mom.rm1, mom.r2, mom.rm2, "phys")
    b = features.features(mom.r1 @ rot.T, mom.rm1, mom.r2 @ rot.T, mom.rm2, "phys")
    assert a.shape[1] == 13
    assert np.allclose(a, b)
    raw = features.features(mom.r1, mom.rm1, mom.r2, mom.rm2, "raw6")
    assert not np.allclose(raw, features.features(mom.r1 @ rot.T, mom.rm1, mom.r2 @ rot.T, mom.rm2, "raw6"))


def test_feature_counts():
    mom, _ = toy_momenta()
    shapes = {k: features.features(mom.r1, mom.rm1, mom.r2, mom.rm2, k).shape[1] for k in ("raw6", "raw8", "phys")}
    assert shapes == {"raw6": 6, "raw8": 8, "phys": 13}


# ---------- model / train ----------

def test_mlp_parameter_count_of_e0():
    assert sum(p.numel() for p in MLP(6, [64], 2).parameters()) == 578  # (6+1)·64 + (64+1)·2


def test_train_fits_a_linear_function_and_keeps_best_epoch():
    """學得會線性函數，而且 hist["best_epoch"] 指向 validation loss 最低的 epoch（這裡沒有直接檢查留下來的權重）。"""
    torch.manual_seed(0)
    x = np.random.default_rng(0).normal(size=(2000, 3))
    y = x @ np.array([[1.0], [-2.0], [0.5]])
    model, hist = train(MLP(3, [16], 1), x[:1500], y[:1500], x[1500:], y[1500:], epochs=40, batch=64, lr=1e-2)
    assert hist["val"][-1] < 0.05 * np.var(y)
    assert hist["best_epoch"] == int(np.argmin(hist["val"])) + 1
    assert np.abs(predict(model, x[1500:]) - y[1500:]).mean() < 0.2


def test_train_is_bit_reproducible_with_same_seed():
    x = np.random.default_rng(0).normal(size=(500, 3))
    y = x[:, :1] ** 2

    def once():
        torch.manual_seed(5)
        model, _ = train(MLP(3, [8], 1, dropout=0.1), x[:400], y[:400], x[400:], y[400:], epochs=5, batch=50, lr=1e-2)
        return predict(model, x[400:])

    assert np.array_equal(once(), once())


def test_early_stopping_stops_before_all_epochs():
    torch.manual_seed(0)
    x = np.random.default_rng(1).normal(size=(300, 2))
    y = np.random.default_rng(2).normal(size=(300, 1))  # 純雜訊：validation loss 不會一直進步
    _, hist = train(MLP(2, [64, 64], 1), x[:200], y[:200], x[200:], y[200:], epochs=200, batch=20, lr=1e-2,
                    patience=5)
    assert len(hist["val"]) < 200


# ---------- trained model save / load ----------

def test_save_and_load_trained_gives_identical_predictions(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    torch.manual_seed(0)
    cfg = ExperimentConfig(feat="phys", targ="log", std=True, hidden=(8, 8), act="silu", epochs=1, batch=8,
                           lr=1e-3, dropout=0.2)
    mom, _ = toy_momenta()
    x, y = features.dataset(mom, cfg.feat, cfg.targ)
    trained = TrainedModel(cfg, MLP(x.shape[1], [8, 8], y.shape[1], "silu", 0.2),
                           x.mean(0), x.std(0), y.mean(0), y.std(0))
    path = save_trained("E5 log-ratio target", trained)
    assert path.name == "E5.pt"
    loaded = load_trained("E5")
    before = trained.mass(mom.r1, mom.rm1, mom.r2, mom.rm2)
    assert np.array_equal(before, loaded.mass(mom.r1, mom.rm1, mom.r2, mom.rm2))
    assert np.array_equal(before, load_trained("E5 log-ratio target").mass(mom.r1, mom.rm1, mom.r2, mom.rm2))


def test_load_trained_missing_file_explains(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="python -m colliderlab ditau"):
        load_trained("E3")


# ---------- experiments / analysis ----------

def test_resolve_names():
    assert resolve_names(None) == list(EXPERIMENTS)
    assert resolve_names(["E3", "E0"]) == ["E0 Baseline (notebook)", "E3 physics features"]
    with pytest.raises(ValueError):
        resolve_names(["E9"])


def test_perfect_regression_is_exact_when_rec_and_gen_share_directions():
    mom, _ = toy_momenta()
    ceiling, masses = analysis.perfect_regression(mom)
    # REC 和 GEN 同方向：只修大小就是完美，M(ττ) 等於 GEN 的 M(ττ)
    assert np.allclose(masses["ratio"], metrics.tau_pair_mass(mom.g1, mom.g2))
    assert ceiling["log"] == ceiling["ratio"]


def test_no_network_prior_puts_every_event_at_125_gev():
    mom, _ = toy_momenta()
    # 動量很大時 τ 質量可以忽略，M 對動量一次齊次，所以乘 125/M_vis 之後每個事件都是 125 GeV
    big = Momenta(100 * mom.r1, mom.rm1, 100 * mom.r2, mom.rm2, mom.g1, mom.g2)
    s = analysis.no_network_prior(big)
    assert s["mean"] == pytest.approx(M_H, rel=1e-3)
    assert s["rms"] < 1.0


def test_bootstrap_interval_contains_true_width_and_is_paired():
    rng = np.random.default_rng(0)
    a, b = rng.normal(125, 5, 4000), rng.normal(125, 10, 4000)
    boot = analysis.bootstrap_widths({"a": a, "b": b}, n_boot=200)
    ci = analysis.width_intervals(boot)
    assert ci["a"]["rms"][0] < 5 < ci["a"]["rms"][1]
    assert ci["b"]["rms"][0] < 10 < ci["b"]["rms"][1]
    diff = analysis.paired_differences(boot, {"a": a, "b": b}, [("a", "b")])["a - b"]
    assert diff["rms_ci"][1] < 0  # a 明顯比 b 窄：差的區間不含 0
    assert diff["rms"] == pytest.approx(a.std() - b.std())


def test_bootstrap_is_reproducible():
    m = {"x": np.random.default_rng(0).normal(size=500)}
    assert np.array_equal(analysis.bootstrap_widths(m, 20)["x"], analysis.bootstrap_widths(m, 20)["x"])


def test_angle_of_perpendicular_and_parallel_vectors():
    a = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    b = np.array([[0, 2.0, 0], [3.0, 0, 0]])
    assert np.allclose(analysis.angle(a, b), [np.pi / 2, 0.0])


def test_comparison_pairs_skip_missing_experiments():
    pairs = analysis.comparison_pairs(["E3 physics features", "E6 3-direction correction"])
    assert pairs == [("E3 physics features", analysis.EXACT_MAGNITUDE),
                     ("E6 3-direction correction", analysis.EXACT_3DIR)]


def test_train_experiment_seed_changes_only_the_network():
    """同一個 seed 結果逐位元一樣；換 seed 網路的初始值不同，結果就不同（標準化常數不受 seed 影響）。"""
    from colliderlab.ditau.experiments import train_experiment

    mom, _ = toy_momenta()
    cfg = ExperimentConfig(feat="raw6", targ="ratio", std=True, hidden=(8,), act="relu", epochs=2, batch=32, lr=1e-3)

    def mass(seed):
        trained, _ = train_experiment(cfg, mom, mom, seed)
        return trained.mass(mom.r1, mom.rm1, mom.r2, mom.rm2), trained.xm

    (a, xa), (b, _), (c, xc) = mass(0), mass(0), mass(1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c) and np.array_equal(xa, xc)


def test_cli_registers_ditau_subcommand():
    from colliderlab.cli import build_parser

    args = build_parser().parse_args(["ditau", "--experiments", "E0", "E3"])
    assert args.experiments == ["E0", "E3"] and callable(args.func) and not args.skip_seeds
    assert build_parser().parse_args(["ditau", "--skip-seeds"]).skip_seeds


def test_momenta_dataclass_fields():
    mom, _ = toy_momenta()
    assert isinstance(mom, Momenta) and mom.r1.shape[1] == 3
