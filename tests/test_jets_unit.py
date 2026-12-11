"""jets 子套件的快速測試：用小的合成資料檢查每一步的物理和數學性質（不讀真實資料、不訓練大網路）。"""
import numpy as np
import pytest
import torch

from colliderlab.jets import data as jd
from colliderlab.jets import evaluate as ev
from colliderlab.jets import explore, images, models, particles, physics
from colliderlab.jets.inputs import ModelInputs, make_inputs
from colliderlab.jets.registry import ModelSpec, find_spec
from colliderlab.jets.train import TrainContext, count_parameters, fit, flip


def make_raw(n_jets: int, rng, spread: float = 0.05, n_min: int = 4, n_max: int = 30) -> dict:
    """合成一個檔案：n_jets 個噴流，每個有 n_min–n_max 個粒子，都在同一個方向附近（所以全部落在影像裡）。"""
    counts = rng.integers(n_min, n_max + 1, n_jets)
    ids = np.repeat(np.arange(n_jets), counts)
    n = len(ids)
    px = 50 + spread * 50 * rng.standard_normal(n)
    py = spread * 50 * rng.standard_normal(n)
    pz = 20 + spread * 50 * rng.standard_normal(n)
    return {"id": ids.astype(np.float32), "code": rng.integers(0, 8, n).astype(np.float32),
            "px": px.astype(np.float32), "py": py.astype(np.float32), "pz": pz.astype(np.float32)}


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    return jd.build_jet_data(make_raw(40, rng), make_raw(40, rng))


# ---------- data.py ----------

def test_jet_mass_of_two_massless_particles_at_90_degrees():
    # 兩個沒有質量的粒子，各帶 45 GeV、夾角 90°：M² = 2E₁E₂(1 − cos θ) = 2·45²，所以 M = 45√2
    raw = {"id": np.array([0, 0], np.float32), "code": np.array([7, 7], np.float32),
           "px": np.array([45, 0], np.float32), "py": np.array([0, 45], np.float32), "pz": np.zeros(2, np.float32)}
    data = jd.build_jet_data(raw, raw)
    assert data.jmass[0] == pytest.approx(45 * np.sqrt(2))
    assert data.jenergy[0] == pytest.approx(90.0)
    assert data.jpt[0] == pytest.approx(45 * np.sqrt(2))


def test_pt_fractions_sum_to_scalar_over_vector_pt_and_are_at_least_one(toy):
    # Σz = (Σ pTᵢ) / |Σ p⃗Tᵢ| ≥ 1（三角不等式）；粒子越集中在同一個方向越接近 1
    total = np.bincount(toy.jet, toy.z, toy.n_jets)
    assert np.allclose(total, np.bincount(toy.jet, toy.pt, toy.n_jets) / toy.jpt)
    assert np.all(total >= 1 - 1e-12) and np.all(total < 1.2)


def test_delta_phi_is_wrapped_and_labels_follow_files(toy):
    assert toy.dphi.min() >= -np.pi and toy.dphi.max() < np.pi
    assert toy.labels.tolist() == [1] * 40 + [0] * 40
    assert toy.start[1] == np.sum(toy.jet == 0)


def test_charge_and_particle_type_tables():
    code = np.arange(8)
    assert jd.particle_charge(code).tolist() == [0, -1, 1, -1, 1, -1, 1, 0]
    assert jd.particle_type(code).tolist() == [0, 1, 1, 2, 2, 3, 3, 4]


def test_split_is_70_15_15_disjoint_balanced_and_reproducible():
    labels = np.r_[np.ones(1000, np.int64), np.zeros(1000, np.int64)]
    a, b = jd.split_jets(labels, n_small=100), jd.split_jets(labels, n_small=100)
    assert (len(a.train), len(a.val), len(a.test)) == (1400, 300, 300)
    assert len(set(a.train) | set(a.val) | set(a.test)) == 2000
    assert labels[a.test].mean() == 0.5 and labels[a.train_small].mean() == 0.5
    assert set(a.train_small) <= set(a.train)
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("train", "val", "test", "train_small"))


# ---------- physics.py ----------

def test_global_features_counts_and_girth(toy):
    g = physics.global_features(toy)
    assert g.shape == (80, physics.N_GLOBAL)
    first = toy.jet == 0
    assert g[0, physics.COL_N_PARTICLES] == first.sum()
    assert g[0, 3] == np.sum(toy.charge[first] != 0)
    assert g[0, 9] == pytest.approx(np.sum(toy.z[first] * toy.dr[first]))
    assert g[0, 8] == pytest.approx(toy.z[first].max())


def test_lepton_score_ranks_by_count_then_by_pt_fraction():
    features = np.zeros((3, physics.N_GLOBAL))
    features[:, physics.COL_N_ELECTRONS] = [0, 1, 1]
    features[:, physics.COL_LEPTON_FRACTION] = [0.9, 0.1, 0.2]
    s = physics.lepton_score(features, np.arange(3))
    assert s[2] > s[1] > s[0]


def test_standardize_uses_train_jets_only():
    x = np.arange(20.0).reshape(10, 2)
    z = physics.standardize(x, np.arange(5))
    assert z.dtype == np.float32
    assert np.allclose(z[:5].mean(0), 0, atol=1e-6) and np.allclose(z[:5].std(0), 1, atol=1e-6)


# ---------- images.py ----------

def test_pixel_matches_numpy_histogram_bins():
    v = np.random.default_rng(0).uniform(-0.4, 0.4, 500)
    v[0] = 0.4  # 最右邊的邊界算在最後一格
    expected = np.histogram2d(v, np.zeros_like(v), bins=32, range=[[-0.4, 0.4]] * 2)[0].sum(1)
    assert np.array_equal(np.bincount(images.pixel(v), minlength=32), expected)


def test_image_conserves_total_pt_fraction(toy):
    one, five = images.standard_channels(toy)
    img = images.build_images(toy, images.PixelMap(toy), one)
    assert img.shape == (80, 1, 32, 32)
    # 所有粒子都在方框裡 → 影像的總和 = Σ z（沒有任何 pT 掉在影像外面或被算兩次）
    assert np.allclose(img.sum((1, 2, 3)), np.bincount(toy.jet, toy.z, toy.n_jets), atol=1e-5)
    img5 = images.build_images(toy, images.PixelMap(toy), five)
    assert np.allclose(img5[:, :4].sum(1), img[:, 0], atol=1e-6)  # 帶電強子 + 光子 + 中性強子 + 輕子 = 全部
    assert np.allclose(img5[:, 4].sum((1, 2)), np.bincount(toy.jet, toy.charge != 0, toy.n_jets))


def test_fast_image_equals_original_image(toy):
    img = images.build_images(toy, images.PixelMap(toy), images.standard_channels(toy)[0])
    assert images.image_check_max_diff(toy, img, n_check=20) < 1e-6


def test_box_fraction_is_one_when_everything_is_inside(toy):
    f = images.box_fraction(toy, toy.labels, np.arange(80))
    assert f["hbb"] == pytest.approx(1.0) and f["q"] == pytest.approx(1.0)


# ---------- particles.py ----------

def test_particles_sorted_by_pt_and_masked(toy):
    order, rank = particles.sort_particles(toy)
    first = order[toy.jet[order] == 0]
    assert np.all(np.diff(toy.pt[first]) <= 0)
    assert rank[toy.jet[order] == 0].tolist() == list(range(len(first)))
    part, mask, _, _ = particles.particle_arrays(toy, np.arange(80), order, rank)
    assert part.shape == (80, particles.N_MAX, particles.N_PARTICLE_FEATURES)
    assert mask[0].sum() == len(first)
    assert np.all(part[0, len(first):] == 0)  # 補的粒子全是 0
    top = particles.top_particles(toy, order, rank)
    assert top.shape == (80, particles.N_TOP_FEATURES)
    assert top[0, 0] == pytest.approx(toy.z[first[0]])  # 第一個粒子的 z 是最硬的那個


# ---------- models.py ----------

def test_parameter_counts():
    """NotebookCNN 的參數個數和老師的 notebook 裡的 CNN 一樣；TagCNN、PFN 是自己設計的網路，這裡固定它們的大小。"""
    assert count_parameters(models.NotebookCNN()) == 524_802
    assert count_parameters(models.TagCNN(1)) == 191_858
    assert count_parameters(models.PFN(13, 11)) == 69_506


def test_pfn_ignores_particle_order_and_masked_particles():
    torch.manual_seed(0)
    net = models.PFN(13, 11).eval()
    x, g = torch.randn(4, 96, 13), torch.randn(4, 11)
    mask = (torch.rand(4, 96) < 0.4).float()
    out = net(x, mask, g)
    perm = torch.randperm(96)
    assert torch.allclose(out, net(x[:, perm], mask[:, perm], g), atol=1e-5)
    x2 = x.clone()
    x2[mask == 0] += 100.0  # 補的粒子是什麼都不影響結果
    assert torch.allclose(out, net(x2, mask, g), atol=1e-4)


def test_flip_reverses_axes_and_keeps_other_inputs():
    torch.manual_seed(3)
    x, g = torch.arange(16.0).reshape(1, 1, 4, 4), torch.ones(1, 2)
    seen = set()
    for _ in range(40):
        out, g_out = flip((x, g))
        assert g_out is g
        candidates = {"none": x, "eta": x.flip(2), "phi": x.flip(3), "both": x.flip(2).flip(3)}
        seen.add(next(k for k, v in candidates.items() if torch.equal(v, out)))
    assert seen == {"none", "eta", "phi", "both"}


# ---------- evaluate.py ----------

def test_auc_of_perfect_reversed_and_random_classifier():
    labels = np.r_[np.ones(500), np.zeros(500)].astype(int)
    perfect = labels + 0.1 * np.random.default_rng(0).random(1000)
    assert ev.auc_score(labels, perfect) == 1.0
    assert ev.auc_score(labels, -perfect) == 0.0
    assert ev.auc_score(labels, np.random.default_rng(1).random(1000)) == pytest.approx(0.5, abs=0.05)


def test_accuracy_is_nan_for_scores_that_are_not_probabilities():
    labels = np.array([1, 1, 0, 0])
    assert ev.accuracy(labels, np.array([0.9, 0.4, 0.2, 0.6])) == 0.5
    assert np.isnan(ev.accuracy(labels, np.array([90.0, 40.0, 20.0, 60.0])))


def test_bootstrap_error_shrinks_like_one_over_sqrt_n():
    rng = np.random.default_rng(5)

    def error(n):
        labels = rng.integers(0, 2, n)
        score = labels + rng.standard_normal(n)  # 兩類相差 1σ → AUC ≈ 0.76
        return ev.auc_error95(labels, score, ev.bootstrap_indices(n, n_boot=200))

    small, large = error(400), error(3600)
    assert large < small
    assert small / large == pytest.approx(3.0, rel=0.35)


def test_notebook_formula_exceeds_one_for_a_good_classifier():
    labels = np.r_[np.ones(100), np.zeros(100)].astype(int)
    p = np.r_[np.full(100, 0.99), np.full(100, 0.01)]
    assert ev.auc_score(labels, p) == 1.0 and ev.notebook_auc_formula(labels, p) > 1.5


# ---------- explore.py ----------

def test_jet_image_matches_batch_images_for_every_channel(toy):
    pixels = images.PixelMap(toy)
    one, five = images.standard_channels(toy)
    batch1, batch5 = images.build_images(toy, pixels, one), images.build_images(toy, pixels, five)
    for jet_id in (0, 7, 79):
        assert np.array_equal(explore.jet_image(toy, jet_id), batch1[jet_id, 0])
        for c, name in enumerate(images.CHANNEL_NAMES_5):
            assert np.array_equal(explore.jet_image(toy, jet_id, name), batch5[jet_id, c])
    with pytest.raises(KeyError):
        explore.jet_image(toy, 0, "no such channel")


def test_jet_particles_table(toy):
    table = explore.jet_particles(toy, 3)
    assert len(table) == np.sum(toy.jet == 3)
    z = [row["z"] for row in table]
    assert z == sorted(z, reverse=True) and sum(z) == pytest.approx(np.sum(toy.z[toy.jet == 3]))
    assert set(table[0]) == {"type", "z", "deta", "dphi", "charge"}


def test_particle_range_rejects_jet_ids_out_of_range(toy):
    for bad in (-1, toy.n_jets):
        with pytest.raises(IndexError):
            explore.particle_range(toy, bad)
    assert len(explore.particle_range(toy, toy.n_jets - 1)) == np.sum(toy.jet == toy.n_jets - 1)


def test_working_point_on_a_known_example():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.05])
    wp = explore.working_point(scores, labels, 0.5)
    assert wp == {"signal_efficiency": 0.75, "background_efficiency": 0.25, "background_rejection": 4.0}
    assert explore.working_point(scores, labels, 0.99)["background_rejection"] == float("inf")


def test_find_spec_accepts_short_and_full_names():
    assert find_spec("M3") is find_spec("M3 Deeper CNN, 5 channels")
    with pytest.raises(KeyError):
        find_spec("M9")


# ---------- train.py：cache ----------

def tiny_context(tmp_path, lines):
    rng = np.random.default_rng(0)
    n = 300
    labels = (rng.random(n) < 0.5).astype(np.int64)
    top = rng.standard_normal((n, particles.N_TOP_FEATURES)).astype(np.float32)
    top += 1.0 * labels[:, None]  # 讓 signal 好分
    inputs = ModelInputs(img1=None, img5=None, g_std=None, top=top, part=None, mask=None)
    ids = np.arange(n)
    split = jd.Split(train=ids[:200], val=ids[200:250], test=ids[250:], train_small=ids[:100])
    return TrainContext(inputs, labels, split, tmp_path / "cache", lines.append)


def tiny_spec(epochs=3):
    return ModelSpec("MX tiny MLP", lambda: models.MLP(particles.N_TOP_FEATURES, (8,)), "top10", "train", epochs, 32,
                     lr=1e-2)


def test_fit_trains_then_reads_cache_and_retrains_when_settings_change(tmp_path):
    lines = []
    ctx = tiny_context(tmp_path, lines)
    first = fit(tiny_spec(), ctx)
    assert first.result["auc"] > 0.8 and len(first.hist["val"]) == 3
    assert sorted(p.name for p in ctx.cache_dir.iterdir()) == ["MX.json", "MX.pt", "MX_scores.npy"]
    second = fit(tiny_spec(), ctx)  # 設定一樣 → 讀 cache
    assert "loaded from" in lines[-1]
    assert np.array_equal(first.scores, second.scores) and second.result["auc"] == first.result["auc"]
    third = fit(tiny_spec(epochs=2), ctx)  # 設定不一樣 → 重訓
    assert len(third.hist["val"]) == 2 and any("different settings" in s for s in lines)


def test_fit_retrains_when_a_cache_file_is_missing(tmp_path):
    lines = []
    ctx = tiny_context(tmp_path, lines)
    first = fit(tiny_spec(), ctx)
    (ctx.cache_dir / "MX.pt").unlink()  # 少一個檔：不能丟 FileNotFoundError，要重訓
    second = fit(tiny_spec(), ctx)
    assert not any("loaded from" in s for s in lines)
    assert sorted(p.name for p in ctx.cache_dir.iterdir()) == ["MX.json", "MX.pt", "MX_scores.npy"]
    assert np.array_equal(first.scores, second.scores)  # 重訓的結果和第一次逐位元一樣


def test_training_is_reproducible_bit_for_bit(tmp_path):
    a = fit(tiny_spec(), tiny_context(tmp_path / "a", []))
    b = fit(tiny_spec(), tiny_context(tmp_path / "b", []))
    assert np.array_equal(a.scores, b.scores)


def test_make_inputs_rejects_unknown_kind():
    with pytest.raises(ValueError):
        make_inputs("nope", np.arange(2), None)
