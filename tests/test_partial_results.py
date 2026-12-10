"""只跑一部分的指令不能動到完整執行寫進 results/ 的檔案。

規則：ditau --experiments、jets --models、dimuon --region 的所有輸出都寫到「結果資料夾/partial/」。
測試做法：在暫存資料夾放一組「完整結果」的假檔案（JSON、PNG、訓練記錄、cache），
執行指令前後對 partial/ 以外的每個檔案算 sha256，要一模一樣（沒有新增、修改、刪除）。
真的在跑訓練或擬合的測試標成 slow。
"""
import hashlib
import os
import shutil

import pytest

from conftest import REFERENCE_DIR


def snapshot(folder) -> dict[str, str]:
    """{相對路徑: sha256}，不含 partial/ 底下的檔案。"""
    result = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and relative.parts[0] != "partial":
            result[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def make_full_results(folder) -> None:
    """放一組假的完整結果：每種會被完整執行寫進 results/ 的檔案各一個。"""
    (folder / "task2_cache").mkdir(parents=True)
    for name in ("task1_results.json", "task2_results.json", "task3_results.json", "task1_fit_z.png",
                 "task2_rms_bars.png", "task2_loss_curves.png", "task3_roc.png", "task2_training_log.txt",
                 "task3_training_log.txt", "task2_cache/E0.pt"):
        (folder / name).write_bytes(f"full run: {name}".encode())


@pytest.fixture
def full_results(tmp_path, monkeypatch):
    """暫存的「完整結果」資料夾，COLLIDERLAB_RESULTS 指向它。"""
    monkeypatch.setenv("COLLIDERLAB_RESULTS", str(tmp_path))
    make_full_results(tmp_path)
    return tmp_path


def run_cli(*argv) -> int:
    from colliderlab.cli import main

    return main(list(argv))


def test_partial_results_redirects_and_restores(full_results):
    from colliderlab.paths import partial_results, results_dir

    with partial_results(True) as full:
        assert full == full_results
        assert results_dir() == full_results / "partial"
    assert results_dir() == full_results
    with partial_results(False):
        assert results_dir() == full_results


def test_partial_results_restores_after_error(full_results):
    from colliderlab.paths import partial_results, results_dir

    with pytest.raises(RuntimeError):
        with partial_results(True):
            raise RuntimeError("boom")
    assert os.environ["COLLIDERLAB_RESULTS"] == str(full_results)
    assert results_dir() == full_results


def test_snapshot_notices_a_changed_file(full_results):
    """snapshot 本身要抓得到新增、修改、刪除（不然下面的測試沒有意義）；partial/ 底下的變動不算。"""
    before = snapshot(full_results)
    (full_results / "partial").mkdir()
    (full_results / "partial" / "x.png").write_bytes(b"x")
    assert snapshot(full_results) == before
    (full_results / "task2_rms_bars.png").write_bytes(b"changed")
    assert snapshot(full_results) != before
    (full_results / "task2_rms_bars.png").unlink()
    assert snapshot(full_results).keys() != before.keys()


@pytest.mark.slow
def test_ditau_partial_run_leaves_full_results_alone(full_results):
    """ditau --experiments E0（約 30 秒）：partial/ 有新檔案，其他檔案的雜湊不變。"""
    before = snapshot(full_results)
    assert run_cli("ditau", "--experiments", "E0") == 0
    assert snapshot(full_results) == before
    partial = full_results / "partial"
    for name in ("task2_results.json", "task2_rms_bars.png", "task2_loss_curves.png", "task2_training_log.txt",
                 "task2_cache/E0.pt"):
        assert (partial / name).exists(), name


@pytest.mark.slow
def test_jets_partial_run_leaves_full_results_alone(full_results):
    """jets --models M0：完整 cache（這裡用 reference 的）只被讀，不被改；結果和圖在 partial/。"""
    shutil.copytree(REFERENCE_DIR / "task3_cache", full_results / "task3_cache")
    before = snapshot(full_results)
    assert run_cli("jets", "--models", "M0") == 0
    assert snapshot(full_results) == before
    partial = full_results / "partial"
    for name in ("task3_results.json", "task3_roc.png", "task3_training_log.txt", "task3_cache/M0.json"):
        assert (partial / name).exists(), name


@pytest.mark.slow
def test_dimuon_region_run_leaves_full_results_alone(full_results):
    """dimuon --region z：圖存到 partial/，不蓋掉 results/task1_fit_z.png。"""
    before = snapshot(full_results)
    assert run_cli("dimuon", "--region", "z") == 0
    assert snapshot(full_results) == before
    assert (full_results / "partial" / "task1_fit_z.png").exists()
