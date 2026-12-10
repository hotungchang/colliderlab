"""三個示範 notebook 從頭執行一次，沒有任何 cell 出錯（慢測試，要加 -m slow）。

做法：把 notebook 讀進記憶體、用 nbclient 在 notebooks/ 資料夾當工作目錄執行，所以裡面的
sys.path.insert(0, "..") 找得到套件和資料；執行結果不寫回檔案（repo 裡的 .ipynb 不會被改）。
notebook 只能讀 results/，所以執行前後也檢查 results/ 的每個檔案都沒變。
"""
import hashlib

import nbformat
import pytest

from conftest import REPO_ROOT

NOTEBOOK_DIR = REPO_ROOT / "notebooks"
NOTEBOOKS = ["01_dimuon.ipynb", "02_ditau.ipynb", "03_jets.ipynb"]


def snapshot(folder) -> dict[str, str]:
    """{相對路徑: sha256}，results/ 裡所有的檔案。"""
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.mark.slow
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs_from_scratch(name):
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK_DIR / name, as_version=4)
    assert nb.metadata.kernelspec.name == "python3"
    results = REPO_ROOT / "results"
    before = snapshot(results)
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK_DIR)}})
    client.execute()  # 任何 cell 出錯會丟 CellExecutionError
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors
    assert snapshot(results) == before
