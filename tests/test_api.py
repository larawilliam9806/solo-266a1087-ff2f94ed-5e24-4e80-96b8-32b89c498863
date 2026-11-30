"""Flask API 端到端测试。"""

import json


def test_full_api_flow(client):
    # 创建两个共享前缀的分支
    resp = client.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5], "count": 2})
    assert resp.status_code == 201
    data = resp.get_json()
    assert len(data["created"]) == 2
    assert data["state"]["cache"]["used_pages"] == 2

    # 分支 1 追加
    resp = client.post("/api/branches/1/append", json={"token_ids": [6, 7]})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["branch"]["tokens"] == [1, 2, 3, 4, 5, 6, 7]
    assert "next_token_id" in body["branch"]["prediction"]

    # 等价性校验
    resp = client.post("/api/branches/1/verify")
    assert resp.status_code == 200
    assert resp.get_json()["consistent"] is True

    # 状态查询
    state = client.get("/api/state").get_json()
    assert state["config"]["page_size"] == 4
    assert len(state["cache"]["frames"]) == state["config"]["max_pages"]

    # 关闭分支
    resp = client.delete("/api/branches/1")
    assert resp.status_code == 200
    assert resp.get_json()["result"]["closed_branch"] == 1

    # 重置
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    assert resp.get_json()["state"]["cache"]["used_pages"] == 0


def test_api_insufficient_pages_returns_409_and_preserves_branch(app, client):
    # 用独立的小缓存引擎重建应用
    from app.config import AppConfig
    from app.engine import InferenceEngine
    from app.web import create_app
    from app.model import TinyConfig

    cfg = TinyConfig(vocab_size=32, dim=24, n_layers=2, n_heads=2,
                     mlp_hidden=32, max_pos=128, seed=777)
    small_app = create_app(engine=InferenceEngine(cfg, page_size=4, max_pages=3))
    c = small_app.test_client()

    assert c.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5]}).status_code == 201
    resp = c.post("/api/branches/1/append", json={"token_ids": list(range(6, 14))})
    assert resp.status_code == 409
    err = resp.get_json()
    assert err["error"] == "insufficient_pages"
    assert err["required"] > err["available"]

    state = c.get("/api/state").get_json()
    b = state["branches"][0]
    assert b["tokens"] == [1, 2, 3, 4, 5]
    assert b["last_refused"] is not None


def test_api_validation_errors(app, client):
    resp = client.post("/api/branches", json={"prompt_ids": [], "count": 1})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "bad_request"

    resp = client.post("/api/branches", json={"prompt_ids": [999], "count": 1})
    assert resp.status_code == 400

    resp = client.delete("/api/branches/42")
    assert resp.status_code == 404


def test_index_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "分页 KV".encode() in resp.data


def test_swap_out_and_in_api_flow(client):
    # 两个共享前缀分支
    resp = client.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5], "count": 2})
    assert resp.status_code == 201
    client.post("/api/branches/1/append", json={"token_ids": [6, 7]})

    # 换出分支 1
    resp = client.post("/api/branches/1/swap-out")
    assert resp.status_code == 200
    body = resp.get_json()
    view = body["branch"]
    assert view["status"] == "swapped"
    assert view["swap"]["swapped"] is True
    assert view["tokens"] == [1, 2, 3, 4, 5, 6, 7]  # 序列保留
    assert "next_token_id" in view["prediction"]    # 预测保留
    assert body["state"]["cache"]["free_pages"] >= 1

    # 换出期间追加被拒（400）
    resp = client.post("/api/branches/1/append", json={"token_ids": [8]})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "bad_request"

    # 恢复
    resp = client.post("/api/branches/1/swap-in")
    assert resp.status_code == 200
    view = resp.get_json()["branch"]
    assert view["status"] == "active"
    assert "reused_resident_pages" in view["swap_in"]

    # 恢复后续写正常，且与从头推理一致
    resp = client.post("/api/branches/1/append", json={"token_ids": [8, 9]})
    assert resp.status_code == 200
    assert resp.get_json()["branch"]["tokens"] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    resp = client.post("/api/branches/1/verify")
    assert resp.get_json()["consistent"] is True


def test_swap_in_insufficient_pages_returns_409_and_keeps_swapped(app, client, tmp_path):
    from app.config import AppConfig
    from app.engine import InferenceEngine
    from app.web import create_app
    from app.model import TinyConfig

    cfg = TinyConfig(vocab_size=32, dim=24, n_layers=2, n_heads=2,
                     mlp_hidden=32, max_pos=128, seed=777)
    small = create_app(engine=InferenceEngine(
        cfg, page_size=4, max_pages=3, swap_dir=str(tmp_path / "swap")))
    c = small.test_client()

    c.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5]})  # 2 帧
    resp = c.post("/api/branches/1/swap-out")
    assert resp.status_code == 200
    # 用另一个分支占满页池
    c.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9]})
    resp = c.post("/api/branches/1/swap-in")
    assert resp.status_code == 409
    err = resp.get_json()
    assert err["error"] == "insufficient_pages"

    state = c.get("/api/state").get_json()
    b1 = next(b for b in state["branches"] if b["branch_id"] == 1)
    assert b1["status"] == "swapped"


def test_swap_io_error_maps_to_500(app, client, monkeypatch):
    from app.swap_store import SwapIOError
    engine = app.extensions["inference_engine"]
    client.post("/api/branches", json={"prompt_ids": [1, 2, 3], "count": 1})

    def boom(*args, **kwargs):
        raise SwapIOError("模拟磁盘故障")

    monkeypatch.setattr(engine.swap, "write", boom)
    resp = client.post("/api/branches/1/swap-out")
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "swap_io_error"
    # 分支仍驻留
    state = client.get("/api/state").get_json()
    assert state["branches"][0]["status"] == "active"


def test_close_swapped_branch_and_reset_remove_swap_files(client):
    import os
    engine = client.application.extensions["inference_engine"]
    client.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4], "count": 2})
    client.post("/api/branches/1/swap-out")
    path = engine.swap.path_for(1)
    assert os.path.exists(path)

    resp = client.delete("/api/branches/1")
    assert resp.status_code == 200
    assert not os.path.exists(path)

    client.post("/api/branches/2/swap-out")
    path2 = engine.swap.path_for(2)
    assert os.path.exists(path2)
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    assert resp.get_json()["result"]["removed_swap_files"] == 1
    assert not os.path.exists(path2)
