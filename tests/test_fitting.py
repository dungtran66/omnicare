"""Test Phòng thử đồ AI (app/fitting.py): phối đồ từ tủ quần áo, size theo ảnh toàn thân, thử đồ ảo."""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app import fitting  # noqa: E402
from app.agent import OmniCareAgent  # noqa: E402
from app.llm import LLM, LLMResult  # noqa: E402
from app.observability import TraceStore  # noqa: E402

IMG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff fake").decode()
MEMBER = {"type": "member", "member_id": "M-1024", "name": "Thu Lan", "phone": "0918222333", "order_ids": ["OC10005"]}
GUEST = {"type": "guest", "guest_code": "1234"}


class SeeLLM(LLM):
    """Model giả đọc ảnh: trả JSON cố định."""
    name = "fake:vision"
    supports_vision = True

    def __init__(self, data):
        self.data = data

    def complete(self, system, user, context, json_mode=False):
        return LLMResult(text="ok", model="fake-1")

    def see(self, system, prompt, image_url, json_mode=True):
        return LLMResult(text=json.dumps(self.data, ensure_ascii=False), model="fake-1")


@pytest.fixture()
def store(tmp_path):
    return TraceStore(tmp_path / "t.db")


def test_role_and_rule_outfit_not_mixing_gender(store):
    agent = OmniCareAgent(store=store)
    by_id = {p["id"]: p for p in agent.tools.products}
    assert fitting.role_of(by_id["p27"]) == "outer"
    r = fitting.wardrobe_outfit(None, IMG, "quần jeans xanh", agent.tools.products)
    assert r["ok"] and r["role"] == "bottom" and len(r["items"]) >= 2
    genders = {p.get("gender") for p in r["items"]} - {"unisex"}
    assert len(genders) <= 1  # cả bộ không lẫn đồ nam và đồ nữ
    assert all(fitting.role_of(p) != "bottom" for p in r["items"])


def test_adjust_size_moves_at_most_one_step():
    assert fitting.adjust_size("M", {"shoulders": "rộng", "build": "đầy đặn"}) == ("L", "vai khá rộng")
    assert fitting.adjust_size("M", {"shoulders": "vừa", "build": "cân đối"})[0] == "M"
    assert fitting.adjust_size("S", {"shoulders": "hẹp", "build": "gầy"})[0] == "S"  # không xuống dưới S
    assert fitting.adjust_size("XL", {"shoulders": "rộng", "build": "đầy đặn"})[0] == "XL"


def test_wardrobe_with_vision_only_keeps_catalog_items(store):
    fake = SeeLLM({"ok": True, "item": "quần jeans xanh đậm", "role": "bottom",
                   "items": [{"id": "p9", "why": "áo trắng dễ phối"}, {"id": "p999", "why": "bịa"}, {"id": "p10", "why": "cùng quần"}],
                   "answer": "Quần jeans xanh đậm hợp với áo thun trắng."})
    agent = OmniCareAgent(llm=fake, store=store)
    r = agent.handle("w1", "phối giúp mình", image_info={"name": "a.jpg", "image_url": IMG, "mode": "wardrobe"}, customer=GUEST)
    assert r.intent == "wardrobe_outfit" and r.status == "ok"
    ids = [p["id"] for p in r.products]
    assert "p9" in ids and "p999" not in ids


def test_wardrobe_mock_asks_for_description(store):
    agent = OmniCareAgent(store=store)
    r = agent.handle("w2", "", image_info={"name": "a.jpg", "image_url": IMG, "mode": "wardrobe"}, customer=GUEST)
    assert r.intent == "wardrobe_outfit" and r.status == "clarify"


def test_size_by_photo_needs_numbers_and_never_stores_photo(store):
    agent = OmniCareAgent(llm=SeeLLM({"ok": True, "build": "đầy đặn", "shoulders": "rộng", "torso": "vừa",
                                      "note": "Vai rộng, dáng người đầy đặn"}), store=store)
    info = {"name": "body.jpg", "image_url": IMG, "mode": "body_size", "product_id": "p9"}
    r = agent.handle("b1", "size theo ảnh", image_info=dict(info), customer=MEMBER)
    assert r.status == "clarify"
    r = agent.handle("b1", "cao 1m70 nặng 65kg", image_info=dict(info), customer=MEMBER)
    assert r.intent == "size_by_photo" and r.status == "ok"
    assert "không được lưu" in r.answer and "size XL" in r.answer  # bảng ra L, vai rộng + đầy đặn -> lên XL
    sess = agent._session("b1")
    assert all(not m.get("image_url") for m in sess["messages"])
    assert agent.tools.last_image_url is None
    assert all(IMG not in json.dumps(c, ensure_ascii=False) for c in store.load_conversations().values())


def test_size_by_photo_rejects_bad_photo(store):
    agent = OmniCareAgent(llm=SeeLLM({"ok": False, "issue": "Không thấy chân"}), store=store)
    r = agent.handle("b2", "cao 165cm nặng 55kg", image_info={"name": "b.jpg", "image_url": IMG, "mode": "body_size"},
                     customer=GUEST)
    assert r.status == "clarify" and "Không thấy chân" in r.answer


def test_tryon_quota(monkeypatch):
    monkeypatch.setenv("TRYON_PER_DAY", "2")
    fitting._quota.clear()
    assert fitting.tryon_quota_take("s1") == 1
    assert fitting.tryon_quota_take("s1") == 0
    assert fitting.tryon_quota_take("s1") is None


def test_generate_tryon_calls_images_edits(monkeypatch):
    monkeypatch.setenv("TRYON_API_KEY", "test-key")
    monkeypatch.setenv("TRYON_BASE_URL", "http://img.test/v1")
    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        seen["url"], seen["body"] = req.full_url, req.data
        return Resp(json.dumps({"data": [{"b64_json": "QUJD"}]}).encode())

    monkeypatch.setattr(fitting.urllib.request, "urlopen", fake_urlopen)
    prod = {"id": "p1", "name": "Áo Khoác Parka", "img": ""}
    r = fitting.generate_tryon(IMG, prod)
    assert r["image"] == "data:image/png;base64,QUJD" and r["model"] == "gpt-image-1"
    assert seen["url"] == "http://img.test/v1/images/edits" and seen["body"].count(b'name="image[]"') == 2


def test_generate_tryon_via_responses_and_job(monkeypatch):
    """Không có khóa OpenAI riêng: dùng model chat GPT đang chạy agent qua Responses API + image_generation, chạy nền."""
    for k in ("TRYON_API_KEY", "OPENAI_API_KEY", "TRYON_BASE_URL", "TRYON_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "http://gpt.test/v1")
    monkeypatch.setenv("LLM_MODEL", "gpt-x")
    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return Resp(json.dumps({"output": [{"type": "image_generation_call", "result": "QUJD"}]}).encode())

    monkeypatch.setattr(fitting.urllib.request, "urlopen", fake_urlopen)
    assert fitting.tryon_config()["via"] == "responses"
    prod = {"id": "p1", "name": "Quần Jeans", "img": ""}
    r = fitting.generate_tryon(IMG, prod, "bottom")
    assert r["image"] == "data:image/png;base64,QUJD" and seen["url"] == "http://gpt.test/v1/responses"
    assert "lower garment" in seen["body"]["input"][0]["content"][0]["text"]
    assert seen["body"]["tools"][0]["type"] == "image_generation"
    import time as _t
    jid = fitting.start_tryon_job("s9", IMG, prod, "bottom")
    for _ in range(50):
        j = fitting.take_tryon_job(jid, "s9")
        if j and j["status"] != "running":
            break
        _t.sleep(0.02)
    assert j["status"] == "done" and fitting.take_tryon_job(jid, "s9") is None  # nhận xong là xóa khỏi bộ nhớ
    assert fitting.take_tryon_job(fitting.start_tryon_job("s9", IMG, prod, "top"), "khac") is None  # phiên khác không xem được


def test_part_for_products(store):
    by_id = {p["id"]: p for p in OmniCareAgent(store=store).tools.products}
    assert fitting.part_for(by_id["p10"]) == "bottom" and fitting.part_for(by_id["p9"]) == "top"
    assert fitting.part_for(by_id["p27"]) == "top"


def test_tryon_endpoint_consent_and_preview(monkeypatch):
    monkeypatch.delenv("TRYON_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    body = {"session_id": "t-1", "product_id": "p9", "image": IMG, "consent": False}
    assert c.post("/api/tryon", json=body).status_code == 400
    body["consent"] = True
    j = c.post("/api/tryon", json=body).json()
    assert j["mode"] == "preview" and "image" not in j
    assert c.get("/api/tryon/status").json()["ai"] is False


def test_json_body_ignores_trailing_done():
    from app.llm import _json_body
    assert _json_body(b'{"choices": [1]}data: [DONE]\n\n') == {"choices": [1]}
    assert _json_body(b'{"a": 2}') == {"a": 2}


def test_vision_model_tried_first(monkeypatch):
    from app.llm import OpenAICompatibleLLM
    monkeypatch.setenv("VISION_MODEL", "claude-x")
    llm = OpenAICompatibleLLM("http://x.test/v1", "k", "gpt-main", 10, ["gpt-backup"])
    assert [m for m, _ in llm._vision_models()] == ["claude-x", "gpt-main", "gpt-backup"]


def test_body_from_metrics_classifies_and_sizes():
    b = fitting.body_from_metrics({"shoulder_ratio": .26, "shoulder_hip": 1.4}, 170, 72, "nam")
    assert b["shoulders"] == "rộng" and b["build"] == "đầy đặn" and b["shoulder_cm"] == 44
    assert fitting.body_from_metrics({"shoulder_ratio": "x", "shoulder_hip": 1}, 170, 60, None) is None
    assert fitting.body_from_metrics({"shoulder_ratio": .9, "shoulder_hip": 1.4}, 170, 60, None) is None  # số vô lý
    # quần xét hông, không xét vai
    jeans = {"id": "p10", "name": "Quần Jeans Slim Fit", "category": "Quần"}
    assert fitting.adjust_size("M", {"shoulders": "rộng", "hips": "vừa", "build": "cân đối"}, jeans)[0] == "M"
    assert fitting.adjust_size("M", {"shoulders": "vừa", "hips": "rộng", "build": "đầy đặn"}, jeans)[0] == "L"


def test_size_by_photo_with_on_device_metrics_sends_no_image(store):
    agent = OmniCareAgent(store=store)  # Mock: không cần model đọc ảnh
    info = {"name": "Số đo dáng người", "mode": "body_size", "product_id": "p9",
            "body_metrics": {"shoulder_ratio": .262, "shoulder_hip": 1.45}}
    r = agent.handle("b3", "Gợi ý size theo ảnh toàn thân: cao 170cm, nặng 72kg", image_info=info, customer=GUEST)
    assert r.intent == "size_by_photo" and r.status == "ok"
    assert "photo_not_sent" in r.guardrail_flags and "không gửi lên máy chủ" in r.answer and "size XL" in r.answer
    assert r.products and r.products[0]["id"] == "p9" and r.products[0]["pick_size"] == "XL"
