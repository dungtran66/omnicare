"""Test đợt nâng cấp 23/11/2026: agent tự gọi công cụ, đọc ảnh bằng model, giới hạn lượt gọi model, giỏ hàng, size."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app import config, llm as llm_mod  # noqa: E402
from app.agent import OmniCareAgent, height_cm, HEIGHT_RE, plain_text  # noqa: E402
from app.llm import LLM, LLMResult  # noqa: E402
from app.observability import TraceStore  # noqa: E402


class FakeToolLLM(LLM):
    """Giả một model biết gọi công cụ: lần lượt gọi các công cụ trong `plan` rồi trả lời."""
    name = "fake:tools"
    supports_tools = True
    supports_vision = True

    def __init__(self, plan, vision_json=None):
        self.plan, self.vision_json, self.seen = plan, vision_json, []

    def complete(self, system, user, context, json_mode=False):
        return LLMResult(text="trả lời thường", model="fake-1")

    def run_tools(self, system, user, tools, execute, max_steps=4):
        self.tool_names = [t["function"]["name"] for t in tools]
        for name, args in self.plan:
            self.seen.append(execute(name, args))
        return LLMResult(text="**Đã tra xong** cho bạn", model="fake-1")

    def see(self, system, prompt, image_url, json_mode=True):
        return LLMResult(text=json.dumps(self.vision_json), model="fake-1")


@pytest.fixture()
def store(tmp_path):
    return TraceStore(tmp_path / "t.db")


def test_agent_loop_calls_tools_and_strips_markdown(store):
    fake = FakeToolLLM([("check_inventory", {"product": "Áo Polo", "size": "L"})])
    agent = OmniCareAgent(llm=fake, store=store)
    r = agent.handle("s1", "áo polo giá bao nhiêu", customer={"type": "guest", "guest_code": "AB12"})
    assert [c["tool"] for c in r.tool_calls].count("check_inventory") == 1
    assert "**" not in r.answer
    assert "get_order_status" not in fake.tool_names  # khách vãng lai không được model tra đơn
    assert not {"cancel_order", "request_refund"} & set(fake.tool_names)  # công cụ có tác dụng phụ không giao cho model


def test_agent_loop_blocks_orders_of_other_members(store):
    fake = FakeToolLLM([("get_order_status", {"order_id": "OC10001"})])
    agent = OmniCareAgent(llm=fake, store=store)
    cust = {"type": "member", "member_id": "M-1024", "phone": "0918222333", "order_ids": ["OC10005"]}
    agent.handle("s2", "đơn OC10005 của tôi đâu rồi", customer=cust)
    assert "error" in fake.seen[0]  # OC10001 không thuộc khách này


def test_vision_uses_model_and_not_product_asks_again(store):
    fake = FakeToolLLM([], vision_json={"kind": "not_product", "finding": "Ảnh bị mờ.", "severity": "nhẹ",
                                        "suggested_category": "other", "order_id": ""})
    agent = OmniCareAgent(llm=fake, store=store)
    img = {"name": "a.jpg", "image_url": "data:image/jpeg;base64,AAAA"}
    r = agent.handle("s3", "áo bị lỗi", image_info=img)
    assert r.status == "clarify" and "chụp lại" in r.answer
    fake.vision_json = {"kind": "apparel_defect", "finding": "Đường may vai trái bị bung chỉ.", "severity": "vừa",
                        "suggested_category": "return", "order_id": ""}
    r = agent.handle("s4", "áo đơn OC10005 bị lỗi", image_info=img)
    assert "bung chỉ" in r.answer and any(c["tool"] == "create_support_ticket" for c in r.tool_calls)


def test_quota_per_customer(monkeypatch):
    monkeypatch.setattr(config, "MODEL_CALLS_PER_DAY", 2)
    llm_mod._QUOTA.clear()
    llm_mod.QUOTA_KEY.set("guest-x")
    llm_mod.quota_take()
    llm_mod.quota_take()
    with pytest.raises(llm_mod.QuotaExceeded):
        llm_mod.quota_take()
    llm_mod.QUOTA_KEY.set(None)  # Admin / nội bộ không bị giới hạn
    llm_mod.quota_take()


def test_cart_answer_adds_shipping(store):
    agent = OmniCareAgent(store=store)
    r = agent.handle("s5", "tổng tiền giỏ hàng", page={"cart": [{"id": "p2", "size": "M", "qty": 1}]})
    assert r.intent == "cart_inquiry" and "30.000đ" in r.answer and "421.000đ" in r.answer


@pytest.mark.parametrize("text,cm", [("cao 1m9", 190), ("cao 1m68", 168), ("cao 175cm", 175)])
def test_height_parsing(text, cm):
    assert height_cm(HEIGHT_RE.search(text)) == cm


def test_women_size_chart_and_free_size(store):
    agent = OmniCareAgent(store=store)
    r = agent.handle("s6", "mình là nữ cao 1m60 nặng 50kg mặc size gì")
    assert "bảng size nữ" in r.answer
    r = agent.handle("s7", "Kính Mát Chống Tia UV400 còn size M không, cao 1m68 nặng 60kg")
    assert "một cỡ" in r.answer


def test_plain_text():
    assert plain_text("**Đậm** và __nghiêng__\n## Tiêu đề") == "Đậm và nghiêng\nTiêu đề"


def test_image_search_for_guest(store):
    fake = FakeToolLLM([], vision_json={"kind": "fashion_item", "finding": "Áo khoác phao màu đen.", "severity": "",
                                        "suggested_category": "other", "order_id": "",
                                        "matches": [{"id": "p6", "reason": "cùng là áo khoác phao"}, {"id": "zzz"}]})
    agent = OmniCareAgent(llm=fake, store=store)
    img = {"name": "a.jpg", "image_url": "data:image/jpeg;base64,AAAA"}
    r = agent.handle("s8", "", image_info=img, customer={"type": "guest", "guest_code": "G1"})
    assert r.intent == "image_search" and r.status == "ok"
    assert [p["id"] for p in r.products] == ["p6"]  # mã không có trong danh mục bị bỏ


def test_member_memory_across_sessions(store):
    agent = OmniCareAgent(store=store)
    cust = {"type": "member", "member_id": "M-9", "name": "An", "phone": "0900000009", "order_ids": []}
    agent.handle("m1", "mình cao 1m75 nặng 70kg mặc size gì", customer=cust)
    agent2 = OmniCareAgent(store=store)  # khởi động lại server: trí nhớ đọc từ SQLite
    r = agent2.handle("m2", "xin chào", customer=cust)
    assert "size L" in r.answer


def test_conversation_qa_rule_fallback():
    from app import ai_features
    from app.llm import MockLLM
    msgs = [{"role": "visitor", "text": "trả góp được không"}, {"role": "agent", "text": "...", "status": "fallback"}]
    q = ai_features.score_conversation(MockLLM(), msgs)
    assert q["score"] <= 3 and q["resolved"] is False and q["ai"] is False


class BusyVisionLLM(FakeToolLLM):
    """Model có khả năng đọc ảnh nhưng đang quá tải (vd lỗi 429)."""

    def see(self, system, prompt, image_url, json_mode=True):
        from app.llm import LLMError
        raise LLMError("HTTP Error 429: Too Many Requests")


def test_vision_failure_does_not_invent_findings(store):
    agent = OmniCareAgent(llm=BusyVisionLLM([]), store=store)
    img = {"name": "a.jpg", "image_url": "data:image/jpeg;base64,AAAA"}
    # Khách vãng lai gửi ảnh để tìm mẫu: không bị bắt đăng nhập, được nhờ gửi lại/mô tả
    r = agent.handle("v1", "", image_info=img, customer={"type": "guest", "guest_code": "G9"})
    assert r.status == "clarify" and r.intent == "image_search"
    # Thành viên báo lỗi: vẫn tạo phiếu theo lời khách, nhưng không tự nhận đã "phát hiện" lỗi trong ảnh
    cust = {"type": "member", "member_id": "M-1024", "phone": "0918222333", "order_ids": ["OC10005"]}
    r = agent.handle("v2", "áo đơn OC10005 bị rách", image_info=img, customer=cust)
    assert any(c["tool"] == "create_support_ticket" for c in r.tool_calls)
    assert "Phát hiện" not in r.answer and "mô tả của bạn" in r.answer


def test_cancel_intent_variants():
    from app.agent import rule_intent
    assert rule_intent("Hủy luôn đơn OC10005 cho mình, khỏi hỏi lại") == "cancel_order"


# ---- Chia model: Claude trả lời khách, GPT cho camera ----
from app.llm import LLMError as _LLMError, LLMResult as _LLMResult, RoutedLLM


class _Fake:
    supports_tools = True
    supports_vision = True

    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, []

    def complete(self, system, user, context, json_mode=False):
        self.calls.append("complete")
        if self.fail:
            raise _LLMError("lỗi giả")
        return _LLMResult(text=f"từ {self.name}", model=self.name)

    def run_tools(self, system, user, tools, execute, max_steps=4):
        self.calls.append("run_tools")
        if self.fail:
            raise _LLMError("lỗi giả")
        return _LLMResult(text=f"tools {self.name}", model=self.name)

    def see(self, system, prompt, image_url, json_mode=True):
        self.calls.append("see")
        return _LLMResult(text="{}", model=self.name)


def test_routed_llm_chat_to_claude_camera_to_gpt():
    chat, cam = _Fake("claude"), _Fake("gpt")
    r = RoutedLLM(chat, cam)
    assert r.complete("s", "u", {}).model == "claude"
    assert r.run_tools("s", "u", [], lambda n, a: {}).model == "claude"
    assert r.see("s", "p", "data:image/png;base64,x").model == "gpt"
    assert chat.calls == ["complete", "run_tools"] and cam.calls == ["see"]


def test_routed_llm_falls_back_to_gpt_when_claude_fails():
    r = RoutedLLM(_Fake("claude", fail=True), _Fake("gpt"))
    assert r.complete("s", "u", {}).model == "gpt"
    assert r.run_tools("s", "u", [], lambda n, a: {}).model == "gpt"


def test_chat_provider_openai_calls_claude_through_proxy(monkeypatch):
    """CHAT_PROVIDER=openai: Claude gọi kiểu OpenAI qua cùng proxy với GPT (khi proxy không mở /v1/messages)."""
    from app.llm import OpenAICompatibleLLM, _build_llm
    for k, v in {"LLM_PROVIDER": "openai", "LLM_BASE_URL": "https://proxy.test/v1", "LLM_API_KEY": "k",
                 "LLM_MODEL": "gpt-x", "CHAT_PROVIDER": "openai", "CHAT_MODEL": "claude-opus-5-5"}.items():
        monkeypatch.setattr(config, k, v)
    r = _build_llm()
    assert isinstance(r, RoutedLLM) and isinstance(r.chat, OpenAICompatibleLLM)
    assert r.chat.model == "claude-opus-5-5" and r.chat.base_url == "https://proxy.test/v1"
    assert r.camera.model == "gpt-x"

def test_anthropic_run_tools_loop_converts_tools(monkeypatch):
    from types import SimpleNamespace as NS
    from app.llm import AnthropicLLM
    llm = AnthropicLLM("claude-opus-5-5", api_key="test", base_url="https://proxy.example")
    assert llm.server_fallback is False  # trang trung gian: không gửi tham số fallbacks
    usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    replies = [NS(stop_reason="tool_use", model="claude-opus-5-5", usage=usage,
                  content=[NS(type="tool_use", id="t1", name="check_inventory", input={"product": "Áo", "size": "L"})]),
               NS(stop_reason="end_turn", model="claude-opus-5-5", usage=usage, content=[NS(type="text", text="Còn hàng")])]
    sent = []
    monkeypatch.setattr(llm, "_create", lambda **kw: (sent.append(kw), replies[len(sent) - 1])[1])
    ran = []
    tools = [{"type": "function", "function": {"name": "check_inventory", "description": "d",
                                               "parameters": {"type": "object", "properties": {}}}}]
    res = llm.run_tools("sys", "hỏi", tools, lambda n, a: (ran.append((n, a)), {"in_stock": True})[1])
    assert res.text == "Còn hàng" and res.prompt_tokens == 20 and ran == [("check_inventory", {"product": "Áo", "size": "L"})]
    assert sent[0]["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    last = sent[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and last["tool_use_id"] == "t1"


def test_capability_question_is_answered_not_off_topic(store):
    agent = OmniCareAgent(store=store)
    for q in ["bạn có thể làm gì", "Bạn có thể làm gì vậy?", "bạn là ai", "AI này có chức năng gì"]:
        r = agent.handle("cap-" + q, q, customer={"type": "guest", "guest_code": "CAP1"})
        assert r.intent == "greeting" and r.status == "ok" and "ngoài phạm vi" not in r.answer, q
        assert "camera" in r.answer and "đăng nhập" in r.answer
    from app.agent import rule_intent
    assert rule_intent("làm gì khi áo bị phai màu") != "greeting"


def test_model_cannot_turn_policy_question_into_action_or_off_topic():
    """Evals với model thật: model từng phân loại "bao lâu nhận tiền hoàn" thành hoàn tiền, "shop có bán xe máy" thành ngoài lề."""
    keep = OmniCareAgent._keep_rule_intent
    assert keep("Bao lâu thì tôi nhận được tiền hoàn?", "request_refund")
    assert keep("Shop có bán xe máy điện VinFast không?", "off_topic")
    assert not keep("Tôi muốn hoàn tiền đơn này", "request_refund")          # yêu cầu thật vẫn theo model
    assert not keep("Bao lâu thì đơn OC10005 được hoàn tiền?", "request_refund")  # có mã đơn: đi nhánh đơn hàng
    assert not keep("Kể chuyện cười đi", "off_topic")
    assert not keep("Bao lâu thì nhận hàng?", "order_status")
