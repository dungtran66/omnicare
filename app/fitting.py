"""Phòng thử đồ AI: phối đồ từ tủ quần áo của khách, gợi ý size bằng ảnh toàn thân, thử đồ ảo.

Mọi hàm có đường lui khi không có model đọc ảnh (MockLLM / lỗi): phối đồ theo mô tả bằng chữ, size theo bảng,
thử đồ ở chế độ minh họa (ảnh khách cạnh ảnh sản phẩm). Ảnh toàn thân và ảnh thử đồ KHÔNG được lưu lại.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .llm import LLMError
from .rag import normalize
from .shop import active as active_shop

STATIC = Path(__file__).parent / "static"
_SIZES = ["S", "M", "L", "XL"]


def _vnd(n: float) -> str:
    return f"{int(n):,}".replace(",", ".") + "đ"


def role_of(p: dict[str, Any]) -> str:
    """Vai trò của món trong một bộ đồ: top / bottom / outer / dress / acc."""
    n, cat = normalize(p.get("name", "")), p.get("category", "")
    if p.get("accessory") or cat.startswith("Phụ kiện") or "kinh" in n:
        return "acc"
    if "chan vay" in n or cat == "Quần" or "quan" in n.split()[:1]:
        return "bottom"
    if n.startswith("dam") or "dam " in n[:5]:
        return "dress"
    if cat in ("Áo Khoác", "UV Protection") or n.startswith("ao khoac") or "blazer" in n or "mang to" in n:
        return "outer"
    return "top"


def _in_stock(p: dict[str, Any]) -> bool:
    return any(n > 0 for n in (p.get("sizes") or {}).values())


def _catalog(products: list[dict[str, Any]]) -> str:
    return json.dumps([{"id": p["id"], "name": p["name"], "category": p.get("category", ""), "price": p["price"],
                        "gender": p.get("gender", ""), "colors": p.get("colors", []), "role": role_of(p)}
                       for p in products if _in_stock(p)], ensure_ascii=False)


def _see_json(llm, system: str, prompt: str, image_url: str) -> tuple[dict[str, Any] | None, str]:
    """Gọi model đọc ảnh, trả (JSON, tên model). None khi không có model đọc ảnh hoặc lỗi."""
    if llm is None or not getattr(llm, "supports_vision", False) or not re.match(r"^(data:image/|https?://)", image_url or ""):
        return None, ""
    try:
        res = llm.see(system, prompt, image_url)
        m = re.search(r"\{.*\}", res.text, re.S)
        data = json.loads(m.group(0)) if m else None
        return (data if isinstance(data, dict) else None), (res.model or getattr(llm, "name", ""))
    except (LLMError, ValueError):
        return None, ""


# ---------------------------------------------------------------- 1) Phối đồ từ tủ quần áo
WARDROBE_PROMPT = """Bạn là stylist của {shop}. Khách chụp một món đồ CÓ SẴN trong tủ của họ và muốn phối thêm đồ của shop.
1) Nhận ra món trong ảnh. 2) Chọn từ DANH MỤC 2-3 món KHÁC vai trò với món của khách (khách có quần thì chọn áo, áo khoác, phụ kiện;
khách có áo thì chọn quần hoặc chân váy, áo khoác...), hợp màu và phong cách, hợp dịp khách nói nếu có. Chỉ dùng id có trong DANH MỤC.
Trả về DUY NHẤT JSON:
{{"ok": true, "item": "món của khách, vd: quần jeans xanh đậm ống đứng", "role": "top|bottom|outer|dress|acc",
  "items": [{{"id": "p2", "why": "lý do ngắn"}}],
  "answer": "2-4 câu, xưng mình gọi bạn, nhắc tới món của khách, gọi đúng tên và giá trong danh mục, gợi ý cách phối màu"}}
ok = false khi ảnh không phải quần áo / phụ kiện hoặc quá mờ; khi đó items rỗng và answer nhờ khách chụp lại rõ hơn.
DANH MỤC: {catalog}"""

_ROLE_WORDS = [("dress", r"\b(dam|vay lien)\b"), ("bottom", r"\b(quan|jeans|chan vay|short)\b"),
               ("outer", r"\b(ao khoac|blazer|mang to|parka|ao phao)\b"), ("top", r"\b(ao|so mi|hoodie|sweater)\b")]
_COMPLEMENT = {"bottom": ["top", "outer", "acc"], "top": ["bottom", "outer", "acc"], "outer": ["top", "bottom"],
               "dress": ["outer", "acc"], "acc": ["top", "bottom"]}


def _role_from_text(text: str) -> str | None:
    t = normalize(text)
    return next((r for r, rx in _ROLE_WORDS if re.search(rx, t)), None)


def _rule_complements(role: str, products: list[dict[str, Any]], gender: str | None) -> list[dict[str, Any]]:
    picked = []
    for want in _COMPLEMENT.get(role, ["top", "bottom"]):
        pool = [p for p in products if _in_stock(p) and role_of(p) == want
                and (not gender or p.get("gender") in (gender, "unisex"))]
        if pool:
            # chưa biết giới tính: ưu tiên món unisex, rồi khóa giới tính theo món đầu tiên để cả bộ không lẫn nam/nữ
            best = sorted(pool, key=lambda p: (p.get("gender") != "unisex" if not gender else 0,
                                               -p.get("price", 0) if want == "outer" else p.get("price", 0)))[0]
            picked.append(best)
            if not gender and best.get("gender") in ("nam", "nu"):
                gender = best["gender"]
    return picked[:3]


def wardrobe_outfit(llm, image_url: str, text: str, products: list[dict[str, Any]],
                    gender: str | None = None) -> dict[str, Any]:
    """Trả {ok, item, items, answer, total, ai, model}."""
    by_id = {p["id"]: p for p in products}
    data, model = _see_json(llm, WARDROBE_PROMPT.format(shop=active_shop().name, catalog=_catalog(products)),
                            f"Khách nhắn kèm ảnh: {text or '(không có)'}", image_url)
    if data is not None:
        if not data.get("ok", True):
            return {"ok": False, "item": "", "items": [], "total": 0, "ai": True, "model": model,
                    "answer": str(data.get("answer") or "Mình chưa nhận ra món đồ trong ảnh, bạn chụp lại rõ hơn, đủ sáng giúp mình nhé.")}
        role = data.get("role") if data.get("role") in _COMPLEMENT else (_role_from_text(str(data.get("item", ""))) or "top")
        items, seen = [], set()
        for it in data.get("items") or []:
            p = by_id.get(str((it or {}).get("id", "")).strip())
            if p and p["id"] not in seen and _in_stock(p) and role_of(p) != role:
                items.append(p)
                seen.add(p["id"])
        answer = str(data.get("answer") or "").strip()
        if items and answer:
            total = sum(p["price"] for p in items)
            return {"ok": True, "item": str(data.get("item") or "")[:120], "role": role, "items": items[:3],
                    "answer": answer, "total": total, "ai": True, "model": model}
    # Đường lui: không đọc được ảnh -> dựa vào chữ khách mô tả
    role = _role_from_text(text)
    if not role:
        return {"ok": False, "item": "", "items": [], "total": 0, "ai": False, "model": "",
                "answer": ("Mình đã nhận ảnh nhưng chưa xem được chi tiết lúc này. Bạn nhắn thêm đó là món gì và màu gì "
                           "(ví dụ: quần jeans xanh đậm) để mình phối đồ cho bạn nhé.")}
    items = _rule_complements(role, products, gender)
    names = ", ".join(f"{p['name']} ({_vnd(p['price'])})" for p in items)
    answer = (f"Với món đồ bạn đang có, mình gợi ý phối thêm: {names}. Các món này dễ kết hợp màu trung tính nên hợp với nhiều phong cách."
              if items else "Hiện shop chưa có món phù hợp để phối với đồ của bạn.")
    return {"ok": bool(items), "item": "", "role": role, "items": items, "answer": answer,
            "total": sum(p["price"] for p in items), "ai": False, "model": ""}


# ---------------------------------------------------------------- 2) Gợi ý size bằng ảnh toàn thân
BODY_PROMPT = """Bạn là chuyên viên tư vấn size của {shop}. Khách gửi ẢNH TOÀN THÂN để chọn size quần áo.
Chỉ nhận xét DÁNG NGƯỜI để chọn size, giọng trung tính và lịch sự. KHÔNG nhận xét ngoại hình, KHÔNG đoán tuổi, cân nặng, chiều cao.
Trả về DUY NHẤT JSON:
{{"ok": true, "issue": "",
  "build": "gầy" | "cân đối" | "đầy đặn", "shoulders": "hẹp" | "vừa" | "rộng", "torso": "ngắn" | "vừa" | "dài",
  "note": "1 câu trung tính về dáng người liên quan đến chọn size"}}
ok = false (và ghi issue ngắn bằng tiếng Việt) khi: không thấy đủ từ đầu tới chân, có nhiều người, không phải người thật, quá tối hoặc quá mờ."""

_FITTED = re.compile(r"blazer|so mi|slim|om|but chi|da biker|mang to")


def analyze_body(llm, image_url: str) -> tuple[dict[str, Any] | None, str]:
    data, model = _see_json(llm, BODY_PROMPT.format(shop=active_shop().name), "Phân tích dáng người để chọn size.", image_url)
    if data is None:
        return None, ""
    norm = {"build": ("gầy", "cân đối", "đầy đặn"), "shoulders": ("hẹp", "vừa", "rộng"), "torso": ("ngắn", "vừa", "dài")}
    out: dict[str, Any] = {"ok": bool(data.get("ok", True)), "issue": str(data.get("issue") or "")[:160],
                           "note": str(data.get("note") or "")[:200]}
    for k, allowed in norm.items():
        out[k] = data.get(k) if data.get(k) in allowed else allowed[1]
    return out, model


def body_from_metrics(m: dict[str, Any], height: float, weight: float, gender: str | None) -> dict[str, Any] | None:
    """Số đo dáng người do trình duyệt tính từ MediaPipe Pose (ảnh KHÔNG gửi lên server).
    shoulder_ratio = bề ngang hai khớp vai / chiều cao; shoulder_hip = vai / hông (khớp háng).
    Vóc người lấy theo BMI từ chiều cao, cân nặng khách nhập."""
    try:
        sr, sh = float(m.get("shoulder_ratio")), float(m.get("shoulder_hip"))
    except (TypeError, ValueError):
        return None
    if not (.1 < sr < .4 and .6 < sh < 2.5):
        return None
    female = gender == "nu"
    lo, hi = (.2, .235) if female else (.215, .25)
    shoulders = "hẹp" if sr < lo else "rộng" if sr > hi else "vừa"
    hlo, hhi = (1.1, 1.4) if female else (1.25, 1.6)  # vai/hông nhỏ -> hông tương đối rộng
    hips = "rộng" if sh < hlo else "hẹp" if sh > hhi else "vừa"
    bmi = weight / (height / 100) ** 2
    build = "gầy" if bmi < 18.5 else "đầy đặn" if bmi >= 24 else "cân đối"
    cm = round(sr * height)
    return {"ok": True, "issue": "", "build": build, "shoulders": shoulders, "hips": hips, "torso": "vừa",
            "shoulder_cm": cm, "bmi": round(bmi, 1),
            "note": f"vai ước tính khoảng {cm} cm ({shoulders}), hông {hips}, vóc người {build}"}


def adjust_size(base: str, body: dict[str, Any], product: dict[str, Any] | None = None) -> tuple[str, str]:
    """Chỉnh size theo bảng lên/xuống tối đa 1 bậc theo dáng người. Trả (size, lý do).
    Áo/áo khoác xét vai; quần/chân váy xét hông (khi có số đo hông)."""
    if base not in _SIZES:
        return base, ""
    bottom = bool(product) and role_of(product) == "bottom" and "hips" in body
    part, wide, narrow = ("hips", "hông khá rộng", "hông gọn") if bottom else ("shoulders", "vai khá rộng", "vai hẹp")
    score = (1 if body.get(part) == "rộng" else -1 if body.get(part) == "hẹp" else 0) + \
            (1 if body.get("build") == "đầy đặn" else -1 if body.get("build") == "gầy" else 0)
    fitted = bool(product and _FITTED.search(normalize(product.get("name", ""))))
    i = _SIZES.index(base)
    if score >= 2 or (score == 1 and fitted):
        j, why = min(i + 1, len(_SIZES) - 1), (wide if body.get(part) == "rộng" else "dáng người đầy đặn") + \
            (" và đây là kiểu dáng ôm" if fitted else "")
    elif score <= -2:
        j, why = max(i - 1, 0), f"dáng người thon gọn, {narrow}"
    else:
        return base, ""
    return _SIZES[j], why if j != i else ""


# ---------------------------------------------------------------- 3) Thử đồ ảo (model tạo ảnh)
# Phần cơ thể khách muốn thử: áo (nửa trên), quần/váy (nửa dưới), toàn thân
PARTS = {
    "top": ("upper body (head to waist)", "Replace ONLY the top/upper garment; keep the person's trousers or skirt unchanged."),
    "bottom": ("lower body (waist to feet)", "Replace ONLY the trousers/skirt/lower garment; keep the person's top unchanged."),
    "full": ("full body", "Dress the person in the garment as shown; keep other clothing unchanged unless the garment replaces it."),
}
TRYON_PROMPT = ("Virtual try-on for an online fashion store. Image 1 is the customer, photographed from the {area}. Image 2 shows the "
                "garment \"{name}\" (ignore any model, mannequin or background in image 2, use only the garment). Edit image 1 so the "
                "SAME person keeps the same face, hair, skin tone, body shape, pose, framing and background, and now wears the garment "
                "from image 2 with the same color, pattern, fabric and cut, fitted naturally to their body. {rule} "
                "Photorealistic, no text, no watermark.")


def part_for(product: dict[str, Any]) -> str:
    """Phần nên chụp theo loại sản phẩm: áo/áo khoác -> top, quần/chân váy -> bottom, đầm & phụ kiện -> full."""
    return {"top": "top", "outer": "top", "bottom": "bottom"}.get(role_of(product), "full")


_quota: dict[str, list[float]] = {}
_lock = threading.Lock()


def tryon_config() -> dict[str, str]:
    """2 cách tạo ảnh:
    - "images": API /images/edits của OpenAI (TRYON_API_KEY hoặc OPENAI_API_KEY, model gpt-image-1).
    - "responses": dùng chính model chat GPT đang chạy agent (LLM_BASE_URL/LLM_API_KEY) qua Responses API + công cụ
      image_generation (codex.fosta.app hỗ trợ cách này). Tự bật khi LLM_PROVIDER=openai và chưa có khóa riêng.
    """
    key = os.getenv("TRYON_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    common = {"size": os.getenv("TRYON_SIZE") or "1024x1536", "quality": os.getenv("TRYON_QUALITY") or "low"}
    if key:
        return {"key": key, "via": "images", "base_url": (os.getenv("TRYON_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
                "model": os.getenv("TRYON_MODEL") or "gpt-image-1", **common}
    if os.getenv("LLM_PROVIDER", "").lower() == "openai" and os.getenv("LLM_API_KEY") and os.getenv("TRYON_VIA", "auto") != "off":
        return {"key": os.getenv("LLM_API_KEY", ""), "via": "responses",
                "base_url": (os.getenv("TRYON_BASE_URL") or os.getenv("LLM_BASE_URL") or "").rstrip("/"),
                "model": os.getenv("TRYON_MODEL") or os.getenv("LLM_MODEL", "gpt-6-luna"), **common}
    return {"key": "", "via": "", "base_url": "", "model": "", **common}


def tryon_enabled() -> bool:
    return bool(tryon_config()["key"])


def tryon_quota_take(sid: str) -> int | None:
    """Mỗi phiên khách tối đa TRYON_PER_DAY lượt / 24 giờ. Trả số lượt còn lại, None nếu đã hết."""
    limit = int(os.getenv("TRYON_PER_DAY", "3"))
    now = time.time()
    with _lock:
        used = [t for t in _quota.get(sid, []) if now - t < 86400]
        if len(used) >= limit:
            _quota[sid] = used
            return None
        used.append(now)
        _quota[sid] = used
        return limit - len(used)


def _data_url_bytes(url: str) -> tuple[bytes, str]:
    m = re.match(r"^data:(image/(?:jpeg|jpg|png|webp));base64,(.+)$", url or "", re.S)
    if not m:
        raise ValueError("Ảnh không hợp lệ")
    raw = base64.b64decode(m.group(2))
    if len(raw) > 6_000_000:
        raise ValueError("Ảnh quá lớn")
    return raw, m.group(1).replace("jpg", "jpeg")


def product_image(p: dict[str, Any]) -> tuple[bytes, str] | None:
    """Ảnh sản phẩm: file trong static/img nếu có, không thì tải từ images.unsplash.com (chỉ host này)."""
    local = STATIC / "img" / f"{p['id']}.jpg"
    if local.exists():
        return local.read_bytes(), "image/jpeg"
    url = str(p.get("img") or "")
    if not url.startswith("https://images.unsplash.com/"):
        return None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "omnicare-tryon"}), timeout=15) as r:
            return r.read(3_000_000), "image/jpeg"
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _multipart(fields: dict[str, str], files: list[tuple[str, str, bytes, str]]) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, fname, data, ctype in files:
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\nContent-Type: {ctype}\r\n\r\n".encode()
        out += data + b"\r\n"
    out += f"--{b}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={b}"


def _post_json(url: str, key: str, body: dict[str, Any] | bytes, ctype: str = "application/json") -> dict[str, Any]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=float(os.getenv("TRYON_TIMEOUT", "240"))) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace")
        raise LLMError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise LLMError(str(exc)[:200]) from exc


def generate_tryon(person_url: str, product: dict[str, Any], part: str = "full") -> dict[str, Any]:
    """Tạo ảnh thử đồ. Trả {image: data URL, model}. Lỗi -> LLMError."""
    cfg = tryon_config()
    if not cfg["key"]:
        raise LLMError("Chưa cấu hình model tạo ảnh")
    person, ptype = _data_url_bytes(person_url)
    prod = product_image(product)
    if not prod:
        raise LLMError("Không lấy được ảnh sản phẩm")
    area, rule = PARTS.get(part, PARTS["full"])
    prompt = TRYON_PROMPT.format(name=product["name"], area=area, rule=rule)
    if cfg["via"] == "responses":
        b64 = lambda raw, t: f"data:{t};base64," + base64.b64encode(raw).decode()  # noqa: E731
        data = _post_json(f"{cfg['base_url']}/responses", cfg["key"], {
            "model": cfg["model"],
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": b64(person, ptype)},
                {"type": "input_image", "image_url": b64(prod[0], prod[1])}]}],
            "tools": [{"type": "image_generation", "size": cfg["size"], "quality": cfg["quality"]}],
            "tool_choice": {"type": "image_generation"}})
        for out in data.get("output") or []:
            if out.get("type") == "image_generation_call" and out.get("result"):
                return {"image": "data:image/png;base64," + out["result"], "model": f"{cfg['model']} + image_generation"}
        raise LLMError("Model không trả về ảnh")
    body, ctype = _multipart(
        {"model": cfg["model"], "prompt": prompt, "size": cfg["size"], "quality": cfg["quality"], "n": "1"},
        [("image[]", "customer." + ptype.split("/")[1], person, ptype), ("image[]", "garment.jpg", prod[0], prod[1])])
    data = _post_json(f"{cfg['base_url']}/images/edits", cfg["key"], body, ctype)
    item = (data.get("data") or [{}])[0]
    if item.get("b64_json"):
        return {"image": "data:image/png;base64," + item["b64_json"], "model": cfg["model"]}
    if item.get("url"):
        return {"image": item["url"], "model": cfg["model"]}
    raise LLMError("Model không trả về ảnh")


# Việc tạo ảnh chạy nền (mất 1-3 phút, đường hầm Cloudflare cắt request > 100 giây): POST trả job_id, trang web hỏi lại.
# Kết quả chỉ nằm trong bộ nhớ, bị xóa ngay khi trang web nhận ảnh hoặc sau 15 phút.
_jobs: dict[str, dict[str, Any]] = {}


def start_tryon_job(sid: str, person_url: str, product: dict[str, Any], part: str, on_done=None) -> str:
    jid = uuid.uuid4().hex[:16]
    now = time.time()
    with _lock:
        for k in [k for k, j in _jobs.items() if now - j["created"] > 900]:
            _jobs.pop(k, None)
        _jobs[jid] = {"sid": sid, "status": "running", "created": now}

    def run():
        try:
            r = generate_tryon(person_url, product, part)
            res = {"status": "done", "image": r["image"], "model": r["model"]}
        except (LLMError, ValueError) as exc:
            res = {"status": "error", "error": str(exc)[:200]}
        res["seconds"] = round(time.time() - now, 1)
        with _lock:
            if jid in _jobs:
                _jobs[jid].update(res)
        if on_done:
            try:
                on_done(res)
            except Exception:  # noqa: BLE001 - ghi trace lỗi không được làm hỏng kết quả
                pass

    threading.Thread(target=run, daemon=True).start()
    return jid


def take_tryon_job(jid: str, sid: str) -> dict[str, Any] | None:
    """Trạng thái công việc của đúng phiên khách; xong thì trả ảnh rồi xóa khỏi bộ nhớ."""
    with _lock:
        j = _jobs.get(jid)
        if not j or j["sid"] != sid:
            return None
        if j["status"] != "running":
            _jobs.pop(jid, None)
        return {k: v for k, v in j.items() if k not in ("sid", "created")}
