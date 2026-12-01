"""ATi Memory —— 给接入 QQ 的 AI 提供记忆，并把记忆同步给 ATi Link

设计目标：任何人、任何 AstrBot 实例、任何安装位置都能直接用。

  收集  @filter.on_llm_request → 说的话写进 data/memory.jsonl（可配置收谁）
  回忆  同一个钩子里，按「字符二元组相关度 × 时间衰减」挑几条旧记忆，
        拼进 req.system_prompt —— 让 AI 真的记得住

不依赖 embedding / 向量库 / 数据库服务；不写死任何人的 QQ 号和路径。
ATi Link 找不到时就只在本地攒着，之后用「从 ATi Memory 导入」补齐。
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star
from astrbot.core.provider.entities import ProviderRequest

DATA_DIR = Path(__file__).resolve().parent / "data"
STORE = DATA_DIR / "memory.jsonl"
META = DATA_DIR / "meta.json"
VEC_FILE = DATA_DIR / "vectors.json"
PENDING = DATA_DIR / "pending_push.jsonl"

DEFAULTS = {
    # 收集
    "enabled": True,
    "allow_users": [],            # 空 = 收所有人；填 QQ 号 = 只收这些人的
    "deny_users": [],
    "min_len": 6,
    "max_len": 200,
    # 回忆
    "enable_recall": True,
    "recall_top_k": 4,
    "recall_max_chars": 240,
    "recall_min_score": 0.06,
    "recall_ratio": 0.8,
    # 与 ATi Link 联动
    "push_to_atilink": True,
    "atilink_url": "",            # 留空 = 自动探测本机 ATi Link
    "atilink_token": "",          # 留空 = 从 ATi Link 的 config.json 读
    "recall_from_atilink": True,
    "atilink_memory_file": "",   # 自定义 ATi Link 记忆文件（非常规安装路径时填）
    "semantic": True,            # 用 ATi Link 的 bge 向量做语义匹配（不可用自动退回二元组）
    "semantic_weight": 0.7,      # 混合打分里向量的权重
}

RECALL_HEADER_DEFAULT = "【关于对方的记忆（仅供参考，用得着时自然带出，不要逐条复述）】"

# 情绪词表：命中就写进记忆条的 feeling，ATi Link 星图会按这个上色
FEELINGS = [
    ("开心", ("开心", "高兴", "太好了", "哈哈", "爽", "激动", "期待", "幸福", "喜欢")),
    ("难过", ("难过", "伤心", "失落", "想哭", "委屈", "崩溃", "遗憾")),
    ("累",   ("累", "困", "疲惫", "熬夜", "没睡", "撑不住")),
    ("烦",   ("烦", "郁闷", "无语", "受不了", "吵", "崩了")),
    ("生气", ("生气", "气死", "火大", "讨厌", "滚")),
    ("焦虑", ("焦虑", "紧张", "担心", "怕", "慌", "压力")),
    ("关心", ("吃药", "看病", "注意身体", "早点睡", "别太累", "照顾好")),
]


def detect_feeling(text: str) -> str:
    t = text or ""
    for name, keys in FEELINGS:
        if any(k in t for k in keys):
            return name
    return ""


def _cfg(raw: dict | None) -> dict:
    out = dict(DEFAULTS)
    if isinstance(raw, dict):
        out.update({k: v for k, v in raw.items() if v is not None})
    return out


# ---------------- ATi Link 发现 ----------------
def _atilink_candidates() -> list[Path]:
    roots: list[Path] = []
    for env in ("LOCALAPPDATA", "APPDATA", "ProgramFiles", "USERPROFILE"):
        base = os.environ.get(env)
        if base:
            roots.append(Path(base) / "ATiLink")
    for drive in ("C:", "D:", "E:", "F:"):
        roots.append(Path(drive + "/ATiLink"))
    return roots


def _atilink_target(conf: dict) -> tuple[str, str]:
    """(base_url, token)：配置优先，其次自动探测"""
    url = str(conf.get("atilink_url") or "").rstrip("/")
    token = str(conf.get("atilink_token") or "")
    if url and token:
        return url, token
    for root in _atilink_candidates():
        for rel in ("panel/config.json", "config.json"):
            p = root / rel
            try:
                if not p.exists():
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                if not url:
                    port = int(d.get("port") or 8787)
                    url = f"http://127.0.0.1:{port}"
                if not token:
                    token = str(d.get("token") or "")
                if url and token:
                    return url, token
            except Exception:
                continue
    return url or "http://127.0.0.1:8787", token


def _atilink_memory_files(conf: dict | None = None) -> list[Path]:
    out = []
    custom = str((conf or {}).get("atilink_memory_file") or "").strip()
    if custom:
        p = Path(custom)
        if p.is_file():
            out.append(p)
    for root in _atilink_candidates():
        f = root / "state" / "memory.jsonl"
        if f.exists():
            out.append(f)
    return out


# ---------------- 文本工具 ----------------
def _message_text(event: AstrMessageEvent) -> str:
    for attr in ("message_str", "raw_message"):
        v = getattr(event, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    try:
        fn = getattr(event, "get_message_str", None)
        if callable(fn):
            v = fn()
            if isinstance(v, str):
                return v.strip()
    except Exception:
        pass
    try:
        return "".join(getattr(c, "text", "") or "" for c in (event.get_messages() or [])).strip()
    except Exception:
        return ""


def _sender_id(event: AstrMessageEvent) -> str:
    for attr in ("get_sender_id", "get_user_id"):
        fn = getattr(event, attr, None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:
                pass
    for attr in ("sender_id", "user_id"):
        v = getattr(event, attr, None)
        if v:
            return str(v)
    return ""


EXPLICIT_KEEP = ("记住", "别忘", "记一下", "帮我记", "提醒我")
QUESTION_HINTS = ("？", "?", "吗", "呢", "什么", "怎么", "为什么", "哪", "多少", "是不是", "能不能")
META_HINTS = ("测试", "试试", "功能", "bug", "报错", "日志", "重启", "更新", "插件",
              "代码", "编译", "接口", "配置", "部署", "调试")
ANCHOR_HINTS = ("我", "他", "她", "爸", "妈", "爷", "奶", "朋友", "同事", "对象", "孩子",
                "生日", "喜欢", "讨厌", "住", "过敏", "忌口", "名字", "电话", "要", "考",
                "面试", "搬家", "看病", "约", "答应", "截止")
TRIVIAL = ("加班", "洗澡", "吃饭", "睡觉", "打游戏", "看剧", "上班", "通勤", "刷手机")
FILLER = {"嗯", "哦", "好", "好的", "好滴", "哈哈", "哈哈哈", "在吗", "在", "收到", "谢谢",
          "谢谢啦", "早安", "晚安", "早", "晚", "ok", "OK", "嗯嗯", "对的", "是啊"}


def worth_remembering(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 6 or len(t) > 200:
        return False
    if t in FILLER or t.strip("。！!？~～. ") in FILLER:
        return False
    if sum(1 for ch in t if ch.isalnum() or "\u4e00" <= ch <= "\u9fa5") < 4:
        return False
    if len(set(t)) < 4:
        return False
    if len(set(t)) / max(1, len(t)) < 0.35:
        return False
    return True


def noteworthy(text: str) -> tuple[bool, int]:
    """只留身份/偏好/计划/事件这类事实；提问、调试闲话、心情流水账都不记"""
    t = (text or "").strip()
    explicit = any(k in t for k in EXPLICIT_KEEP)
    if not explicit:
        # 问句不记：「阿奈喜欢吃什么呀」这种带「喜欢」但其实是提问
        if any(h in t for h in QUESTION_HINTS):
            return False, 0
        # 调试 / 元话题不记
        if any(h in t for h in META_HINTS):
            return False, 0
        # 得有一个「事实锚点」，否则只是起哄/口号（群管们明天就等着吧）
        if not (any(a in t for a in ANCHOR_HINTS) or any(ch.isdigit() for ch in t)):
            return False, 0
    if not worth_remembering(t):
        short_ok = (4 <= len(t) <= 200 and any(
            k in t for _lv, keys in (
                (9, ("生日", "名字", "住在", "过敏", "忌口", "电话")),
                (8, ("喜欢", "讨厌", "怕", "习惯", "在意")),
                (6, ("要交", "截止", "明天", "下周", "记得", "别忘", "答应")),
                (5, ("考试", "面试", "搬家", "看病", "手术", "出差", "答辩")),
            ) for k in keys)) or (3 <= len(t) and any(
            k in t for k in ("怕", "喜欢", "讨厌", "生日", "过敏", "住")))
        if not short_ok:
            return False, 0
    if explicit:
        return True, 8
    if any(k in t for k in TRIVIAL):
        return False, 0
    lv = graded_level(t)
    return (lv >= 4 and lv != 4), lv


def graded_level(text: str, src: str = "ati_memory") -> int:
    rules = [
        (9, ("生日", "名字", "叫什么", "住在", "老家", "过敏", "忌口", "不能吃", "电话")),
        (8, ("喜欢", "不喜欢", "讨厌", "最爱", "害怕", "怕", "习惯", "受不了", "在意")),
        (6, ("要交", "截止", "deadline", "明天", "后天", "下周", "月底", "记得", "别忘")),
        (5, ("考试", "面试", "加班", "搬家", "看病", "请假", "出差", "开学", "放假")),
        (4, ("开心", "难过", "累", "烦", "生气", "委屈", "焦虑", "紧张", "失落")),
    ]
    for lv, keys in rules:
        if any(k in text for k in keys):
            return lv
    if any(ch.isdigit() for ch in text) or any(k in text for k in ("今天", "昨天", "公司", "学校")):
        return 3
    return 2 if len(text) >= 12 else 1


def _bigrams(text: str) -> set[str]:
    t = "".join(ch for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fa5").lower()
    return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def _read_pending() -> list[dict]:
    out = []
    try:
        if PENDING.exists():
            for line in PENDING.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
    except Exception:
        return []
    return out


def _write_pending(rows: list[dict]) -> None:
    try:
        PENDING.parent.mkdir(parents=True, exist_ok=True)
        PENDING.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
    except Exception:
        pass


def _queue_pending(rec: dict) -> None:
    rows = _read_pending()
    if any(r.get("id") == rec.get("id") and r.get("text") == rec.get("text") for r in rows):
        return
    rows.append(rec)
    _write_pending(rows[-300:])


def _load_lines(path: Path, limit: int = 3000) -> list[dict]:
    out: list[dict] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if isinstance(rec, dict) and rec.get("text"):
                    out.append(rec)
    except Exception:
        return []
    return out[-limit:]



_vec_cache: dict[str, list[float]] = {}
_vec_backend: dict[str, str] = {"name": "unknown"}


def _load_vec_cache() -> None:
    try:
        if VEC_FILE.exists():
            _vec_cache.update(json.loads(VEC_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass


def _save_vec_cache() -> None:
    try:
        VEC_FILE.write_text(json.dumps(_vec_cache, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _embed(texts: list[str], conf: dict) -> list[list[float]] | None:
    """向 ATi Link 要向量；任何失败都返回 None（调用方退回二元组）"""
    base, token = _atilink_target(conf)
    url = f"{base.rstrip('/')}/api/embed" + (f"?token={token}" if token else "")
    payload = json.dumps({"texts": texts[:64]}).encode()

    # 同步调用（调用方负责丢到线程里）
    try:
        import urllib.request
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=12) as r:
            data = json.loads(r.read().decode("utf-8"))
        _vec_backend["name"] = str(data.get("backend") or "?")
        vecs = data.get("vectors")
        return vecs if isinstance(vecs, list) and vecs else None
    except Exception:
        return None


def _cos(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(x * x for x in a[:n])) or 1.0
    nb = math.sqrt(sum(x * x for x in b[:n])) or 1.0
    return dot / (na * nb)


class AtiMemoryPlugin(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.conf = _cfg(config)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._local = _load_lines(STORE)
        _load_vec_cache()
        self._write_meta()
        logger.info(f"[ATiMemory] 就绪：本地 {len(self._local)} 条，存储 {STORE}")

    def _write_meta(self) -> None:
        try:
            META.write_text(json.dumps({"schema": 2, "version": "1.5.4",
                                        "updated": time.time()}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        except Exception:
            pass

    # ---------------- 主钩子 ----------------
    @filter.on_llm_request(priority=10)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self.conf.get("enabled", True):
            return
        text = _message_text(event)
        if not text:
            return
        uid = _sender_id(event)

        try:
            await self._flush_pending()
        except Exception:
            pass

        if self._should_collect(text, uid):
            await self._remember(text, uid)

        if self.conf.get("enable_recall", True):
            try:
                await self._inject_recall(text, req, uid)
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[ATiMemory] 回忆失败：{exc}")

    def _should_collect(self, text: str, uid: str) -> bool:
        if text.startswith(("/", "#", "！", "!")):
            return False
        allow = [str(x) for x in (self.conf.get("allow_users") or [])]
        deny = [str(x) for x in (self.conf.get("deny_users") or [])]
        if deny and uid in deny:
            return False
        if allow and uid not in allow:
            return False
        ok, _lv = noteworthy(text)
        return ok

    async def _remember(self, text: str, uid: str) -> None:
        _ok, lv = noteworthy(text)
        feeling = detect_feeling(text)
        rec = {"id": uuid.uuid4().hex[:10], "text": text, "ts": time.time(),
               "uid": uid, "target": uid or "本地", "src": "ati_memory",
               "level": int(lv or graded_level(text)), "feeling": feeling}
        try:
            with STORE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._local.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[ATiMemory] 落盘失败：{exc}")
            return
        if self.conf.get("push_to_atilink", True):
            try:
                await self._push(text, uid, rec["id"], rec["level"], rec["feeling"])
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[ATiMemory] 推送失败，先排队：{exc}")
                _queue_pending({"text": text, "target": uid or "本地", "id": rec["id"],
                                "level": rec["level"], "feeling": rec["feeling"]})

    async def _flush_pending(self) -> None:
        """ATi Link 之前没开/断线时攒下的记忆，补推一次（每次最多 20 条）"""
        if not self.conf.get("push_to_atilink", True):
            return
        rows = _read_pending()
        if not rows:
            return
        left = []
        pushed = 0
        for rec in rows[:20]:
            try:
                await self._push(rec.get("text", ""), rec.get("target", "本地"),
                                 rec.get("id", ""), rec.get("level"), rec.get("feeling", ""))
                pushed += 1
            except Exception:
                left.append(rec)
        left += rows[20:]
        _write_pending(left)
        if pushed:
            logger.info(f"[ATiMemory] 补推 {pushed} 条到 ATi Link，剩余 {len(left)} 条待推")

    # ---------------- 回忆 ----------------
    def _atilink_pool(self) -> list[dict]:
        """读 ATi Link 的记忆文件（按 mtime 缓存，避免每次请求都解析）"""
        if not self.conf.get("recall_from_atilink", True):
            return []
        files = _atilink_memory_files(self.conf)
        if not files:
            return []
        f = files[0]
        try:
            mt = f.stat().st_mtime
        except Exception:
            return []
        cache = getattr(self, "_ati_cache", None)
        if cache and cache[0] == mt:
            return cache[1]
        rows = _load_lines(f, 2000)
        # 排除在 ATi Link 里删掉的
        gone_texts, gone_ids = set(), set()
        try:
            import json as _json
            del_file = f.parent / "memory_deleted.json"
            if del_file.exists():
                d = _json.loads(del_file.read_text(encoding="utf-8"))
                gone_texts = {str(t)[:120] for t in (d.get("texts") or [])}
                gone_ids = {str(i) for i in (d.get("ati_ids") or [])}
        except Exception:
            pass
        if gone_texts or gone_ids:
            rows = [r for r in rows
                    if str(r.get("ati_id") or "") not in gone_ids
                    and (r.get("text") or "")[:120] not in gone_texts]
        self._ati_cache = (mt, rows)
        return rows

    def _pool(self, uid: str = "") -> list[dict]:
        pool = list(self._local)
        pool += self._atilink_pool()
        if not uid:
            return pool
        # 只取「这个人的」和「本地/公共」的记忆，避免把别人的事喂给当前用户
        mine = {str(uid)}
        out = []
        for r in pool:
            t = str(r.get("target") or r.get("uid") or "本地")
            if t in mine or t in ("本地", "未设置", ""):
                out.append(r)
        return out

    async def _inject_recall(self, text: str, req: ProviderRequest, uid: str = "") -> None:
        header = str(self.conf.get("recall_header") or RECALL_HEADER_DEFAULT)
        sys_prompt = req.system_prompt or ""
        if header in sys_prompt:
            return
        q = _bigrams(text)
        pool = [r for r in self._pool(uid) if (r.get("text") or "").strip() and r["text"] != text]
        if not pool:
            return

        vecs = None
        if self.conf.get("semantic", True):
            missing = [r["text"] for r in pool if r["text"] not in _vec_cache][:64]
            query_text = text
            if _vec_backend.get("name") == "bge":
                query_text = "为这个句子生成表示以用于检索相关文章：" + text
            if missing:
                try:
                    got = await asyncio.wait_for(
                        asyncio.to_thread(_embed, missing + [query_text], self.conf), timeout=8)
                except Exception:
                    got = None
                if got and len(got) == len(missing) + 1:
                    for txt, v in zip(missing, got):
                        _vec_cache[txt] = v
                    _vec_cache[query_text] = got[-1]
                    _save_vec_cache()
            if query_text in _vec_cache:
                vecs = _vec_cache

        now = time.time()
        min_score = float(self.conf.get("recall_min_score", 0.06))
        w = float(self.conf.get("semantic_weight", 0.7))
        scored: list[tuple[float, str]] = []
        seen: set[str] = set()
        for rec in pool:
            t = (rec.get("text") or "").strip()
            if not t or t in seen:
                continue
            seen.add(t)
            bg = len(q & _bigrams(t)) / len(q) if q else 0.0
            sem = 0.0
            if vecs and query_text in vecs and t in vecs:
                sem = max(0.0, _cos(vecs[query_text], vecs[t]))
            base = (w * sem + (1 - w) * bg) if vecs else bg
            if base <= 0:
                continue
            try:
                age_days = max(0.0, (now - float(rec.get("ts") or now)) / 86400)
            except Exception:
                age_days = 30.0
            try:
                lvl = max(1, min(10, int(rec.get("level") or 3)))
            except Exception:
                lvl = 3
            score = base * math.exp(-age_days / 120) * (0.7 + 0.06 * lvl)
            if score >= min_score:
                scored.append((score, t))
        if not scored:
            return
        scored.sort(key=lambda x: x[0], reverse=True)
        top_score = scored[0][0]
        cutoff = max(min_score, top_score * float(self.conf.get("recall_ratio", 0.8)))
        scored = [x for x in scored if x[0] >= cutoff]
        top_k = int(self.conf.get("recall_top_k", 4))
        budget = int(self.conf.get("recall_max_chars", 240))
        picked, used = [], 0
        for _s, t in scored[:top_k]:
            if picked and used + len(t) > budget:
                break
            picked.append(t)
            used += len(t)
        if picked:
            req.system_prompt = (sys_prompt + "\n\n" + header + "\n" + "\n".join("· " + t for t in picked)).strip()

    # ---------------- 推送到 ATi Link ----------------
    async def _push(self, text: str, target: str = "", rid: str = "",
                    level: int | None = None, feeling: str = "") -> None:
        base, token = _atilink_target(self.conf)
        url = f"{base.rstrip('/')}/api/memory" + (f"?token={token}" if token else "")
        payload = json.dumps({"text": text, "src": "ati_memory", "id": rid,
                              "target": target or "本地",
                              "level": level, "feeling": feeling}).encode()

        try:
            import aiohttp
            timeout = aiohttp.ClientTimeout(total=4)
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.post(url, data=payload,
                                     headers={"Content-Type": "application/json"}) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
            return
        except ImportError:
            pass

        def _post():
            import urllib.request
            req = urllib.request.Request(url, data=payload,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=4) as r:
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}")

        await asyncio.to_thread(_post)

    # ---------------- 命令 ----------------
    def _local_list(self, limit: int = 10) -> list:
        rows = _load_lines(STORE, 100000)
        rows.sort(key=lambda x: float(x.get("ts") or 0), reverse=True)
        return rows[:limit]

    def _atilink_list(self, limit: int = 10) -> list:
        """从 ATi Link 拉记忆点列表（带等级/对象/情绪）"""
        base, token = _atilink_target(self.conf)
        if not base:
            return []
        url = f"{base.rstrip('/')}/api/memory" + (f"?token={token}" if token else "")
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            return []
        items = data.get("items") or []
        items.sort(key=lambda x: float(x.get("ts") or 0), reverse=True)
        return items[:limit]

    @filter.command("atimem")
    async def atimem_cmd(self, event: AstrMessageEvent):
        """查看 ATi Memory 状态：/atimem [stats|list|help]"""
        arg = (event.message_str or "").split(maxsplit=1)
        sub = arg[1].strip().lower() if len(arg) > 1 else "stats"
        rows = _load_lines(STORE, 100000)
        if sub in ("stats", "stat", "状态"):
            base, token = _atilink_target(self.conf)
            last = rows[-1]["ts"] if rows else 0
            last_s = time.strftime("%m-%d %H:%M", time.localtime(last)) if last else "还没记过"
            yield event.plain_result(
                f"ATi Memory 1.5.4\n"
                f"本地记忆：{len(rows)} 条（最近 {last_s}）\n"
                f"收集范围：{'所有人' if not (self.conf.get('allow_users') or []) else '指定用户'}\n"
                f"回忆：{'开' if self.conf.get('enable_recall', True) else '关'}"
                f"（最多 {self.conf.get('recall_top_k', 4)} 条 / {self.conf.get('recall_max_chars', 240)} 字）\n"
                f"ATi Link：{'已配置 token' if token else '未找到 token（仅本地累积）'}"
            )
        elif sub in ("list", "ls", "列表", "记忆点"):
            items = self._atilink_list(10)
            source = "ATi Link 记忆星图"
            if not items:
                items = self._local_list(10)
                source = "本机 memory.jsonl（ATi Link 未连接）"
            if not items:
                yield event.plain_result("还没有记忆点。")
                return
            lines = [f"记忆点（最近 {len(items)} 条，来自{source}）"]
            for it in items:
                lv = it.get("level") or 3
                who = it.get("target") or it.get("uid") or "本地"
                fl = it.get("feeling") or ""
                t = time.strftime("%m-%d", time.localtime(float(it.get("ts") or 0)))
                tail = (f" · {fl}" if fl else "")
                lines.append(f"Lv{lv} · {who}{tail} · {t}  {str(it.get('text') or '')[:40]}")
            yield event.plain_result("\n".join(lines))
        else:
            yield event.plain_result(
                "ATi Memory\n"
                "/atimem stats  查看状态\n"
                "/atimem list   看最近 10 条记忆点（同步 ATi Link）\n"
                "配置项：allow_users / deny_users / enable_recall / atilink_url / atilink_token"
            )


def register(context: Context, config: dict | None = None) -> AtiMemoryPlugin:
    return AtiMemoryPlugin(context, config)
