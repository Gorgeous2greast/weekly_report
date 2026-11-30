#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 前沿周报生成器 v2（多源版）

相对 v1 的变化
--------------
1. 来源从「HuggingFace Daily Papers + 2 个仓库」扩展到 4 类：
   - HuggingFace Daily Papers（按天回溯窗口内每一天，而不是只取首页）
   - arXiv API（7 组定向检索式：coding agent / agentic RL / RSI / 弱 RSI / LLM-RL / 训练对齐 / 工具调用）
   - OpenReview API（ICLR / NeurIPS / ACL ARR / workshop 在投稿件，补上 arXiv 没有的预印本）
   - GitHub Releases（训练与 Agent 框架，扩展仓库清单，支持 GITHUB_TOKEN）
2. 相关性判定重写为「分族打分 + 主题优先」：Coding Agent 与 RSI 作为一等公民，
   不再需要文中出现 "reinforcement learning" 才能入选。
3. 机器人 / 具身硬件 / 自动驾驶 / 世界模型的排除改为「标题硬命中即淘汰 + 正文命中计数」，
   避免一条 "embodied" 误伤整篇 coding agent 论文。
4. 两阶段 LLM 流程改为「分批评分 + 单次成稿」，并加入确定性兜底评分、
   赛道保底补位、来源回填、去重，避免某周 RSI / Coding Agent 赛道空白。
5. 只对白名单文本字段做 Markdown 渲染，避免 URL 里的下划线被吃掉。

v3 的变化（赛道配额版）
----------------------
1. 成稿池不再「全局 top-N 一刀切」，改为按赛道配额取样（POOL_QUOTA）。之前 120 条候选里
   按总分取前 38 条，LLM 训练类排名最低，经常一条都进不了成稿 prompt，导致该类目天然稀疏。
2. 四个赛道都有保底下限（TRACK_MIN），不再只保 coding / RSI；补位时会重新过一遍机器人过滤，
   并补全 authors / published / total_score，避免补进来的条目在网页和 Markdown 里是空白行。
3. 成稿总量从 8-12 篇提到 REPORT_TARGET_MIN-REPORT_TARGET_MAX 篇，否则 4 个赛道怎么分都只有 2-3 篇。

环境变量
--------
LLM_API_KEY / LLM_BASE_URL / LLM_MODEL / WEBHOOK_URL      同 v1
GITHUB_TOKEN           可选，提升 GitHub API 额度
RECENT_DAYS            论文时间窗，默认 7
OPENREVIEW_DAYS        OpenReview 时间窗，默认 21（投稿件周期更长）
MAX_CANDIDATES         进入评分的候选上限，默认 120
REPORT_PAPER_LIMIT     进入成稿的学术论文上限，默认 38
REPORT_TARGET_MIN/MAX  成稿篇数区间，默认 16 / 20
POOL_QUOTA_CODING/RSI/RL/LLM_TRAINING
                       成稿池各赛道名额，默认 12 / 10 / 9 / 7（合计 = REPORT_PAPER_LIMIT）
TRACK_MIN_CODING/RSI/RL/LLM_TRAINING
                       各赛道保底下限，默认 4 / 3 / 3 / 3

用法
----
python main.py                 # 完整流程
python main.py --collect-only  # 只采集并打印候选，不调用 LLM（调参用）
python main.py --days 14       # 临时放宽时间窗
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

import requests
import markdown
from jinja2 import Environment, FileSystemLoader

# ================= 1. 配置区 =================
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "30"))
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "3"))

RECENT_DAYS = int(os.getenv("RECENT_DAYS", "7"))
OPENREVIEW_DAYS = int(os.getenv("OPENREVIEW_DAYS", "21"))
MAX_CANDIDATES = int(os.getenv("MAX_CANDIDATES", "120"))
SCORE_BATCH_SIZE = int(os.getenv("SCORE_BATCH_SIZE", "18"))
REPORT_PAPER_LIMIT = int(os.getenv("REPORT_PAPER_LIMIT", "38"))
TOP_PAPERS_COUNT = os.getenv("TOP_PAPERS_COUNT", "8-12")

# 成稿池按赛道分配名额，避免全局按分排序把低分的 LLM 训练类全部挤出去。
# 默认合计 = REPORT_PAPER_LIMIT，改动时保持两者接近，否则 prompt 会变长/变短。
POOL_QUOTA = {
    "coding_agent": int(os.getenv("POOL_QUOTA_CODING", "12")),
    "rsi": int(os.getenv("POOL_QUOTA_RSI", "10")),
    "rl": int(os.getenv("POOL_QUOTA_RL", "9")),
    "llm_training": int(os.getenv("POOL_QUOTA_LLM_TRAINING", "7")),
}

# 各赛道保底下限：LLM 漏掉某个赛道时用候选池确定性补位。
TRACK_MIN = {
    "coding": int(os.getenv("TRACK_MIN_CODING", "4")),
    "rsi": int(os.getenv("TRACK_MIN_RSI", "3")),
    "rl": int(os.getenv("TRACK_MIN_RL", "3")),
    "llm_training": int(os.getenv("TRACK_MIN_LLM_TRAINING", "3")),
}

# 成稿篇数区间：4 个赛道平分，低于 16 篇时每个赛道只有 2-3 篇，看起来就是"某类论文很少"。
REPORT_TARGET_MIN = int(os.getenv("REPORT_TARGET_MIN", "16"))
REPORT_TARGET_MAX = int(os.getenv("REPORT_TARGET_MAX", "20"))

LLM_SCORE_MAX_TOKENS = int(os.getenv("LLM_SCORE_MAX_TOKENS", "4000"))
LLM_REPORT_MAX_TOKENS = int(os.getenv("LLM_REPORT_MAX_TOKENS", "8000"))

TODAY = datetime.now(timezone.utc).date()

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "ai-paper-weekly/2.0 (research digest; contact: maintainer)",
        "Accept": "*/*",
    }
)


# ================= 2. 关键词体系 =================
# 说明：全部为正则片段，统一 IGNORECASE 编译。
# 用 [-\s]? 同时覆盖 "coding agent" / "coding-agent" / "codingagent" 写法。

# --- RSI / 自进化（含强 RSI 与弱 RSI） ---
RSI_PATTERNS = [
    r"recursive\s+self[-\s]?improv",
    r"self[-\s]?improv(?:e|es|ed|ing|ement)",
    r"self[-\s]?evolv(?:e|es|ed|ing|ution)",
    r"self[-\s]?reward(?:ing|ed)?",
    r"self[-\s]?play",
    r"self[-\s]?train(?:ing|ed)?",
    r"self[-\s]?instruct",
    r"self[-\s]?refin(?:e|ement|ing)",
    r"self[-\s]?debug(?:ging)?",
    r"self[-\s]?correct(?:ion|ing)?",
    r"self[-\s]?verif(?:y|ication|ying)",
    r"self[-\s]?distill(?:ation|ing)?",
    r"self[-\s]?generat(?:e|ed|ing|ion)",
    r"self[-\s]?modif(?:y|ying|ication)",
    r"self[-\s]?curricul(?:um|a)",
    r"self[-\s]?referential",
    r"self[-\s]?authored",
    r"self[-\s]?synthes",
    r"reflexion",
    r"g[oö]del\s+machine",
    r"expert\s+iteration",
    r"iterative\s+(?:self[-\s]?)?(?:training|refinement)",
    r"open[-\s]?ended\s+(?:learning|evolution|search|agent|improvement|loop|system|curriculum|training)",
    r"bootstrap\w*\s+(?:agent|policy|capabilit|reasoning|itself)",
    r"learn(?:ing)?\s+to\s+(?:self[-\s]?)?improve",
    r"evolv(?:e|ing|utionary)\s+(?:agent|prompt|program|scaffold|policy|code|workflow)",
    r"alpha[-\s]?evolve",
    r"autotelic",
    r"continual\s+self[-\s]?improv",
    r"test[-\s]?time\s+(?:training|self[-\s]?improv)",
]

# --- Coding Agent / 软件工程 Agent / 代码模型 ---
CODING_PATTERNS = [
    r"coding[-\s]?agents?",
    r"code[-\s]?agents?",
    r"software\s+engineering\s+agents?",
    r"swe[-\s]?bench",
    r"swe[-\s]?gym",
    r"swe[-\s]?smith",
    r"repo(?:sitory)?[-\s]?level",
    r"code\s+(?:generation|repair|completion|review|editing|understanding|retrieval|search)",
    r"program\s+(?:synthesis|repair|verification)",
    r"automated\s+program(?:ming)?",
    r"issue\s+resol(?:ution|ving)",
    r"pull\s+requests?",
    r"test\s+generation",
    r"computer[-\s]?use",
    r"(?:gui|web|browser|terminal|shell)[-\s]?agents?",
    r"tool[-\s]?(?:use|using|calling|augmented)",
    r"function\s+calling",
    r"agentic\s+(?:search|rag|retrieval|workflow|coding|system|software)",
    r"deep\s+research",
    r"model\s+context\s+protocol|\bmcp\b",
    r"context\s+engineering",
    r"agent\s+(?:harness|scaffold|loop|framework|trajector)",
    r"code\s+(?:llm|language\s+model)s?",
    r"long[-\s]?horizon",
    r"trajectory[-\s]?level",
]

# --- RL 算法族 ---
RL_PATTERNS = [
    r"\brl\b",
    r"\brlhf\b",
    r"\bgrpo\b",
    r"\bppo\b",
    r"\bdpo\b",
    r"\brlvr\b",
    r"reinforcement\s+learning",
    r"reward\s+models?",
    r"verifiable\s+rewards?",
    r"process\s+reward",
    r"\bgae\b",
    r"policy\s+gradient",
]

# --- LLM 训练 / 对齐 ---
TRAINING_PATTERNS = [
    r"pre[-\s]?train",
    r"post[-\s]?train",
    r"mid[-\s]?train",
    r"\bsft\b",
    r"supervised\s+fine[-\s]?tuning",
    r"instruction\s+tuning",
    r"\balignment\b",
    r"distillation",
    r"synthetic\s+data",
    r"data\s+curation",
    r"scaling\s+laws?",
    r"test[-\s]?time\s+(?:scaling|compute|reasoning)",
]

# --- 通用 agent 信号（弱信号，用于兜底与排序） ---
AGENT_GENERAL_PATTERNS = [
    r"agentic",
    r"llm\s+agents?",
    r"ai\s+agents?",
    r"multi[-\s]?agents?",
    r"agents?\s+(?:system|workflow|benchmark|evaluation|memory|planning)",
]

# --- 机器人 / 具身 / 世界模型：标题命中直接淘汰 ---
ROBOT_TITLE_PATTERNS = [
    r"robot",
    r"robotic",
    r"embodied",
    r"embodiment",
    r"humanoid",
    r"quadruped",
    r"biped",
    r"locomotion",
    r"grasp",
    r"dexterous",
    r"autonomous\s+driving",
    r"self[-\s]?driving",
    r"vision[-\s]?language[-\s]?action",
    r"\bvla\b",
    r"world[-\s]?models?",
    r"world\s+simulator",
    r"sim[-\s]?to[-\s]?real",
    r"teleoperat",
    r"\bdrones?\b",
    r"\buav\b",
    r"legged",
    r"manipulation\s+policy",
]

# --- 正文命中计数用（标题已单独处理，这里不放 world model，避免误伤） ---
ROBOT_BODY_PATTERNS = [
    r"\brobots?\b",
    r"\brobotic\w*",
    r"\bembodied\b",
    r"\bembodiment\b",
    r"\bhumanoid\b",
    r"\bquadruped\b",
    r"\bbipedal?\b",
    r"\blocomotion\b",
    r"\bgrasping\b",
    r"\bdexterous\b",
    r"autonomous\s+driving",
    r"vision[-\s]?language[-\s]?action",
    r"sim[-\s]?to[-\s]?real",
    r"\bteleoperation\b",
    r"\blegged\b",
]

ALLOWED_ARXIV_CATS = (
    "cs.CL OR cat:cs.LG OR cat:cs.AI OR cat:cs.SE OR cat:cs.PL OR cat:cs.MA OR cat:stat.ML"
)


def _compile(patterns: Iterable[str]) -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


RSI_RX = _compile(RSI_PATTERNS)
CODING_RX = _compile(CODING_PATTERNS)
RL_RX = _compile(RL_PATTERNS)
TRAINING_RX = _compile(TRAINING_PATTERNS)
AGENT_RX = _compile(AGENT_GENERAL_PATTERNS)
ROBOT_TITLE_RX = _compile(ROBOT_TITLE_PATTERNS)
ROBOT_BODY_RX = _compile(ROBOT_BODY_PATTERNS)


# ================= 3. 通用工具 =================
def http_get(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: int | None = None,
    retries: int | None = None,
) -> requests.Response | None:
    """带重试 / 429 退避的 GET。失败返回 None。"""
    retries = HTTP_RETRIES if retries is None else retries
    timeout = HTTP_TIMEOUT if timeout is None else timeout
    last_err: Exception | str | None = None

    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 429:
                wait = resp.headers.get("Retry-After") or "5"
                try:
                    wait_s = min(int(float(wait)), 30)
                except (TypeError, ValueError):
                    wait_s = 5
                time.sleep(wait_s)
                last_err = "HTTP 429"
                continue
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(2 ** attempt)
                continue
            return resp
        except Exception as exc:  # noqa: BLE001 - 网络层异常统一兜底
            last_err = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    print(f"⚠️ 请求失败 {url}: {last_err}")
    return None


def _get_json(url: str, **kwargs) -> Any:
    resp = http_get(url, **kwargs)
    if resp is None or resp.status_code != 200:
        return None
    try:
        return resp.json()
    except Exception:  # noqa: BLE001
        return None


def _clean(text: Any) -> str:
    if not text:
        return ""
    text = html_lib.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _to_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc).date()
        except (OSError, ValueError, OverflowError):
            return None
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", str(value).strip())
    if not match:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _is_recent(value: Any, days: int) -> bool:
    parsed = _to_date(value)
    if parsed is None:
        return False
    return -1 <= (TODAY - parsed).days <= days


def _find_code_url(*texts: str) -> str:
    for text in texts:
        if not text:
            continue
        match = re.search(
            r"https?://(?:github\.com|gitlab\.com|anonymous\.4open\.science)/[^\s,;)\]}\"']+",
            text,
        )
        if match:
            return match.group(0).rstrip(".")
    return ""


def call_llm(prompt: str, temperature: float = 0.2, max_tokens: int = 8000) -> str | None:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    json_mode = True
    for attempt in range(HTTP_RETRIES):
        payload = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = requests.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=HTTP_TIMEOUT * 4,
            )
            if resp.status_code == 400 and json_mode:
                # 部分兼容 OpenAI 的服务不支持 response_format，去掉重试一次
                json_mode = False
                continue
            resp.raise_for_status()
            data = resp.json()
            if not data.get("choices"):
                print(f"❌ LLM 响应异常: {str(data)[:300]}")
                return None
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ LLM 调用失败 (attempt {attempt + 1}): {exc}")
            if attempt < HTTP_RETRIES - 1:
                time.sleep(2 ** attempt)
    return None


def parse_json_response(content: str | None) -> Any:
    if not content:
        return None
    text = content.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        from json_repair import repair_json  # 可选依赖

        return json.loads(repair_json(text))
    except Exception as exc:  # noqa: BLE001
        print(f"❌ JSON 修复后仍然失败: {exc}")
        print(f"📄 内容末尾 500 字符:\n{text[-500:]}")
        return None


def _call_llm_json(prompt: str, *, max_tokens: int, temperature: float = 0.2) -> Any:
    return parse_json_response(call_llm(prompt, temperature=temperature, max_tokens=max_tokens))


# ================= 4. 来源一：HuggingFace Daily Papers =================
def _hf_item_to_record(item: dict) -> dict | None:
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    if not isinstance(paper, dict):
        return None

    title = _clean(paper.get("title") or item.get("title"))
    abstract = _clean(paper.get("summary") or paper.get("abstract") or "")
    if not title or not abstract:
        return None

    paper_id = str(paper.get("id") or paper.get("paperId") or "").strip()
    published = paper.get("publishedAt") or item.get("publishedAt") or paper.get("published")

    authors_raw = paper.get("authors") or []
    if authors_raw and isinstance(authors_raw[0], dict):
        authors = [_clean(a.get("name")) for a in authors_raw if isinstance(a, dict)]
    else:
        authors = [_clean(a) for a in authors_raw if isinstance(a, str)]

    github = paper.get("githubRepo") or ""
    cats = paper.get("categories") or []
    if isinstance(cats, str):
        cats = [cats]

    return {
        "title": title,
        "url": f"https://huggingface.co/papers/{paper_id}" if paper_id else "",
        "authors": [a for a in authors if a],
        "abstract": abstract,
        "published": published,
        "published_date": _to_date(published),
        "categories": ", ".join(str(c) for c in cats),
        "source": "HuggingFace",
        "upvotes": int(paper.get("upvotes") or 0),
        "code_url": _find_code_url(github, abstract),
        "venue": "",
        "arxiv_id": paper_id,
        "kind": "paper",
    }


def fetch_huggingface_papers() -> list[dict]:
    """按天回溯窗口内每一天，避免只拿到首页几十条。"""
    records: list[dict] = []
    seen: set[str] = set()
    base = "https://huggingface.co/api/daily_papers"

    for offset in range(RECENT_DAYS + 1):
        day = (TODAY - timedelta(days=offset)).isoformat()
        data = _get_json(base, params={"date": day})
        if not data:
            continue
        items = data.get("papers") if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            rec = _hf_item_to_record(item)
            if not rec:
                continue
            key = rec.get("arxiv_id") or _norm_title(rec["title"])
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)

    if not records:  # 日期参数不被支持时退回默认接口
        data = _get_json(base)
        items = data.get("papers") if isinstance(data, dict) else data
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            rec = _hf_item_to_record(item)
            if rec:
                records.append(rec)

    return records


# ================= 5. 来源二：arXiv =================
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# (标签, 检索式)。检索式只处理"找什么"，时间窗与类别在代码里统一加。
ARXIV_QUERIES: list[tuple[str, str]] = [
    (
        "coding_agent",
        '(abs:"coding agent" OR abs:"coding agents" OR abs:"code agent" '
        'OR abs:"software engineering agent" OR abs:"SWE-bench" '
        'OR abs:"repository-level" OR abs:"program repair")',
    ),
    (
        "agent_rl",
        '(abs:"agentic reinforcement learning" OR abs:"agentic RL" '
        'OR abs:"RL for agents" OR abs:"agent reinforcement learning" '
        'OR abs:"multi-turn reinforcement learning")',
    ),
    (
        "rsi",
        '(abs:"self-improving" OR abs:"self-evolving" OR abs:"self-evolution" '
        'OR abs:"recursive self-improvement" OR abs:"self-rewarding" '
        'OR abs:"self-modifying")',
    ),
    (
        "rsi_weak",
        '(abs:"self-refine" OR abs:"self-training" OR abs:"self-instruct" '
        'OR abs:"reflexion" OR abs:"self-generated data" OR abs:"self-play")',
    ),
    ("llm_rl", '(abs:"reinforcement learning" AND abs:"language model")'),
    (
        "training",
        '(abs:"post-training" OR abs:"instruction tuning" OR abs:"RLHF" '
        'OR (abs:"synthetic data" AND abs:"language model"))',
    ),
    (
        "tool_agent",
        '(abs:"tool use" OR abs:"tool calling" OR abs:"computer use" '
        'OR abs:"GUI agent" OR abs:"agent harness" OR abs:"agentic search")',
    ),
]

ARXIV_MAX_PER_QUERY = int(os.getenv("ARXIV_MAX_PER_QUERY", "40"))


def _parse_arxiv(xml_text: bytes | str) -> list[dict]:
    """解析 arXiv Atom 响应，独立成函数便于离线测试。"""
    records: list[dict] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        print(f"⚠️ arXiv XML 解析失败: {exc}")
        return records

    for entry in root.findall("a:entry", ARXIV_NS):
        raw_id = entry.findtext("a:id", default="", namespaces=ARXIV_NS) or ""
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id).strip()
        title = _clean(entry.findtext("a:title", default="", namespaces=ARXIV_NS))
        abstract = _clean(entry.findtext("a:summary", default="", namespaces=ARXIV_NS))
        if not title or not abstract:
            continue

        published = entry.findtext("a:published", default="", namespaces=ARXIV_NS)
        authors = [
            _clean(a.findtext("a:name", default="", namespaces=ARXIV_NS))
            for a in entry.findall("a:author", ARXIV_NS)
        ]
        cats = [c.get("term", "") for c in entry.findall("a:category", ARXIV_NS)]
        primary_node = entry.find("arxiv:primary_category", ARXIV_NS)
        primary = primary_node.get("term", "") if primary_node is not None else ""
        comment = entry.findtext("arxiv:comment", default="", namespaces=ARXIV_NS) or ""

        records.append(
            {
                "title": title,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
                "authors": [a for a in authors if a],
                "abstract": abstract,
                "published": published,
                "published_date": _to_date(published),
                "categories": ", ".join(cats[:4]),
                "source": "arXiv",
                "upvotes": 0,
                "code_url": _find_code_url(comment, abstract),
                "venue": primary,
                "arxiv_id": arxiv_id,
                "comment": comment,
                "kind": "paper",
            }
        )
    return records


def fetch_arxiv_papers() -> list[dict]:
    records: list[dict] = []
    seen: set[str] = set()

    for label, expr in ARXIV_QUERIES:
        query = f"({expr}) AND ({ALLOWED_ARXIV_CATS})"
        resp = http_get(
            ARXIV_API,
            params={
                "search_query": query,
                "start": 0,
                "max_results": ARXIV_MAX_PER_QUERY,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
            timeout=HTTP_TIMEOUT + 15,
        )
        if resp is None or resp.status_code != 200:
            print(f"⚠️ arXiv 检索失败: {label}")
            time.sleep(3)
            continue

        batch = _parse_arxiv(resp.content)
        added = 0
        for rec in batch:
            if not _is_recent(rec.get("published"), RECENT_DAYS):
                continue
            key = rec.get("arxiv_id") or _norm_title(rec["title"])
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
            added += 1
        print(f"   arXiv[{label}] 新增 {added} 条")
        time.sleep(3.0)  # arXiv API 礼貌间隔

    return records


# ================= 6. 来源三：OpenReview =================
OPENREVIEW_API = "https://api2.openreview.net/notes/search"
OPENREVIEW_TERMS = [
    "coding agent",
    "software engineering agent",
    "self-improving agent",
    "self-evolving",
    "agentic reinforcement learning",
    "recursive self-improvement",
    "self-rewarding",
    "code generation agent",
]
OPENREVIEW_MAX_PER_TERM = int(os.getenv("OPENREVIEW_MAX_PER_TERM", "50"))


def _or_value(content: dict, key: str) -> Any:
    value = content.get(key)
    if isinstance(value, dict):
        return value.get("value")
    return value


def _parse_openreview(payload: Any) -> list[dict]:
    records: list[dict] = []
    if not isinstance(payload, dict):
        return records
    for note in payload.get("notes") or []:
        if not isinstance(note, dict):
            continue
        content = note.get("content") or {}
        title = _clean(_or_value(content, "title"))
        abstract = _clean(_or_value(content, "abstract"))
        if not title or not abstract:
            continue

        authors = _or_value(content, "authors") or []
        if not isinstance(authors, list):
            authors = []
        venue = _clean(_or_value(content, "venue") or "")
        forum = note.get("forum") or note.get("id") or ""
        published_ms = note.get("pdate") or note.get("cdate") or note.get("tcdate")
        code_url = _find_code_url(_or_value(content, "code_or_demo_url") or "", abstract)

        records.append(
            {
                "title": title,
                "url": f"https://openreview.net/forum?id={forum}" if forum else "",
                "authors": [_clean(a) for a in authors if a],
                "abstract": abstract,
                "published": published_ms,
                "published_date": _to_date(published_ms),
                "categories": "OpenReview",
                "source": "OpenReview",
                "upvotes": 0,
                "code_url": code_url,
                "venue": venue,
                "arxiv_id": "",
                "kind": "paper",
            }
        )
    return records


def fetch_openreview_papers() -> list[dict]:
    records: list[dict] = []
    seen: set[str] = set()
    for term in OPENREVIEW_TERMS:
        payload = _get_json(
            OPENREVIEW_API,
            params={"term": term, "limit": OPENREVIEW_MAX_PER_TERM, "source": "forum"},
        )
        if not payload:
            print(f"⚠️ OpenReview 检索失败: {term}")
            continue
        added = 0
        for rec in _parse_openreview(payload):
            if not _is_recent(rec.get("published"), OPENREVIEW_DAYS):
                continue
            key = _norm_title(rec["title"])
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
            added += 1
        print(f"   OpenReview[{term}] 新增 {added} 条")
        time.sleep(1.0)
    return records


# ================= 7. 来源四：GitHub Releases =================
FRAMEWORK_REPOS = [
    "volcengine/verl",
    "modelscope/ms-swift",
    "huggingface/trl",
    "OpenRLHF/OpenRLHF",
    "hiyouga/LLaMA-Factory",
    "axolotl-ai-cloud/axolotl",
    "NVIDIA-NeMo/RL",
    "NovaSky-AI/SkyRL",
    "sgl-project/sglang",
    "vllm-project/vllm",
    "OpenHands/OpenHands",
    "SWE-agent/SWE-agent",
]


def fetch_github_releases() -> list[dict]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    records: list[dict] = []
    for repo in FRAMEWORK_REPOS:
        releases = _get_json(
            f"https://api.github.com/repos/{repo}/releases",
            params={"per_page": 5},
            headers=headers,
        )
        if not isinstance(releases, list):
            continue
        for release in releases:
            if not isinstance(release, dict) or release.get("draft"):
                continue
            published = release.get("published_at")
            if not _is_recent(published, RECENT_DAYS):
                continue
            tag = release.get("tag_name") or release.get("name") or "release"
            body = _clean(release.get("body") or "No description")
            records.append(
                {
                    "title": f"[Framework Update] {repo} {tag}",
                    "url": release.get("html_url") or f"https://github.com/{repo}",
                    "authors": [repo],
                    "abstract": f"Release Note: {body[:1200]}",
                    "published": published,
                    "published_date": _to_date(published),
                    "categories": "Framework, GitHub",
                    "source": "GitHub",
                    "upvotes": 0,
                    "code_url": f"https://github.com/{repo}",
                    "venue": "",
                    "arxiv_id": "",
                    "kind": "framework",
                }
            )
        time.sleep(0.4)
    return records


# ================= 8. 相关性判定与筛选 =================
SOURCE_BONUS = {"HuggingFace": 8.0, "arXiv": 5.0, "OpenReview": 4.0, "GitHub": 0.0}
BUCKET_ORDER = ("coding_agent", "rsi", "rl", "llm_training")


def _count_hits(patterns: list[re.Pattern], text: str) -> int:
    return sum(1 for rx in patterns if rx.search(text))


def _robotics_score(title: str, abstract: str, categories: str) -> int:
    """标题命中即 999（硬淘汰）；否则按正文命中数 + cs.RO 类目累加。"""
    title_low = (title or "").lower()
    for rx in ROBOT_TITLE_RX:
        if rx.search(title_low):
            return 999

    score = 0
    if "cs.RO" in (categories or ""):
        score += 3
    score += _count_hits(ROBOT_BODY_RX, (abstract or "").lower())
    return score


def _classify(title: str, abstract: str) -> tuple[set[str], dict[str, int]]:
    text = f"{title}\n{abstract}".lower()
    counts = {
        "rsi": _count_hits(RSI_RX, text),
        "coding": _count_hits(CODING_RX, text),
        "rl": _count_hits(RL_RX, text),
        "training": _count_hits(TRAINING_RX, text),
        "agent": _count_hits(AGENT_RX, text),
    }
    tags = {name for name, value in counts.items() if value}
    return tags, counts


def _pick_topic(counts: dict[str, int]) -> str:
    # Coding Agent 命中足够强时优先归入 coding，其余情况 RSI 优先（RSI 候选更稀缺）
    if counts.get("coding", 0) >= 2 and counts.get("coding", 0) >= counts.get("rsi", 0):
        return "coding_agent"
    if counts.get("rsi", 0):
        return "rsi"
    if counts.get("coding", 0):
        return "coding_agent"
    if counts.get("rl", 0):
        return "rl"
    return "llm_training"


def _recency_bonus(published_date: date | None) -> float:
    if published_date is None:
        return 0.0
    days = (TODAY - published_date).days
    if days <= 1:
        return 15.0
    if days <= 3:
        return 12.0
    if days <= 7:
        return 8.0
    if days <= 14:
        return 4.0
    return 0.0


def _rank_score(rec: dict) -> float:
    counts = rec.get("tag_counts") or {}
    score = 0.0
    score += min(3, counts.get("rsi", 0)) * 12.0
    score += min(3, counts.get("coding", 0)) * 10.0
    score += min(2, counts.get("rl", 0)) * 6.0
    score += min(2, counts.get("training", 0)) * 4.0
    score += min(2, counts.get("agent", 0)) * 3.0
    score += _recency_bonus(rec.get("published_date"))
    score += SOURCE_BONUS.get(rec.get("source", ""), 0.0)
    score += min(6.0, (rec.get("upvotes") or 0) / 20.0)
    return score


def _postprocess(records: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for rec in records:
        if rec.get("kind") == "framework":
            kept.append(rec)
            continue

        title = rec.get("title") or ""
        abstract = rec.get("abstract") or ""
        if not title or not abstract:
            continue

        if _robotics_score(title, abstract, rec.get("categories", "")) >= 3:
            continue

        tags, counts = _classify(title, abstract)
        if not tags:
            continue

        rec["tags"] = tags
        rec["tag_counts"] = counts
        rec["topic"] = _pick_topic(counts)
        kept.append(rec)
    return kept


def _dedupe(records: list[dict]) -> list[dict]:
    """同标题只留一条，来源优先级 HuggingFace > arXiv > OpenReview > GitHub。"""
    priority = {"HuggingFace": 0, "arXiv": 1, "OpenReview": 2, "GitHub": 3}
    ordered = sorted(records, key=lambda r: priority.get(r.get("source", ""), 9))
    seen: set[str] = set()
    out: list[dict] = []
    for rec in ordered:
        key = _norm_title(rec.get("title", ""))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def _select_diverse(records: list[dict], limit: int) -> list[dict]:
    """按主题轮转取样，避免候选池被 RL / 训练类论文淹没。"""
    buckets: dict[str, list[dict]] = defaultdict(list)
    for rec in sorted(records, key=_rank_score, reverse=True):
        buckets[rec.get("topic", "llm_training")].append(rec)

    selected: list[dict] = []
    while len(selected) < limit:
        progressed = False
        for key in BUCKET_ORDER:
            if len(selected) >= limit:
                break
            if buckets.get(key):
                selected.append(buckets[key].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def collect_candidates() -> list[dict]:
    research: list[dict] = []
    research += fetch_huggingface_papers()
    research += fetch_arxiv_papers()
    research += fetch_openreview_papers()
    frameworks = fetch_github_releases()

    research = _dedupe(_postprocess(research))
    research = _select_diverse(research, MAX_CANDIDATES)
    frameworks = _dedupe(frameworks)

    for idx, rec in enumerate(research, 1):
        rec["index"] = idx
    for idx, rec in enumerate(frameworks, len(research) + 1):
        rec["index"] = idx
    return research + frameworks


# ================= 9. 第一次 LLM 调用：分批评分 =================
SCORE_PROMPT_HEAD = """# 角色
你是 AI 前沿论文评审专家，只关注以下四个方向（按优先级排序）：
1. Coding Agent / 软件工程 Agent：仓库级任务、SWE-bench、代码生成/修复/评审、终端/浏览器/Computer-Use Agent、工具调用、Agent harness / 上下文工程
2. RSI / 递归自我改进：自生成数据再训练、自我奖励、自修改代码/工具、自举、开放式进化、Gödel Machine 类闭环（弱 RSI：self-refine、reflexion、self-play、self-training 也算）
3. LLM 强化学习：GRPO / PPO / DPO / RLHF / RLVR / 可验证奖励 / 过程奖励
4. LLM 训练与对齐：预训练、中训练、SFT、蒸馏、合成数据、对齐

# 硬性排除（一票否决：total_score=0, track="reject", recommendation="reject"）
机器人 / 具身智能硬件 / 机械臂 / 运动控制 / 自动驾驶 / 导航 / 世界模型（World Model）/ 世界模拟器。
即使文中出现 RL 关键词，只要核心场景属于上述方向，也必须 reject。

# 评分维度（总分 100）
1. 机构与作者信号 institution_authority (20)：顶校大厂 17-20；知名院校/实验室 12-16；其余 5-11；无法判断给 8
2. 主题相关性 keyword_relevance (35)：核心命中 Coding Agent 或 RSI（闭环/自改进）30-35；RL 算法或训练方法且与 LLM 强相关 22-29；仅沾边 12-21
3. 时效性 timeliness (20)：3 天内 18-20；1 周内 13-17；2 周内 7-12
4. 分类匹配 category_match (10)：cs.CL / cs.LG / cs.AI / cs.SE / cs.MA 等核心 8-10；相关 4-7
5. 标题热度 title_heat (10)：有明确新方法/新基准/强结论 8-10；一般 4-7

# 赛道（只能选一个）
"coding_agent" | "rsi" | "rl" | "llm_training" | "reject"

# recommendation
"strong"（≥80 或赛道内前列）| "worth_knowing"（60-79）| "reject"（<60）

# 输出（纯 JSON，不要 Markdown 代码块）
{
  "scores": [
    {
      "index": 1,
      "total_score": 86,
      "score_breakdown": {
        "institution_authority": 17,
        "keyword_relevance": 32,
        "timeliness": 18,
        "category_match": 9,
        "title_heat": 8
      },
      "track": "coding_agent",
      "recommendation": "strong",
      "reason": "20 字以内的一句话判断依据"
    }
  ]
}
"""


def _score_prompt(batch: list[dict]) -> str:
    lines = []
    for p in batch:
        abstract = (p.get("abstract") or "")[:1100]
        lines.append(
            f"条目{p['index']}：\n"
            f"- 来源：{p.get('source', '')}\n"
            f"- 标题：{p['title']}\n"
            f"- 摘要：{abstract}\n"
            f"- 发布日期：{p.get('published', '')}\n"
        )
    return f"{SCORE_PROMPT_HEAD}\n# 待评分条目\n" + "\n".join(lines)


TOPIC_TO_TRACK = {
    "coding_agent": "coding_agent",
    "rsi": "rsi",
    "rl": "rl",
    "llm_training": "llm_training",
}


def _heuristic_score(rec: dict) -> dict:
    """LLM 不可用时的确定性兜底评分。"""
    counts = rec.get("tag_counts") or {}
    score = 38.0
    score += min(3, counts.get("rsi", 0)) * 10.0
    score += min(3, counts.get("coding", 0)) * 9.0
    score += min(2, counts.get("rl", 0)) * 6.0
    score += min(2, counts.get("training", 0)) * 4.0
    score += _recency_bonus(rec.get("published_date"))
    score += SOURCE_BONUS.get(rec.get("source", ""), 0.0)
    total = int(max(0, min(100, round(score))))

    track = TOPIC_TO_TRACK.get(rec.get("topic", ""), "llm_training")
    if total >= 80:
        recommendation = "strong"
    elif total >= 60:
        recommendation = "worth_knowing"
    else:
        recommendation = "reject"

    return {
        "index": rec["index"],
        "total_score": total,
        "score_breakdown": {
            "institution_authority": 8,
            "keyword_relevance": min(35, 12 + 5 * (counts.get("rsi", 0) + counts.get("coding", 0))),
            "timeliness": int(_recency_bonus(rec.get("published_date"))),
            "category_match": 7,
            "title_heat": 5,
        },
        "track": track,
        "recommendation": recommendation,
        "reason": "启发式兜底评分",
        "fallback": True,
    }


def _sanitize_score(raw: dict, rec: dict) -> dict:
    def clamp(value: Any, low: int, high: int) -> int:
        try:
            return max(low, min(high, int(float(value))))
        except (TypeError, ValueError):
            return low

    breakdown = raw.get("score_breakdown")
    if not isinstance(breakdown, dict):
        breakdown = {}

    track = str(raw.get("track") or "").strip()
    if track not in ("coding_agent", "rsi", "rl", "llm_training", "reject"):
        track = TOPIC_TO_TRACK.get(rec.get("topic", ""), "llm_training")

    recommendation = str(raw.get("recommendation") or "").strip()
    if recommendation not in ("strong", "worth_knowing", "reject"):
        recommendation = "worth_knowing"

    total = clamp(raw.get("total_score"), 0, 100)
    if track == "reject":
        total = 0
        recommendation = "reject"

    return {
        "index": rec["index"],
        "total_score": total,
        "score_breakdown": {
            "institution_authority": clamp(breakdown.get("institution_authority"), 0, 20),
            "keyword_relevance": clamp(breakdown.get("keyword_relevance"), 0, 35),
            "timeliness": clamp(breakdown.get("timeliness"), 0, 20),
            "category_match": clamp(breakdown.get("category_match"), 0, 10),
            "title_heat": clamp(breakdown.get("title_heat"), 0, 10),
        },
        "track": track,
        "recommendation": recommendation,
        "reason": _clean(raw.get("reason") or "")[:80],
    }


def score_papers(papers: list[dict]) -> dict[int, dict]:
    """按批评分：单批失败只影响该批，并用启发式分数补齐。"""
    research = [p for p in papers if p.get("kind") != "framework"]
    if not research:
        return {}

    score_map: dict[int, dict] = {}
    batches = [
        research[i : i + SCORE_BATCH_SIZE] for i in range(0, len(research), SCORE_BATCH_SIZE)
    ]

    for batch_no, batch in enumerate(batches, 1):
        print(f"   评分批次 {batch_no}/{len(batches)}（{len(batch)} 条）")
        data = _call_llm_json(
            _score_prompt(batch), max_tokens=LLM_SCORE_MAX_TOKENS, temperature=0.2
        )
        got: dict[int, dict] = {}
        if isinstance(data, dict) and isinstance(data.get("scores"), list):
            for item in data["scores"]:
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("index"))
                except (TypeError, ValueError):
                    continue
                got[idx] = item

        for rec in batch:
            raw = got.get(rec["index"])
            if raw:
                score_map[rec["index"]] = _sanitize_score(raw, rec)
            else:
                print(f"   ⚠️ 条目 {rec['index']} 缺少评分，使用启发式兜底")
                score_map[rec["index"]] = _heuristic_score(rec)

    return score_map


# ================= 10. 第二次 LLM 调用：成稿 =================
TRACK_NAMES = [
    "🤖 Agentic RL / Coding Agent",
    "🔄 RSI / 自进化",
    "🧠 强化学习 (RL)",
    "🏋️ LLM 训练/对齐",
    "🛠️ 训练框架动态",
]

TRACK_KEYS = {
    "framework": "🛠️ 训练框架动态",
    "rsi": "🔄 RSI / 自进化",
    "coding": "🤖 Agentic RL / Coding Agent",
    "llm_training": "🏋️ LLM 训练/对齐",
    "rl": "🧠 强化学习 (RL)",
}

# 关键词 tag -> 赛道 key。注意训练类的 tag 叫 "training"，赛道 key 叫 "llm_training"。
TAG_TO_TRACK = {
    "coding": "coding",
    "rsi": "rsi",
    "rl": "rl",
    "training": "llm_training",
}
TRACK_TO_TAG = {track: tag for tag, track in TAG_TO_TRACK.items()}


def _track_key(name: str) -> str:
    raw = str(name or "")
    low = raw.lower()
    if "训练框架" in raw or "framework" in low:
        return "framework"
    if "rsi" in low or "自进化" in raw:
        return "rsi"
    if "coding" in low or "agentic" in low or "agent" in low:
        return "coding"
    if "对齐" in raw or "llm" in low and "训练" in raw:
        return "llm_training"
    if "强化学习" in raw or re.search(r"\brl\b", low):
        return "rl"
    return "other"


REPORT_JSON_TEMPLATE = r"""
{
  "report_date": "DATE_PLACEHOLDER",
  "executive_summary": {
    "rl": "强化学习(RL)本周最重要进展（1-2 句）",
    "agentic_rl": "Coding Agent / Agentic RL 本周最重要进展（1-2 句）",
    "llm_training": "LLM 训练与对齐本周最重要进展（1-2 句）",
    "rsi_self_evolution": "RSI / 自进化本周最重要进展（1-2 句；若候选不足 2 篇请写明篇数）",
    "framework_updates": "训练/Agent 框架本周 GitHub 动态（1-2 句，无更新写“本周无重要框架更新”）"
  },
  "cross_insights": [
    {"title": "洞察标题", "content": "洞察内容，2-4 句"}
  ],
  "paper_tracks": [
    {
      "track_name": "🤖 Agentic RL / Coding Agent",
      "recommended": [
        {
          "title": "论文标题",
          "url": "链接",
          "authors": "作者信息",
          "published": "发布日期",
          "total_score": 88,
          "score_breakdown": {
            "institution_authority": 17,
            "keyword_relevance": 33,
            "timeliness": 18,
            "category_match": 9,
            "title_heat": 8
          },
          "core_contribution": "核心贡献：问题→方法→结果，100-150 字，严格来自摘要",
          "technical_highlights": "技术亮点，1-2 句",
          "differentiation": "与现有工作的差异，1-2 句",
          "code_availability": "代码/复现信息；没有就写“摘要未提及”",
          "application_direction": "落地方向，1 句",
          "difficulty": "Low"
        }
      ],
      "worth_knowing": [
        {
          "title": "论文标题",
          "url": "链接",
          "one_line_summary": "一句话总结",
          "highlights": "亮点",
          "application_tip": "落地提示"
        }
      ]
    },
    {
      "track_name": "🔄 RSI / 自进化",
      "recommended": [],
      "worth_knowing": []
    },
    {
      "track_name": "🧠 强化学习 (RL)",
      "recommended": [],
      "worth_knowing": []
    },
    {
      "track_name": "🏋️ LLM 训练/对齐",
      "recommended": [],
      "worth_knowing": []
    },
    {
      "track_name": "🛠️ 训练框架动态",
      "recommended": [
        {
          "title": "框架名称及版本",
          "url": "GitHub Release 链接",
          "authors": "N/A",
          "published": "发布日期",
          "total_score": "N/A",
          "score_breakdown": {
            "institution_authority": "N/A",
            "keyword_relevance": "N/A",
            "timeliness": "N/A",
            "category_match": "N/A",
            "title_heat": "N/A"
          },
          "core_contribution": "核心更新内容，1-2 句",
          "technical_highlights": "重要新特性",
          "differentiation": "N/A",
          "code_availability": "N/A",
          "application_direction": "N/A",
          "difficulty": "N/A"
        }
      ],
      "worth_knowing": []
    }
  ],
  "top_papers": [
    {"title": "论文标题", "url": "链接", "reason": "推荐理由，2-3 句"}
  ]
}
"""


def _report_pool(papers: list[dict], score_map: dict[int, dict]) -> list[dict]:
    research = [p for p in papers if p.get("kind") != "framework"]
    frameworks = [p for p in papers if p.get("kind") == "framework"]

    research = [
        p
        for p in research
        if score_map.get(p["index"], {}).get("recommendation") != "reject"
    ]
    research.sort(key=lambda p: score_map.get(p["index"], {}).get("total_score", 0), reverse=True)
    frameworks.sort(key=lambda p: str(p.get("published") or ""), reverse=True)

    # 按赛道配额取样：每个赛道先拿自己的名额，某个赛道候选不够时再用剩余最高分补齐。
    buckets: dict[str, list[dict]] = defaultdict(list)
    for p in research:
        buckets[p.get("topic", "llm_training")].append(p)

    selected: list[dict] = []
    picked: set[int] = set()
    for topic in BUCKET_ORDER:
        room = REPORT_PAPER_LIMIT - len(selected)
        if room <= 0:
            break
        for p in buckets.get(topic, [])[: min(POOL_QUOTA.get(topic, 0), room)]:
            selected.append(p)
            picked.add(p["index"])

    if len(selected) < REPORT_PAPER_LIMIT:
        for p in research:
            if len(selected) >= REPORT_PAPER_LIMIT:
                break
            if p["index"] in picked:
                continue
            selected.append(p)
            picked.add(p["index"])

    selected.sort(
        key=lambda p: score_map.get(p["index"], {}).get("total_score", 0), reverse=True
    )
    pool = selected[:REPORT_PAPER_LIMIT] + frameworks[:6]
    pool.sort(
        key=lambda p: (
            p.get("kind") == "framework",
            -score_map.get(p["index"], {}).get("total_score", 0),
        )
    )
    return pool


def _report_prompt(pool: list[dict], score_map: dict[int, dict], report_date: str) -> str:
    blocks = []
    for p in pool:
        s = score_map.get(p["index"], {})
        score_info = ""
        if s and s.get("total_score") is not None:
            score_info = (
                f"- 预评分：{s.get('total_score')}，赛道={s.get('track')}，"
                f"建议={s.get('recommendation')}，判据={s.get('reason', '')}\n"
                f"- 评分明细：{json.dumps(s.get('score_breakdown', {}), ensure_ascii=False)}\n"
            )
        focus = ", ".join(
            sorted(
                {
                    {"rsi": "RSI", "coding": "CodingAgent", "rl": "RL",
                     "training": "训练", "agent": "Agent"}.get(t, t)
                    for t in (p.get("tags") or [])
                }
            )
        )
        code_hint = f"- 疑似代码仓库：{p['code_url']}\n" if p.get("code_url") else ""
        blocks.append(
            f"条目{p['index']}：\n"
            f"- 类型：{'训练/Agent 框架更新' if p.get('kind') == 'framework' else '学术论文'}\n"
            f"- 来源：{p.get('source', '')}{(' / ' + p['venue']) if p.get('venue') else ''}\n"
            f"- 标题：{p['title']}\n"
            f"- 链接：{p['url']}\n"
            f"- 作者：{', '.join((p.get('authors') or [])[:6]) or 'N/A'}\n"
            f"- 摘要/Release Note：{(p.get('abstract') or '')[:1300]}\n"
            f"- 发布：{p.get('published', '')}\n"
            f"- 分类：{p.get('categories', '')}\n"
            f"- 关键词命中：{focus or 'N/A'}\n"
            f"{code_hint}{score_info}\n"
        )

    template = REPORT_JSON_TEMPLATE.replace("DATE_PLACEHOLDER", report_date)
    quota_lines = "\n".join(
        f"  · {TRACK_KEYS[key]} 赛道 ≥ {TRACK_MIN[key]} 篇"
        for key in ("coding", "rsi", "rl", "llm_training")
    )
    return f"""# 角色
你是 AI 前沿论文评审专家兼周报编辑，只做四类内容：Coding Agent、RSI/自进化、LLM 强化学习、LLM 训练对齐。

⚠️ 不关注机器人、具身智能硬件、自动驾驶、世界模型（World Model）方向。

# 任务
基于下面的候选池（已预评分）生成中文周报 JSON：
- 从学术论文里挑 {REPORT_TARGET_MIN}-{REPORT_TARGET_MAX} 篇质量最高的，分到 🤖 Agentic RL / Coding Agent、🔄 RSI / 自进化、🧠 强化学习 (RL)、🏋️ LLM 训练/对齐 四个赛道的「强烈推荐」或「值得知道」
- 框架更新条目只能进 🛠️ 训练框架动态 赛道，评分字段填 "N/A"
- 每篇论文必须有 url、authors、published、total_score、score_breakdown（照抄预评分，不要改分）
- 赛道配额（候选足够时必须满足，四个赛道都必须写，不允许整段留空）：
{quota_lines}
- 每个赛道内部：得分最高的 1-2 篇放「强烈推荐」，其余放「值得知道」
- top_papers 给 {TOP_PAPERS_COUNT} 篇，reason 说明为什么值得读
- cross_insights 给 2-3 条跨赛道洞察（例如 RSI 与 Agentic RL 的合流、自生成数据在代码任务上的迁移）

# 绝对真实性
「核心贡献」「技术亮点」只能来自给定摘要，禁止编造数字、指标、结论、机构。摘要没提代码就写“摘要未提及”。

# 输出
严格按下面的 JSON 结构，纯 JSON，不要任何解释文字或 Markdown 代码块：

{template}

# 候选池
{''.join(blocks)}
"""


def _normalize_report(report: dict) -> dict:
    if not isinstance(report, dict):
        report = {}

    report.setdefault("report_date", datetime.now().strftime("%Y-%m-%d"))
    summary = report.get("executive_summary")
    if not isinstance(summary, dict):
        summary = {}
    for key in ("rl", "agentic_rl", "llm_training", "rsi_self_evolution", "framework_updates"):
        if not summary.get(key):
            summary[key] = "本周无显著更新"
    report["executive_summary"] = summary

    if not isinstance(report.get("cross_insights"), list):
        report["cross_insights"] = []

    tracks = report.get("paper_tracks")
    if not isinstance(tracks, list):
        tracks = []

    canonical = {
        "coding": {"track_name": TRACK_KEYS["coding"], "recommended": [], "worth_knowing": []},
        "rsi": {"track_name": TRACK_KEYS["rsi"], "recommended": [], "worth_knowing": []},
        "rl": {"track_name": TRACK_KEYS["rl"], "recommended": [], "worth_knowing": []},
        "llm_training": {
            "track_name": TRACK_KEYS["llm_training"],
            "recommended": [],
            "worth_knowing": [],
        },
        "framework": {
            "track_name": TRACK_KEYS["framework"],
            "recommended": [],
            "worth_knowing": [],
        },
    }
    extras: list[dict] = []

    for track in tracks:
        if not isinstance(track, dict):
            continue
        key = _track_key(track.get("track_name", ""))
        if key not in canonical:
            extras.append(track)
            continue
        for field in ("recommended", "worth_knowing"):
            items = track.get(field)
            if isinstance(items, list):
                canonical[key][field].extend(i for i in items if isinstance(i, dict))

    report["paper_tracks"] = [canonical[k] for k in ("coding", "rsi", "rl", "llm_training", "framework")] + extras
    if not isinstance(report.get("top_papers"), list):
        report["top_papers"] = []
    return report


def _enforce_framework_track(report: dict) -> dict:
    tracks = report.get("paper_tracks", [])
    framework_titles: set[str] = set()
    for track in tracks:
        if _track_key(track.get("track_name", "")) == "framework":
            for item in track.get("recommended", []):
                title = str(item.get("title", ""))
                if title:
                    framework_titles.add(_norm_title(title))

    for track in tracks:
        if _track_key(track.get("track_name", "")) == "framework":
            continue
        for field in ("recommended", "worth_knowing"):
            items = track.get(field)
            if not isinstance(items, list):
                continue
            track[field] = [
                item
                for item in items
                if not (
                    str(item.get("title", "")).startswith("[Framework Update]")
                    or _norm_title(str(item.get("title", ""))) in framework_titles
                )
            ]

    report["top_papers"] = [
        item
        for item in report.get("top_papers", [])
        if not str(item.get("title", "")).startswith("[Framework Update]")
        and _norm_title(str(item.get("title", ""))) not in framework_titles
    ]
    return report


def _enforce_exclusions(report: dict) -> dict:
    def is_rejected(*texts: str) -> bool:
        blob = " ".join(t for t in texts if t)
        if not blob:
            return False
        title_low = blob.lower()
        return any(rx.search(title_low) for rx in ROBOT_TITLE_RX)

    for track in report.get("paper_tracks", []):
        for field in ("recommended", "worth_knowing"):
            items = track.get(field)
            if not isinstance(items, list):
                continue
            track[field] = [
                item
                for item in items
                if not is_rejected(
                    str(item.get("title", "")),
                    str(item.get("one_line_summary", "")),
                    str(item.get("core_contribution", "")),
                )
            ]

    report["top_papers"] = [
        item
        for item in report.get("top_papers", [])
        if not is_rejected(str(item.get("title", "")), str(item.get("reason", "")))
    ]
    return report


def _title_key(item: dict) -> str:
    return _norm_title(str(item.get("title", "")))


def _dedupe_tracks(report: dict) -> dict:
    seen: set[str] = set()
    for track in report.get("paper_tracks", []):
        for field in ("recommended", "worth_knowing"):
            items = track.get(field)
            if not isinstance(items, list):
                continue
            unique: list[dict] = []
            for item in items:
                key = _title_key(item)
                if key and key not in seen:
                    seen.add(key)
                    unique.append(item)
            track[field] = unique

    top: list[dict] = []
    seen_top: set[str] = set()
    for item in report.get("top_papers", []):
        key = _title_key(item)
        if key and key not in seen_top:
            seen_top.add(key)
            top.append(item)
    report["top_papers"] = top
    return report


def _sort_tracks(report: dict) -> dict:
    for track in report.get("paper_tracks", []):
        if _track_key(track.get("track_name", "")) == "framework":
            continue
        for field in ("recommended", "worth_knowing"):
            items = track.get(field)
            if not isinstance(items, list):
                continue
            items.sort(
                key=lambda i: -(
                    i["total_score"]
                    if isinstance(i.get("total_score"), (int, float))
                    else 0
                )
            )
    return report


def _attach_metadata(report: dict, papers: list[dict]) -> dict:
    by_title = {_norm_title(p["title"]): p for p in papers}

    for track in report.get("paper_tracks", []):
        for field in ("recommended", "worth_knowing"):
            for item in track.get(field) or []:
                if not isinstance(item, dict):
                    continue
                rec = by_title.get(_title_key(item))
                if not rec:
                    continue
                item["source"] = rec.get("source", "")
                if rec.get("venue"):
                    item["venue"] = rec["venue"]
                if rec.get("code_url") and not item.get("code_availability"):
                    item["code_availability"] = rec["code_url"]
                # LLM 偶尔漏写这几个字段，用候选元数据兜一下，避免渲染出空白行
                if not item.get("authors"):
                    item["authors"] = ", ".join((rec.get("authors") or [])[:6]) or "N/A"
                if not item.get("published"):
                    item["published"] = str(rec.get("published") or "")[:10] or "N/A"
                if item.get("total_score") in (None, ""):
                    item["total_score"] = 0
    return report


def _track_count(track: dict) -> int:
    return len(track.get("recommended") or []) + len(track.get("worth_knowing") or [])


def _locate_item(report: dict, title_key: str) -> tuple[dict, str, int] | None:
    for track in report.get("paper_tracks", []):
        if _track_key(track.get("track_name", "")) == "framework":
            continue
        for field in ("recommended", "worth_knowing"):
            for idx, item in enumerate(track.get(field) or []):
                if _title_key(item) == title_key:
                    return track, field, idx
    return None


def _auto_worth_knowing(rec: dict) -> dict:
    abstract = (rec.get("abstract") or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s", abstract) if s.strip()]
    summary = (sentences[0][:120] if sentences else "") or "见原文摘要"
    highlights = " ".join(sentences[1:])[:160] if len(sentences) > 1 else ""
    return {
        "title": rec["title"],
        "url": rec.get("url", ""),
        "one_line_summary": summary,
        "highlights": highlights,
        "application_tip": "",
    }


def _fill_backfill_meta(item: dict, rec: dict, score: dict) -> dict:
    """补位条目没有 LLM 写的字段，用候选元数据填上，避免渲染成空白行。"""
    authors = rec.get("authors") or []
    if not item.get("authors"):
        item["authors"] = ", ".join(authors[:6]) if authors else "N/A"
    if not item.get("published"):
        item["published"] = str(rec.get("published") or "")[:10] or "N/A"
    if item.get("total_score") in (None, ""):
        item["total_score"] = score.get("total_score", 0)
    if not item.get("score_breakdown"):
        item["score_breakdown"] = score.get("score_breakdown") or {}
    return item


def _is_excluded_paper(rec: dict) -> bool:
    """与 _postprocess 同一套机器人规则，补位前再判一次，避免刚删掉的又被捞回来。"""
    return _robotics_score(
        rec.get("title") or "", rec.get("abstract") or "", rec.get("categories") or ""
    ) >= 3


def _is_misplaced(rec: dict, src_track: dict) -> bool:
    """条目是否放错了赛道：源赛道对应的关键词在它的 tags 里根本不存在。"""
    src_tag = TRACK_TO_TAG.get(_track_key(src_track.get("track_name", "")))
    if not src_tag:
        return False
    return src_tag not in (rec.get("tags") or set())


def _ensure_minimums(report: dict, papers: list[dict], score_map: dict[int, dict]) -> dict:
    """LLM 漏掉关键赛道时，用候选池确定性补位：优先把错位条目挪回，再补新条目。"""
    tracks = {_track_key(t.get("track_name", "")): t for t in report.get("paper_tracks", [])}

    for track_key in ("coding", "rsi", "rl", "llm_training"):
        need = TRACK_MIN.get(track_key, 0)
        tag = TRACK_TO_TAG.get(track_key)
        track = tracks.get(track_key)
        if not track or need <= 0 or not tag:
            continue
        if _track_count(track) >= need:
            continue

        candidates = [
            p
            for p in papers
            if p.get("kind") != "framework"
            and tag in (p.get("tags") or set())
            and not _is_excluded_paper(p)
        ]
        candidates.sort(
            key=lambda p: score_map.get(p["index"], {}).get("total_score", 0), reverse=True
        )

        for rec in candidates:
            if _track_count(track) >= need:
                break
            title_key = _title_key(rec)
            located = _locate_item(report, title_key)

            if located and located[0] is track:
                continue  # 已经在目标赛道
            if located and not _is_misplaced(rec, located[0]):
                continue  # 它本来就在一个说得过去的赛道，别来回搬，直接补新条目

            if located:
                src_track, field, idx = located
                item = src_track[field].pop(idx)
                target_field = field  # 保留原来的「强烈推荐 / 值得知道」位置
            else:
                item = _auto_worth_knowing(rec)
                target_field = "worth_knowing"  # 新补的没有 LLM 正文，只放「值得知道」

            _fill_backfill_meta(item, rec, score_map.get(rec["index"], {}))
            track.setdefault(target_field, []).append(item)

        if _track_count(track) < need:
            print(f"   ⚠️ {track_key} 赛道候选不足（{_track_count(track)}/{need}）")

    # top_papers 数量兜底
    if len(report.get("top_papers") or []) < 8:
        existing = {_title_key(t) for t in report["top_papers"]}
        for track in report.get("paper_tracks", []):
            if _track_key(track.get("track_name", "")) == "framework":
                continue
            for item in track.get("recommended") or []:
                if len(report["top_papers"]) >= 8:
                    break
                if _title_key(item) in existing:
                    continue
                existing.add(_title_key(item))
                report["top_papers"].append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "reason": (item.get("core_contribution") or "")[:160],
                    }
                )
    return report


def generate_report_with_llm(papers: list[dict], score_map: dict[int, dict]) -> dict | None:
    if not papers:
        return None

    report_date = datetime.now().strftime("%Y-%m-%d")
    pool = _report_pool(papers, score_map)
    if not pool:
        print("❌ 候选池为空，无法生成周报。")
        return None

    prompt = _report_prompt(pool, score_map, report_date)
    print(f"   成稿输入 {len(pool)} 条（约 {len(prompt) // 4} tokens）")
    data = _call_llm_json(prompt, max_tokens=LLM_REPORT_MAX_TOKENS, temperature=0.2)
    if not isinstance(data, dict):
        return None

    report = _normalize_report(data)
    report = _enforce_framework_track(report)
    report = _enforce_exclusions(report)
    report = _dedupe_tracks(report)
    report = _ensure_minimums(report, papers, score_map)
    report = _attach_metadata(report, papers)
    report = _sort_tracks(report)
    return report


# ================= 11. Markdown 渲染 =================
MD_FIELDS = {
    "core_contribution",
    "technical_highlights",
    "differentiation",
    "code_availability",
    "application_direction",
    "one_line_summary",
    "highlights",
    "application_tip",
    "content",
    "reason",
    "rl",
    "agentic_rl",
    "llm_training",
    "rsi_self_evolution",
    "framework_updates",
}


def process_markdown_to_html(report_data: dict) -> dict:
    md = markdown.Markdown(extensions=["extra", "sane_lists"])

    def convert(obj: Any, key: str | None = None) -> Any:
        if isinstance(obj, dict):
            return {k: convert(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i, key) for i in obj]
        if isinstance(obj, str) and key in MD_FIELDS:
            rendered = md.convert(obj)
            if rendered.startswith("<p>") and rendered.endswith("</p>"):
                return rendered[3:-4]
            return rendered
        return obj

    return convert(report_data)


def render_html(report_data: dict) -> None:
    os.makedirs("templates", exist_ok=True)
    template_path = os.path.join("templates", "report.html")
    if not os.path.exists(template_path):
        print(f"❌ 模板文件不存在: {template_path}（保留原模板即可）")
        return

    env = Environment(loader=FileSystemLoader("templates"), autoescape=False)
    template = env.get_template("report.html")
    html_content = template.render(**report_data)

    with open("index.html", "w", encoding="utf-8") as handle:
        handle.write(html_content)
    print("✅ 精美 HTML 周报已生成: index.html")


def save_as_markdown(report_data: dict) -> str:
    os.makedirs("reports", exist_ok=True)
    date_str = report_data.get("report_date", datetime.now().strftime("%Y-%m-%d"))
    filename = f"reports/{date_str}.md"

    md = f"# 🤖 AI 前沿周报 - {date_str}\n\n"
    md += "## 📌 执行摘要\n\n"
    summary = report_data.get("executive_summary", {})
    md += f"- 🤖 **Coding Agent / Agentic RL**: {summary.get('agentic_rl', '本周无显著更新')}\n"
    md += f"- 🔄 **RSI / 自进化**: {summary.get('rsi_self_evolution', '本周无显著更新')}\n"
    md += f"- 🧠 **强化学习 (RL)**: {summary.get('rl', '本周无显著更新')}\n"
    md += f"- 🏋️ **LLM 训练/对齐**: {summary.get('llm_training', '本周无显著更新')}\n"
    md += f"- 🛠️ **框架动态**: {summary.get('framework_updates', '本周无显著更新')}\n\n"

    if report_data.get("cross_insights"):
        md += "## 💡 跨领域洞察\n\n"
        for insight in report_data["cross_insights"]:
            md += f"### {insight.get('title', '')}\n{insight.get('content', '')}\n\n"

    for track in report_data.get("paper_tracks", []):
        md += f"## 📚 {track['track_name']}\n\n"

        for paper in track.get("recommended") or []:
            md += f"### 🌟 [{paper['title']}]({paper['url']})\n\n"
            meta = f"**作者**: {paper.get('authors', 'N/A')} | **发布**: {paper.get('published', 'N/A')}"
            if paper.get("source"):
                meta += f" | **来源**: {paper['source']}"
            md += meta + "\n\n"

            breakdown = paper.get("score_breakdown") or {}
            if str(breakdown.get("institution_authority")) == "N/A":
                md += "*<sub>📊 框架更新，不参与学术评分</sub>*\n\n"
            else:
                md += (
                    f"*<sub>📊 评分明细: 权威 {breakdown.get('institution_authority', '-')}"
                    f" | 相关 {breakdown.get('keyword_relevance', '-')}"
                    f" | 时效 {breakdown.get('timeliness', '-')}"
                    f" | 分类 {breakdown.get('category_match', '-')}"
                    f" | 热度 {breakdown.get('title_heat', '-')}"
                    f" ➔ **总分: {paper.get('total_score', 'N/A')}**</sub>*\n\n"
                )

            md += f"{paper.get('core_contribution', '')}\n\n"
            if paper.get("technical_highlights"):
                md += f"**技术亮点**: {paper['technical_highlights']}\n\n"
            if paper.get("differentiation"):
                md += f"**与现有工作的差异**: {paper['differentiation']}\n\n"
            if paper.get("code_availability"):
                md += f"**代码/复现**: {paper['code_availability']}\n\n"
            md += f"**落地难度**: {paper.get('difficulty', 'N/A')}\n\n---\n\n"

        if track.get("worth_knowing"):
            md += "### 📖 值得知道\n\n"
            for paper in track["worth_knowing"]:
                md += f"- **[{paper['title']}]({paper['url']})**: {paper.get('one_line_summary', '')}\n"
                if paper.get("highlights"):
                    md += f"  - ✨ {paper['highlights']}\n"
                if paper.get("application_tip"):
                    md += f"  - 💡 {paper['application_tip']}\n"
            md += "\n"

    if report_data.get("top_papers"):
        md += "## 🏆 值得深入阅读的 Top Papers\n\n"
        for i, paper in enumerate(report_data["top_papers"], 1):
            md += f"{i}. **[{paper['title']}]({paper['url']})**\n   > {paper.get('reason', '')}\n\n"

    with open(filename, "w", encoding="utf-8") as handle:
        handle.write(md)
    print(f"✅ Markdown 周报已保存: {filename}")
    return filename


# ================= 12. 推送 =================
def push_notification(page_url: str) -> None:
    if not WEBHOOK_URL:
        print("⚠️ 未配置 WEBHOOK_URL，跳过推送。")
        return

    payload = {
        "msgtype": "text",
        "text": {"content": f"🚀 本周 AI 前沿周报已生成！\n✨ 点击查看网页版：{page_url}"},
    }
    try:
        requests.post(WEBHOOK_URL, json=payload, timeout=HTTP_TIMEOUT)
        print("✅ 推送通知已发送")
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ 推送失败: {exc}")


# ================= 13. 主流程 =================
def _source_stats(papers: list[dict]) -> str:
    counter = Counter(p.get("source", "?") for p in papers)
    topics = Counter(p.get("topic", "?") for p in papers if p.get("kind") != "framework")
    return (
        "来源: " + ", ".join(f"{k}={v}" for k, v in counter.items())
        + " | 主题: " + ", ".join(f"{k}={v}" for k, v in topics.items())
    )


def _save_candidates(papers: list[dict]) -> str:
    os.makedirs("data", exist_ok=True)
    path = f"data/candidates_{TODAY.isoformat()}.json"
    serializable = [
        {k: (sorted(v) if isinstance(v, set) else v) for k, v in p.items() if k != "published_date"}
        for p in papers
    ]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(serializable, handle, ensure_ascii=False, indent=2, default=str)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 前沿周报（多源版）")
    parser.add_argument("--collect-only", action="store_true", help="只采集，不调用 LLM")
    parser.add_argument("--days", type=int, default=None, help="覆盖 RECENT_DAYS")
    args = parser.parse_args()

    global RECENT_DAYS
    if args.days:
        RECENT_DAYS = args.days

    started = time.time()
    print("1. 正在采集多源论文与框架更新...")
    papers = collect_candidates()
    research = [p for p in papers if p.get("kind") != "framework"]
    frameworks = [p for p in papers if p.get("kind") == "framework"]
    print(f"   候选 {len(papers)} 条（学术 {len(research)} / 框架 {len(frameworks)}）")
    print(f"   {_source_stats(papers)}")

    if not papers:
        print("❌ 未找到条目，退出。")
        raise SystemExit(0)

    candidates_path = _save_candidates(papers)
    print(f"   候选快照: {candidates_path}")

    if args.collect_only:
        for paper in papers[:30]:
            print(f"   [{paper['index']}] ({paper.get('source')}) {paper['title'][:90]}")
        print(f"✅ 采集完成，用时 {time.time() - started:.1f}s")
        return

    if not LLM_API_KEY:
        print("❌ 未配置 LLM_API_KEY（或用 --collect-only 只采集）")
        raise SystemExit(1)

    print("2. 第一次 LLM 调用：分批评分与赛道分类...")
    score_map = score_papers(papers)
    print(f"   已评分 {len(score_map)} 条")

    print("3. 第二次 LLM 调用：生成完整周报...")
    report_data = generate_report_with_llm(papers, score_map)
    if not report_data:
        print("❌ 大模型未能返回有效 JSON，请检查 API 配置或重试。")
        raise SystemExit(1)

    print("4. 渲染 HTML...")
    render_html(process_markdown_to_html(report_data))

    print("5. 生成 Markdown 归档...")
    save_as_markdown(report_data)

    owner = os.getenv("GITHUB_REPOSITORY_OWNER", "")
    repo_full = os.getenv("GITHUB_REPOSITORY", "")
    if owner and repo_full:
        page_url = f"https://{owner}.github.io/{repo_full.split('/')[-1]}/"
    else:
        page_url = "（本地运行，未配置 GitHub Pages 地址）"

    push_notification(page_url)
    print(f"✅ 全部完成，用时 {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()

# import os
# import re
# import json
# import time
# import requests
# import feedparser
# import markdown
# from datetime import datetime, timedelta
# from typing import Optional
# from jinja2 import Environment, FileSystemLoader

# # ================= 1. 配置区 =================
# LLM_API_KEY = os.getenv("LLM_API_KEY")
# LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
# LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
# WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

# HTTP_TIMEOUT = 30
# HTTP_RETRIES = 3
# RECENT_DAYS = 7
# TOP_PAPERS_COUNT = "8-12"

# # ===== arXiv 查询：分类锚定 + 布尔表达式 =====
# # 不再依赖标题/摘要的宽泛子串匹配，而是用 cat: 限定方向，再用布尔表达式捕捉具体内容。
# ARXIV_QUERIES = [
#     # Coding Agent：软件工程 + NLP/LLM + AI 三个入口
#     'cat:cs.SE AND (abs:agent OR abs:"code generation" OR abs:"program repair" OR abs:"issue resolution")',
#     'cat:cs.CL AND (abs:"coding agent" OR abs:"code agent" OR abs:"software engineering" OR abs:"repo-level")',
#     'cat:cs.AI AND (abs:agent OR abs:planning) AND (abs:code OR abs:program)',
#     # RSI：直接使用 recursive self-improvement 及相关强信号，排除一次性的 self-refine/reflexion
#     'ti:"recursive self-improvement" OR abs:"recursive self-improvement"',
#     'abs:"self-evolving" OR abs:"self-evolution"',
#     'abs:"self-rewarding" OR abs:"self-play"',
#     'abs:"godel machine" OR abs:"self-referential"',
#     'abs:"self-generated data" OR abs:"self-improvement loop"',
# ]

# # 弱 RSI 信号：不作为 arXiv 查询条件，仅在已入选论文中做“赛道归类”时使用
# WEAK_RSI_KEYWORDS = [
#     "self-refine", "self refine", "reflexion", "self-debug", "self debug",
#     "self-instruct", "self instruct",
# ]

# # 长关键词（用于 HF Daily Papers 的补充过滤，arXiv 源不依赖此列表）
# SUBSTRING_KEYWORDS = [
#     "reinforcement learning", "agentic", "llm agent", "coding agent",
#     "multi-agent", "tool agent", "llm training", "alignment", "reward model",
# ]

# RL_EXACT_PATTERN = re.compile(r"\b(rl|rlhf|grpo|ppo|dpo)\b", re.IGNORECASE)

# # ===== 排除关键词：机器人 / 具身 / 世界模型 =====
# EXCLUDE_PATTERN = re.compile(
#     r"\b("
#     r"robots?|robotics?|robotic|"
#     r"embodied|embodiment|"
#     r"humanoid|quadruped|bipedal|"
#     r"locomotion|grasping|dexterous|"
#     r"autonomous driving|self-driving|"
#     r"world[- ]models?|world simulator|"
#     r"vision-language-action|vla"
#     r")\b",
#     re.IGNORECASE,
# )

# # ===== GitHub 源：在 verl / ms-swift 之外，补充 RSI 基准与 coding agent 核心仓库 =====
# GITHUB_REPOS = [
#     # 原有训练框架（保留）
#     "volcengine/verl",
#     "modelscope/ms-swift",
#     # RSI 基准与框架
#     "scaleapi/rsi-benchmark",
#     "quqxui/RSI-Flow",
#     # Coding Agent 代表性仓库
#     "SWE-agent/SWE-agent",
# ]


# # ================= 2. 通用工具 =================
# def http_get_with_retry(url, **kwargs):
#     last_err = None
#     for attempt in range(HTTP_RETRIES):
#         try:
#             resp = requests.get(url, timeout=HTTP_TIMEOUT, **kwargs)
#             return resp
#         except Exception as e:
#             last_err = e
#             if attempt < HTTP_RETRIES - 1:
#                 time.sleep(2 ** attempt)
#     print(f"⚠️ 请求失败 {url}: {last_err}")
#     return None


# def call_llm(prompt, temperature=0.2, max_tokens=8000):
#     headers = {
#         "Authorization": f"Bearer {LLM_API_KEY}",
#         "Content-Type": "application/json",
#     }
#     payload = {
#         "model": LLM_MODEL,
#         "messages": [{"role": "user", "content": prompt}],
#         "temperature": temperature,
#         "max_tokens": max_tokens,
#     }
#     for attempt in range(HTTP_RETRIES):
#         try:
#             resp = requests.post(
#                 f"{LLM_BASE_URL}/chat/completions",
#                 headers=headers,
#                 json=payload,
#                 timeout=HTTP_TIMEOUT * 4,
#             )
#             resp.raise_for_status()
#             data = resp.json()
#             if "choices" not in data or not data["choices"]:
#                 print(f"❌ LLM 响应异常: {data}")
#                 return None
#             return data["choices"][0]["message"]["content"].strip()
#         except Exception as e:
#             print(f"⚠️ LLM 调用失败 (attempt {attempt + 1}): {e}")
#             if attempt < HTTP_RETRIES - 1:
#                 time.sleep(2 ** attempt)
#     return None


# def parse_json_response(content):
#     if not content:
#         return None
#     content = content.replace("```json", "").replace("```", "").strip()
#     try:
#         return json.loads(content)
#     except json.JSONDecodeError:
#         try:
#             from json_repair import repair_json
#             return json.loads(repair_json(content))
#         except Exception as e:
#             print(f"❌ JSON 修复后仍然失败: {e}")
#             print(f"📄 内容末尾 500 字符:\n{content[-500:]}")
#             return None


# def _is_recent(published_str, days=RECENT_DAYS):
#     if not published_str:
#         return True
#     try:
#         pub = datetime.strptime(str(published_str)[:10], "%Y-%m-%d")
#         return (datetime.now() - pub).days <= days
#     except Exception:
#         return True


# def _has_exclusion(text: str) -> bool:
#     """在标题或摘要全文上独立检查排除模式，任一命中即视为需要丢弃。"""
#     return bool(EXCLUDE_PATTERN.search(text or ""))


# # ================= 3. 论文获取：多源聚合 =================

# def _fetch_arxiv_papers() -> list[dict]:
#     """
#     按分类锚定的布尔查询从 arXiv 拉取论文。
#     arXiv 返回 Atom XML，使用 feedparser 解析。
#     """
#     base = "https://export.arxiv.org/api/query"
#     results = []
#     seen_ids = set()

#     for query in ARXIV_QUERIES:
#         params = {
#             "search_query": query,
#             "start": 0,
#             "max_results": 50,
#             "sortBy": "submittedDate",
#             "sortOrder": "descending",
#         }
#         try:
#             resp = http_get_with_retry(base, params=params)
#             if resp is None or resp.status_code != 200:
#                 print(f"⚠️ arXiv 查询失败: {query[:60]}...")
#                 continue
#             feed = feedparser.parse(resp.content)
#         except Exception as e:
#             print(f"⚠️ arXiv 解析失败 [{query[:50]}]: {e}")
#             continue

#         for entry in feed.entries:
#             arxiv_id = entry.get("id", "").split("/abs/")[-1].split("v")[0]
#             if arxiv_id in seen_ids:
#                 continue

#             title = (entry.get("title") or "").strip().replace("\n", " ")
#             summary = (entry.get("summary") or "").strip().replace("\n", " ")
#             published = entry.get("published", "")[:10]

#             # 摘要级排除：标题和摘要分别独立检查，任一中命中即丢弃
#             if _has_exclusion(title) or _has_exclusion(summary):
#                 continue
#             if not _is_recent(published):
#                 continue

#             # 作者处理
#             authors_raw = entry.get("authors", [])
#             author_names = [a.get("name", "") for a in authors_raw if a.get("name")]
#             authors_str = ", ".join(author_names[:3])
#             if len(author_names) > 3:
#                 authors_str += " et al."

#             # 分类
#             categories = entry.get("tags", [])
#             cat_str = ", ".join(t.get("term", "") for t in categories if t.get("term"))
#             if not cat_str:
#                 cat_str = "cs.AI, cs.LG"

#             seen_ids.add(arxiv_id)
#             results.append({
#                 "source": "arxiv_query",
#                 "arxiv_id": arxiv_id,
#                 "title": title,
#                 "url": f"https://arxiv.org/abs/{arxiv_id}",
#                 "authors": authors_str or "N/A",
#                 "abstract": summary,
#                 "published": published,
#                 "categories": cat_str,
#             })

#     return results


# def _fetch_hf_daily() -> list[dict]:
#     """HuggingFace Daily Papers 作为补充源，保留关键词过滤，但排除逻辑更严格。"""
#     url = "https://huggingface.co/api/daily_papers"
#     resp = http_get_with_retry(url)
#     if resp is None or resp.status_code != 200:
#         print("⚠️ HuggingFace Daily Papers 获取失败，跳过该源。")
#         return []

#     papers = resp.json()
#     results = []

#     for item in papers[:60]:
#         paper = item.get("paper", {})
#         title = (paper.get("title") or "").strip()
#         summary = (paper.get("summary") or "").strip()
#         published = paper.get("publishedAt", "") or ""

#         if _has_exclusion(title) or _has_exclusion(summary):
#             continue
#         if not _is_recent(published):
#             continue

#         combined = f"{title} {summary}".lower()
#         matched = bool(RL_EXACT_PATTERN.search(combined)) or any(
#             kw in combined for kw in SUBSTRING_KEYWORDS
#         )
#         if not matched:
#             continue

#         authors_list = paper.get("authors", []) or []
#         if authors_list and isinstance(authors_list[0], dict):
#             author_names = [a.get("name", "") for a in authors_list if isinstance(a, dict)]
#         else:
#             author_names = [a for a in authors_list if isinstance(a, str)]
#         authors_str = ", ".join(author_names[:3])
#         if len(author_names) > 3:
#             authors_str += " et al."

#         arxiv_id = paper.get("id", "")
#         results.append({
#             "source": "hf_daily",
#             "arxiv_id": arxiv_id,
#             "title": title,
#             "url": f"https://huggingface.co/papers/{arxiv_id}",
#             "authors": authors_str or "N/A",
#             "abstract": summary,
#             "published": published[:10],
#             "categories": "cs.AI, cs.LG",
#         })

#     return results


# def _fetch_github_releases() -> list[dict]:
#     """抓取训练框架 / RSI 基准 / Coding Agent 仓库的 latest release。"""
#     results = []
#     for repo in GITHUB_REPOS:
#         try:
#             url = f"https://api.github.com/repos/{repo}/releases/latest"
#             resp = http_get_with_retry(url)
#             if resp is None or resp.status_code != 200:
#                 continue
#             release = resp.json()
#             pub = release.get("published_at", "") or ""
#             if not _is_recent(pub):
#                 continue

#             body = (release.get("body") or "")[:1200]
#             title = f"[Framework Update] {repo} Latest Release: {release.get('name', 'Unknown')}"

#             if _has_exclusion(title) or _has_exclusion(body):
#                 continue

#             results.append({
#                 "source": "github_release",
#                 "arxiv_id": None,
#                 "title": title,
#                 "url": release.get("html_url", f"https://github.com/{repo}"),
#                 "authors": repo,
#                 "abstract": f"Release Note: {body}",
#                 "published": pub[:10],
#                 "categories": "Framework, GitHub",
#             })
#         except Exception as e:
#             print(f"⚠️ 获取 {repo} release 失败: {e}")

#     return results


# def _deduplicate(papers: list[dict]) -> list[dict]:
#     """按 arXiv ID 和标题去重，arXiv 源优先保留。"""
#     seen_ids = set()
#     seen_titles = set()
#     deduped = []

#     # arXiv 源排前面，确保重复时保留 arXiv 版本
#     papers.sort(key=lambda p: 0 if p.get("source") == "arxiv_query" else 1)

#     for p in papers:
#         aid = p.get("arxiv_id")
#         title_key = p["title"].strip().lower()[:120]
#         if aid and aid in seen_ids:
#             continue
#         if title_key in seen_titles:
#             continue
#         if aid:
#             seen_ids.add(aid)
#         seen_titles.add(title_key)
#         deduped.append(p)

#     return deduped


# def _assign_topic_and_index(papers: list[dict]) -> list[dict]:
#     """为每条论文分配 topic 标签和全局 index，供 LLM 评分使用。"""
#     for i, p in enumerate(papers, 1):
#         p["index"] = i
#         combined = f"{p['title']} {p.get('abstract', '')}".lower()

#         if p.get("source") == "github_release":
#             p["topic"] = "Framework Updates"
#             continue

#         # RSI 判定：强信号 → RSI；弱信号（self-refine 等）仅在已入选论文中标记
#         has_strong_rsi = any(
#             kw in combined for kw in [
#                 "recursive self-improvement", "recursive self improvement",
#                 "self-evolving", "self evolving", "self-evolution", "self evolution",
#                 "self-rewarding", "self rewarding", "self-play", "self play",
#                 "godel machine", "self-referential", "self-referential",
#                 "self-generated data", "self-improvement loop",
#             ]
#         )
#         has_weak_rsi = any(kw in combined for kw in WEAK_RSI_KEYWORDS)

#         if has_strong_rsi:
#             p["topic"] = "RSI / Self-Evolution"
#         elif has_weak_rsi:
#             p["topic"] = "RSI / Self-Evolution (Weak)"
#         elif "coding agent" in combined or "code agent" in combined or "swe-bench" in combined:
#             p["topic"] = "Coding Agent"
#         elif "agentic" in combined or "multi-agent" in combined or "tool agent" in combined:
#             p["topic"] = "Agentic RL"
#         else:
#             p["topic"] = "RL & LLM Training"

#     return papers


# def fetch_papers() -> list[dict]:
#     """
#     多源聚合入口：
#     1. arXiv 分类布尔查询（主力，coding agent + RSI 定向召回）
#     2. HuggingFace Daily Papers（补充，关键词过滤）
#     3. GitHub Releases（框架 / RSI 基准 / coding agent 工程动态）
#     → 统一去重、摘要级排除、时效过滤 → 分配 topic 和 index
#     """
#     print("   → 拉取 arXiv（分类布尔查询）...")
#     arxiv_papers = _fetch_arxiv_papers()
#     print(f"      arXiv 返回 {len(arxiv_papers)} 条")

#     print("   → 拉取 HuggingFace Daily Papers ...")
#     hf_papers = _fetch_hf_daily()
#     print(f"      HF Daily 返回 {len(hf_papers)} 条")

#     print("   → 拉取 GitHub Releases ...")
#     gh_releases = _fetch_github_releases()
#     print(f"      GitHub Releases 返回 {len(gh_releases)} 条")

#     merged = arxiv_papers + hf_papers + gh_releases
#     merged = _deduplicate(merged)
#     merged = _assign_topic_and_index(merged)

#     print(f"   多源合并去重后共 {len(merged)} 条")
#     return merged


# # ================= 4. 第一次 LLM 调用：评分筛选 =================
# def score_papers(papers):
#     if not papers:
#         return {}

#     papers_text = ""
#     for p in papers:
#         abstract_text = (p.get("abstract") or "")[:1000]
#         papers_text += (
#             f"条目{p['index']}：\n"
#             f"- 来源：{p.get('source', 'unknown')}\n"
#             f"- 类型：{p.get('topic', 'Paper')}\n"
#             f"- 标题：{p['title']}\n"
#             f"- 摘要：{abstract_text}\n"
#             f"- 发布日期：{p['published']}\n\n"
#         )

#     prompt = f"""# 角色
# 你是AI前沿论文评审专家。请对下列条目进行5维度评分（总分100分），并分配赛道。

# # 排除规则（一票否决，total_score=0, track="reject", recommendation="reject"）
# - 机器人 / 具身智能硬件 / 机械臂 / 运动控制 / 自动驾驶 / 导航 → 直接 reject
# - 世界模型（World Model）、世界模拟器 → 直接 reject
# - 即使 RL 关键词命中，只要核心场景是上述方向，也 reject

# # 评分维度（仅学术论文）
# 1. 机构权威性(30分): 顶校大厂=25-30；知名院校=15-24；普通=5-14
# 2. 关键词相关性(30分): 直接命中(RL, RLHF, GRPO, PPO, agentic, coding agent, LLM training, recursive self-improvement, self-evolving, self-rewarding, self-play 等)=25-30；间接=15-24
# 3. 时效性(20分): 3天内=18-20；1周内=12-17；2周内=6-11
# 4. 分类匹配度(10分): 核心分类(cs.LG, cs.AI, cs.CL, cs.SE, stat.ML)=8-10；相关=4-7
# 5. 标题热度信号(10分): 含突破性关键词=8-10；有一定吸引力=4-7

# # 赛道分类（只能选一个）
# - "rl": 强化学习 (RL)
# - "coding_agent": Coding Agent / SWE-bench / 代码生成与修复
# - "agentic_rl": 通用 Agentic RL / 多智能体系统（非纯 coding）
# - "llm_training": LLM 训练/对齐
# - "rsi": RSI / 自进化（递归自我改进、自举、自生成数据/课程、自我奖励、自修改代码/工具、开放式进化）
# - "framework": 训练框架 / 基准仓库更新（[Framework Update] 开头，不参与评分）
# - "reject": 不相关

# # RSI 判定标准（严格区分强/弱）
# - 强 RSI（递归闭环：自修改、自生成数据再训练、自奖励、开放式进化、Gödel Machine 类）→ track="rsi", recommendation="strong"
# - 弱 RSI（一次性 self-refine / reflexion / self-debug / self-instruct）→ 仅当论文同时涉及 coding agent 或训练闭环时，才归入 track="rsi"，recommendation 最多为 "worth_knowing"；否则按其主要内容归入其他赛道，不要强行放入 RSI。

# # recommendation 字段
# - "strong": 强烈推荐（总分≥80，或赛道内 Top）
# - "worth_knowing": 值得知道（总分 60-79）
# - "reject": 不推荐（<60）

# # 输出 JSON（严格，不要包含 ```json 等 Markdown 标记）
# {{
#   "scores": [
#     {{
#       "index": 1,
#       "total_score": 85,
#       "score_breakdown": {{
#         "institution_authority": 25,
#         "keyword_relevance": 28,
#         "timeliness": 18,
#         "category_match": 8,
#         "title_heat": 6
#       }},
#       "track": "coding_agent",
#       "recommendation": "strong"
#     }}
#   ]
# }}

# # 待评分条目列表
# {papers_text}
# """

#     content = call_llm(prompt, temperature=0.2, max_tokens=16000)
#     data = parse_json_response(content)
#     if not data or "scores" not in data:
#         print("⚠️ 评分结果解析失败，使用空评分继续。")
#         return {}

#     score_map = {}
#     for s in data["scores"]:
#         if isinstance(s, dict) and "index" in s:
#             score_map[s["index"]] = s
#     return score_map


# # ================= 5. 第二次 LLM 调用：生成完整报告 =================
# def generate_report_with_llm(papers, score_map):
#     if not papers:
#         return None

#     current_date = datetime.now().strftime("%Y-%m-%d")

#     papers_text = ""
#     for p in papers:
#         s = score_map.get(p["index"], {})
#         score_info = ""
#         if s and s.get("total_score") is not None:
#             score_info = (
#                 f"- 预评分：总分 {s.get('total_score')}，赛道={s.get('track')}，建议={s.get('recommendation')}\n"
#                 f"- 评分明细：{json.dumps(s.get('score_breakdown', {}), ensure_ascii=False)}\n"
#             )
#         papers_text += (
#             f"条目{p['index']}：\n"
#             f"- 来源：{p.get('source', 'unknown')}\n"
#             f"- 类型：{p.get('topic', 'Paper')}\n"
#             f"- 标题：{p['title']}\n"
#             f"- 链接：{p['url']}\n"
#             f"- 作者/来源：{p['authors']}\n"
#             f"- 摘要/Release Note：{(p.get('abstract') or '')[:1200]}\n"
#             f"- 发布日期：{p['published']}\n"
#             f"- 分类：{p['categories']}\n"
#             f"{score_info}\n"
#         )

#     json_template = """
# {
#   "report_date": "DATE_PLACEHOLDER",
#   "executive_summary": {
#     "rl": "强化学习(RL)领域本周最重要发现（1-2句话）",
#     "coding_agent": "Coding Agent / SWE-bench 领域本周最重要发现（1-2句话）",
#     "agentic_rl": "通用 Agentic RL / 多智能体领域本周最重要发现（1-2句话）",
#     "llm_training": "LLM 训练/对齐领域本周最重要发现（1-2句话）",
#     "rsi_self_evolution": "RSI / 自进化领域本周最重要发现（1-2句话）",
#     "framework_updates": "训练框架 / RSI 基准 / Coding Agent 仓库本周动态总结（1-2句话，若无更新则写'本周无重要更新'）"
#   },
#   "cross_insights": [
#     {"title": "洞察标题", "content": "洞察详细描述"}
#   ],
#   "paper_tracks": [
#     {
#       "track_name": "🧠 强化学习 (RL)",
#       "recommended": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "authors": "作者信息",
#           "published": "发布日期",
#           "total_score": 85,
#           "score_breakdown": {
#             "institution_authority": 25,
#             "keyword_relevance": 28,
#             "timeliness": 18,
#             "category_match": 8,
#             "title_heat": 6
#           },
#           "core_contribution": "核心贡献详述（问题→方法→结果，严格基于原文）",
#           "technical_highlights": "技术亮点",
#           "differentiation": "与现有工作的差异",
#           "code_availability": "代码/复现信息",
#           "application_direction": "落地方向",
#           "difficulty": "Low"
#         }
#       ],
#       "worth_knowing": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "one_line_summary": "一句话总结",
#           "highlights": "亮点",
#           "application_tip": "落地提示"
#         }
#       ]
#     },
#     {
#       "track_name": "💻 Coding Agent",
#       "recommended": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "authors": "作者信息",
#           "published": "发布日期",
#           "total_score": 85,
#           "score_breakdown": {
#             "institution_authority": 25,
#             "keyword_relevance": 28,
#             "timeliness": 18,
#             "category_match": 8,
#             "title_heat": 6
#           },
#           "core_contribution": "核心贡献详述（问题→方法→结果，严格基于原文）",
#           "technical_highlights": "技术亮点",
#           "differentiation": "与现有工作的差异",
#           "code_availability": "代码/复现信息",
#           "application_direction": "落地方向",
#           "difficulty": "Low"
#         }
#       ],
#       "worth_knowing": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "one_line_summary": "一句话总结",
#           "highlights": "亮点",
#           "application_tip": "落地提示"
#         }
#       ]
#     },
#     {
#       "track_name": "🤖 Agentic RL / 多智能体",
#       "recommended": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "authors": "作者信息",
#           "published": "发布日期",
#           "total_score": 85,
#           "score_breakdown": {
#             "institution_authority": 25,
#             "keyword_relevance": 28,
#             "timeliness": 18,
#             "category_match": 8,
#             "title_heat": 6
#           },
#           "core_contribution": "核心贡献详述（问题→方法→结果，严格基于原文）",
#           "technical_highlights": "技术亮点",
#           "differentiation": "与现有工作的差异",
#           "code_availability": "代码/复现信息",
#           "application_direction": "落地方向",
#           "difficulty": "Low"
#         }
#       ],
#       "worth_knowing": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "one_line_summary": "一句话总结",
#           "highlights": "亮点",
#           "application_tip": "落地提示"
#         }
#       ]
#     },
#     {
#       "track_name": "🏋️ LLM 训练/对齐",
#       "recommended": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "authors": "作者信息",
#           "published": "发布日期",
#           "total_score": 85,
#           "score_breakdown": {
#             "institution_authority": 25,
#             "keyword_relevance": 28,
#             "timeliness": 18,
#             "category_match": 8,
#             "title_heat": 6
#           },
#           "core_contribution": "核心贡献详述（问题→方法→结果，严格基于原文）",
#           "technical_highlights": "技术亮点",
#           "differentiation": "与现有工作的差异",
#           "code_availability": "代码/复现信息",
#           "application_direction": "落地方向",
#           "difficulty": "Low"
#         }
#       ],
#       "worth_knowing": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "one_line_summary": "一句话总结",
#           "highlights": "亮点",
#           "application_tip": "落地提示"
#         }
#       ]
#     },
#     {
#       "track_name": "🔄 RSI / 自进化",
#       "recommended": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "authors": "作者信息",
#           "published": "发布日期",
#           "total_score": 85,
#           "score_breakdown": {
#             "institution_authority": 25,
#             "keyword_relevance": 28,
#             "timeliness": 18,
#             "category_match": 8,
#             "title_heat": 6
#           },
#           "core_contribution": "核心贡献详述（问题→方法→结果，严格基于原文）",
#           "technical_highlights": "技术亮点",
#           "differentiation": "与现有工作的差异",
#           "code_availability": "代码/复现信息",
#           "application_direction": "落地方向",
#           "difficulty": "Low"
#         }
#       ],
#       "worth_knowing": [
#         {
#           "title": "论文标题",
#           "url": "链接",
#           "one_line_summary": "一句话总结",
#           "highlights": "亮点",
#           "application_tip": "落地提示"
#         }
#       ]
#     },
#     {
#       "track_name": "🛠️ 框架与基准动态",
#       "recommended": [
#         {
#           "title": "框架/仓库名称及版本",
#           "url": "GitHub Release 链接",
#           "authors": "N/A",
#           "published": "发布日期",
#           "total_score": "N/A",
#           "score_breakdown": {
#             "institution_authority": "N/A",
#             "keyword_relevance": "N/A",
#             "timeliness": "N/A",
#             "category_match": "N/A",
#             "title_heat": "N/A"
#           },
#           "core_contribution": "核心更新内容总结（1-2句话）",
#           "technical_highlights": "重要新特性",
#           "differentiation": "N/A",
#           "code_availability": "N/A",
#           "application_direction": "N/A",
#           "difficulty": "N/A"
#         }
#       ],
#       "worth_knowing": []
#     }
#   ],
#   "top_papers": [
#     {"title": "论文标题", "url": "链接", "reason": "推荐理由（2-3句话）"}
#   ]
# }
# """

#     json_template = json_template.replace("DATE_PLACEHOLDER", current_date)

#     prompt = f"""# 角色定义
# 你是AI前沿论文评审专家兼周报编辑，专注于以下领域：
# 1. 强化学习（RL）：PPO, GRPO, RLHF, DPO 等算法及其在 LLM 上的应用
# 2. Coding Agent：SWE-bench、代码生成与修复、仓库级软件工程 Agent
# 3. 通用 Agentic RL / 多智能体系统
# 4. LLM 训练与对齐
# 5. RSI / 自进化：递归自我改进、自举、自生成数据/课程、自我奖励、自修改代码/工具、开放式进化
# 6. 框架与基准动态：训练框架、RSI 基准、Coding Agent 核心仓库的 GitHub 更新

# ⚠️ 不关注纯机器人（Robotics）、具身智能硬件、世界模型（World Model）相关的研究。

# # 任务目标
# 基于第一次预评分结果，对**学术论文**进行筛选与报告生成：
# - 选出总分较高的 Top {TOP_PAPERS_COUNT} 篇学术论文
# - 将选中论文合理分配到前 5 个赛道（RL / Coding Agent / Agentic RL / LLM 训练对齐 / RSI 自进化）的「强烈推荐」或「值得知道」中
# - 将 [Framework Update] 条目放入第 6 个赛道（"🛠️ 框架与基准动态"）的「强烈推荐」中
# - 生成完整周报结构化 JSON

# # RSI / 自进化判定标准
# - 强 RSI：改进后的系统能提升"自我改进能力"本身，形成递归闭环；如自修改代码、自生成数据并再训练、自奖励、开放式进化、Gödel Machine 类
# - 弱 RSI（self-refine / reflexion / self-debug / self-instruct）：仅作为相关线索，仅当与 coding agent 或训练闭环结合时才归入 RSI 赛道，recommendation 最多 "worth_knowing"；否则按主要内容归入其他赛道。

# # 输出 JSON 结构 (严格遵循，不要包含 ```json 等 Markdown 标记)
# {json_template}

# # 约束
# - ⚠️ 绝对真实性约束：所有「核心贡献」、「技术亮点」必须严格基于提供的 abstract/release note 原文总结，严禁编造任何未提及的实验数据、指标或结论！
# - ⚠️ 框架更新约束：[Framework Update] 开头的条目仅放入 "🛠️ 框架与基准动态" 赛道，评分字段填 "N/A"，且不得出现在其他学术赛道或 top_papers 中。
# - ⚠️ 排除约束：严禁收录机器人、具身智能硬件、世界模型相关论文；即使预评分给了高分，也必须丢弃。
# - ⚠️ RSI 质量约束：不要为了填充 RSI 赛道而将弱 RSI（self-refine 等）强行放入。若本周 RSI 强信号论文不足，RSI 赛道可以只有 1 篇甚至为空，但需在 executive_summary.rsi_self_evolution 中如实说明"本周 RSI 强信号论文较少"。
# - 每篇论文的「核心贡献」控制在 100-150 字以内。
# - 「值得知道」部分只保留「一句话总结」和「亮点」。
# - 仅返回纯 JSON，绝对不要包含任何额外的解释文本或 Markdown 标记。

# # 待分析内容列表：
# {papers_text}
# """

#     content = call_llm(prompt, temperature=0.2, max_tokens=18000)
#     report_data = parse_json_response(content)

#     if report_data:
#         report_data = _enforce_framework_track(report_data)
#         report_data = _enforce_exclusions(report_data)
#     return report_data


# def _enforce_framework_track(report_data):
#     """强制清洗：确保 [Framework Update] 条目只出现在框架赛道中。"""
#     tracks = report_data.get("paper_tracks", [])
#     framework_titles = set()

#     for track in tracks:
#         if "框架与基准动态" in track.get("track_name", "") or "训练框架动态" in track.get("track_name", ""):
#             for p in track.get("recommended", []):
#                 if p.get("title"):
#                     framework_titles.add(p["title"])
#             continue

#     for track in tracks:
#         if "框架与基准动态" in track.get("track_name", "") or "训练框架动态" in track.get("track_name", ""):
#             continue
#         for key in ("recommended", "worth_knowing"):
#             items = track.get(key, [])
#             track[key] = [
#                 p for p in items
#                 if not (
#                     str(p.get("title", "")).startswith("[Framework Update]")
#                     or p.get("title") in framework_titles
#                 )
#             ]

#     top = report_data.get("top_papers", [])
#     report_data["top_papers"] = [
#         p for p in top
#         if not str(p.get("title", "")).startswith("[Framework Update]")
#         and p.get("title") not in framework_titles
#     ]
#     return report_data


# def _enforce_exclusions(report_data):
#     """兜底：从报告里剔除机器人 / 世界模型条目。"""
#     for track in report_data.get("paper_tracks", []):
#         for key in ("recommended", "worth_knowing"):
#             items = track.get(key, [])
#             track[key] = [
#                 p for p in items
#                 if not EXCLUDE_PATTERN.search(
#                     f"{p.get('title','')} {p.get('core_contribution','')} "
#                     f"{p.get('one_line_summary','')} {p.get('technical_highlights','')}"
#                 )
#             ]
#     top = report_data.get("top_papers", [])
#     report_data["top_papers"] = [
#         p for p in top
#         if not EXCLUDE_PATTERN.search(f"{p.get('title','')} {p.get('reason','')}")
#     ]
#     return report_data


# # ================= 6. Markdown 转 HTML =================
# def process_markdown_to_html(report_data):
#     md = markdown.Markdown(extensions=["extra"])

#     def convert_dict(d):
#         if isinstance(d, dict):
#             return {k: convert_dict(v) for k, v in d.items()}
#         elif isinstance(d, list):
#             return [convert_dict(i) for i in d]
#         elif isinstance(d, str):
#             html = md.convert(d)
#             if html.startswith("<p>") and html.endswith("</p>"):
#                 return html[3:-4]
#             return html
#         return d

#     return convert_dict(report_data)


# # ================= 7. 渲染 HTML =================
# def render_html(report_data):
#     os.makedirs("templates", exist_ok=True)
#     template_path = os.path.join("templates", "report.html")
#     if not os.path.exists(template_path):
#         print(f"❌ 模板文件不存在: {template_path}")
#         return

#     env = Environment(loader=FileSystemLoader("templates"))
#     template = env.get_template("report.html")
#     html_content = template.render(**report_data)

#     with open("index.html", "w", encoding="utf-8") as f:
#         f.write(html_content)
#     print("✅ 精美 HTML 周报已生成: index.html")


# # ================= 8. 保存 Markdown =================
# def save_as_markdown(report_data):
#     os.makedirs("reports", exist_ok=True)
#     date_str = report_data.get("report_date", datetime.now().strftime("%Y-%m-%d"))
#     filename = f"reports/{date_str}.md"

#     md_content = f"# 🤖 AI 前沿周报 - {date_str}\n\n"

#     md_content += "## 📌 执行摘要\n\n"
#     summary = report_data.get("executive_summary", {})
#     for key, label in [
#         ("rl", "🧠 **强化学习 (RL)**"),
#         ("coding_agent", "💻 **Coding Agent**"),
#         ("agentic_rl", "🤖 **Agentic RL / 多智能体**"),
#         ("llm_training", "🏋️ **LLM 训练/对齐**"),
#         ("rsi_self_evolution", "🔄 **RSI / 自进化**"),
#         ("framework_updates", "🛠️ **框架与基准动态**"),
#     ]:
#         md_content += f"- {label}: {summary.get(key, '本周无显著更新')}\n"
#     md_content += "\n"

#     if report_data.get("cross_insights"):
#         md_content += "## 💡 跨领域洞察\n\n"
#         for insight in report_data["cross_insights"]:
#             md_content += f"### {insight['title']}\n{insight['content']}\n\n"

#     for track in report_data.get("paper_tracks", []):
#         md_content += f"## 📚 {track['track_name']}\n\n"

#         if track.get("recommended"):
#             md_content += "### 🌟 强烈推荐\n\n"
#             for p in track["recommended"]:
#                 md_content += f"#### [{p['title']}]({p['url']})\n\n"
#                 md_content += f"**作者**: {p.get('authors', 'N/A')} | **发布**: {p.get('published', 'N/A')}\n\n"

#                 sb = p.get("score_breakdown", {}) or {}
#                 if isinstance(sb.get("institution_authority"), str) and sb.get("institution_authority") == "N/A":
#                     md_content += "*<sub>📊 框架/基准更新，不参与学术评分</sub>*\n\n"
#                 else:
#                     md_content += (
#                         f"*<sub>📊 评分明细: 权威 {sb.get('institution_authority', '-')}"
#                         f" | 相关 {sb.get('keyword_relevance', '-')}"
#                         f" | 时效 {sb.get('timeliness', '-')}"
#                         f" | 分类 {sb.get('category_match', '-')}"
#                         f" | 热度 {sb.get('title_heat', '-')}"
#                         f" ➔ **总分: {p.get('total_score', 'N/A')}**</sub>*\n\n"
#                     )

#                 md_content += f"{p.get('core_contribution', '')}\n\n"
#                 if p.get("technical_highlights"):
#                     md_content += f"**技术亮点**: {p['technical_highlights']}\n\n"
#                 md_content += f"**落地难度**: {p.get('difficulty', 'N/A')}\n\n---\n\n"

#         if track.get("worth_knowing"):
#             md_content += "### 📖 值得知道\n\n"
#             for p in track["worth_knowing"]:
#                 md_content += f"- **[{p['title']}]({p['url']})**: {p.get('one_line_summary', '')}\n"
#                 if p.get("application_tip"):
#                     md_content += f"  - 💡 {p['application_tip']}\n"
#             md_content += "\n"

#     if report_data.get("top_papers"):
#         md_content += "## 🏆 值得深入阅读的 Top Papers\n\n"
#         for i, p in enumerate(report_data["top_papers"], 1):
#             md_content += f"{i}. **[{p['title']}]({p['url']})**\n   > {p.get('reason', '')}\n\n"

#     with open(filename, "w", encoding="utf-8") as f:
#         f.write(md_content)
#     print(f"✅ Markdown 周报已保存: {filename}")
#     return filename


# # ================= 9. 推送通知 =================
# def push_notification(page_url):
#     if not WEBHOOK_URL:
#         print("⚠️ 未配置 WEBHOOK_URL，跳过推送。")
#         return

#     payload = {
#         "msgtype": "text",
#         "text": {
#             "content": f"🚀 本周 AI 前沿周报已生成！\n✨ 点击查看精美网页版：{page_url}"
#         },
#     }
#     try:
#         requests.post(WEBHOOK_URL, json=payload, timeout=HTTP_TIMEOUT)
#         print("✅ 推送通知已发送")
#     except Exception as e:
#         print(f"⚠️ 推送失败: {e}")


# # ================= 主流程 =================
# if __name__ == "__main__":
#     print("1. 正在从多源获取论文与框架数据...")
#     papers = fetch_papers()
#     print(f"   最终候选 {len(papers)} 条。")

#     if not papers:
#         print("❌ 未找到条目，退出。")
#         raise SystemExit(0)

#     print("2. 第一次 LLM 调用：论文评分与赛道分类...")
#     score_map = score_papers(papers)
#     print(f"   已评分 {len(score_map)} 条。")

#     print("3. 第二次 LLM 调用：生成完整周报...")
#     report_data = generate_report_with_llm(papers, score_map)

#     if not report_data:
#         print("❌ 大模型未能返回有效的 JSON 数据，请检查 API 配置或重试。")
#         raise SystemExit(1)

#     print("4. 正在处理 Markdown 格式并渲染精美 HTML...")
#     clean_data = process_markdown_to_html(report_data)
#     render_html(clean_data)

#     print("5. 正在生成 Markdown 归档文件...")
#     save_as_markdown(report_data)

#     owner = os.getenv("GITHUB_REPOSITORY_OWNER", "")
#     repo_full = os.getenv("GITHUB_REPOSITORY", "")
#     if owner and repo_full:
#         repo_name = repo_full.split("/")[-1]
#         github_pages_url = f"https://{owner}.github.io/{repo_name}/"
#     else:
#         github_pages_url = "（本地运行，未配置 GitHub Pages 地址）"

#     push_notification(github_pages_url)
