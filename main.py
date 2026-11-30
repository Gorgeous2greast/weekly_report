#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI 前沿周报生成器（基线：github.com/Gorgeous2greast/weekly_report 的 main.py）

v4 相对线上版本的变化
--------------------
1. 评分改「分赛道分桶 + 小批多次」：每批最多 SCORE_BATCH_SIZE 条，且各赛道的候选在每个
   批次里轮流出现。旧版把 100+ 条塞进一次调用，RSI 查询排在 ARXIV_QUERIES 末尾，
   条目落在列表尾部（实测 index 89/112），长上下文一截断就整段拿不到评分。
2. 分数从「硬门槛」改成「档位 + 自适应」：先按分数排序，每个赛道保证 TRACK_MIN 条；
   高分不够就按 80 → 60 → SCORE_FLOOR 逐档放宽，但放宽只影响「值得知道」，
   「强烈推荐」永远要求 total_score >= SCORE_STRONG。
3. 总数从 8-12 篇提到 16-20 篇，5 个学术赛道各有配额（TRACK_MIN / TRACK_MAX），
   避免 8-12 篇摊到 5 个赛道后每类只有 1-2 篇。
4. GitHub 源改用 /releases 列表 + GITHUB_DAYS=30（旧版 latest + 7 天，实测 5 个仓库
   本周没有任何一个能进来），并移除两个 404 仓库。
5. 排除规则改「标题命中即淘汰 / 正文命中 >=2 类才算」，
   减少 "unlike robot manipulation" 这种一句话误伤整篇。
6. 成稿阶段不再让模型自由挑选、自由分配赛道：赛道构成由代码定死，模型只负责写正文，
   漏写的条目由代码按摘要补齐。

环境变量
--------
LLM_API_KEY / LLM_BASE_URL / LLM_MODEL / WEBHOOK_URL   同线上版本
GITHUB_TOKEN            可选，提升 GitHub API 额度
RECENT_DAYS             论文时间窗，默认 7
GITHUB_DAYS             Release 时间窗，默认 30
SCORE_BATCH_SIZE        每批评分条数，默认 18
SCORE_PER_TRACK_CAP     每个赛道最多送评多少条，默认 20
SCORE_STRONG / SCORE_OK / SCORE_FLOOR
                        「强烈推荐 / 值得知道 / 兜底下限」三档分数线，默认 80 / 60 / 45
REPORT_PAPER_TARGET_MIN / MAX   成稿篇数区间，默认 16 / 20
TOP_PAPERS_COUNT        Top 榜单条数（写进 prompt），默认 8-12

用法
----
python main.py                  # 完整流程
python main.py --collect-only   # 只采集，打印分桶与分批情况，不调用 LLM
python main.py --days 14        # 临时放宽论文时间窗
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Any

import feedparser
import markdown
import requests
from jinja2 import Environment, FileSystemLoader

# Windows GBK 控制台打印 emoji 会 UnicodeEncodeError，强制 UTF-8 输出
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001 - 被重定向或不支持时忽略
        pass

# ================= 1. 配置区 =================
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "30"))
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "3"))

RECENT_DAYS = int(os.getenv("RECENT_DAYS", "7"))
GITHUB_DAYS = int(os.getenv("GITHUB_DAYS", "30"))

SCORE_BATCH_SIZE = int(os.getenv("SCORE_BATCH_SIZE", "18"))
SCORE_PER_TRACK_CAP = int(os.getenv("SCORE_PER_TRACK_CAP", "20"))
SCORE_STRONG = int(os.getenv("SCORE_STRONG", "80"))
SCORE_OK = int(os.getenv("SCORE_OK", "60"))
SCORE_FLOOR = int(os.getenv("SCORE_FLOOR", "45"))

REPORT_PAPER_TARGET_MIN = int(os.getenv("REPORT_PAPER_TARGET_MIN", "16"))
REPORT_PAPER_TARGET_MAX = int(os.getenv("REPORT_PAPER_TARGET_MAX", "20"))
TOP_PAPERS_COUNT = os.getenv("TOP_PAPERS_COUNT", "8-12")

SCORE_MAX_TOKENS = int(os.getenv("SCORE_MAX_TOKENS", "4000"))
REPORT_MAX_TOKENS = int(os.getenv("REPORT_MAX_TOKENS", "16000"))

TODAY = datetime.now()

# ===== 赛道定义：顺序即报告顺序，配额也在这里 =====
TRACK_ORDER = ["rl", "coding_agent", "agentic_rl", "llm_training", "rsi"]
TRACK_LABELS = {
    "rl": "🧠 强化学习 (RL)",
    "coding_agent": "💻 Coding Agent",
    "agentic_rl": "🤖 Agentic RL / 多智能体",
    "llm_training": "🏋️ LLM 训练/对齐",
    "rsi": "🔄 RSI / 自进化",
}
FRAMEWORK_TRACK_LABEL = "🛠️ 框架与基准动态"

# 每个赛道的下限/上限。下限之和 13 <= 目标区间 [16,20] <= 上限之和 20。
TRACK_MIN = {
    "rl": int(os.getenv("TRACK_MIN_RL", "3")),
    "coding_agent": int(os.getenv("TRACK_MIN_CODING", "3")),
    "agentic_rl": int(os.getenv("TRACK_MIN_AGENTIC", "2")),
    "llm_training": int(os.getenv("TRACK_MIN_TRAINING", "3")),
    "rsi": int(os.getenv("TRACK_MIN_RSI", "2")),
}
TRACK_MAX = {
    "rl": int(os.getenv("TRACK_MAX_RL", "4")),
    "coding_agent": int(os.getenv("TRACK_MAX_CODING", "5")),
    "agentic_rl": int(os.getenv("TRACK_MAX_AGENTIC", "3")),
    "llm_training": int(os.getenv("TRACK_MAX_TRAINING", "4")),
    "rsi": int(os.getenv("TRACK_MAX_RSI", "4")),
}
STRONG_PER_TRACK = int(os.getenv("STRONG_PER_TRACK", "2"))

# ===== arXiv 查询：分类锚定 + 布尔表达式 =====
ARXIV_QUERIES = [
    # Coding Agent：软件工程 + NLP/LLM + AI 三个入口
    'cat:cs.SE AND (abs:agent OR abs:"code generation" OR abs:"program repair" OR abs:"issue resolution")',
    'cat:cs.CL AND (abs:"coding agent" OR abs:"code agent" OR abs:"software engineering" OR abs:"repo-level")',
    'cat:cs.AI AND (abs:agent OR abs:planning) AND (abs:code OR abs:program)',
    # RSI：recursive self-improvement 及相关强信号，排除一次性的 self-refine/reflexion
    'ti:"recursive self-improvement" OR abs:"recursive self-improvement"',
    'abs:"self-evolving" OR abs:"self-evolution"',
    'abs:"self-rewarding" OR abs:"self-play"',
    'abs:"godel machine" OR abs:"self-referential"',
    # 旧版 abs:"self-improvement loop" 实测 7 天内 0 条，换成召回更稳的写法
    '(abs:"self-improvement" OR abs:"self-generated data") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
    # RL 与 LLM 训练：旧版没有这两条专项查询，这两个赛道只能靠 agent 查询"顺带"捞到，
    # 实测一周 RL 只有 4 条进桶，属于结构性欠采样。
    '(abs:"reinforcement learning" OR abs:GRPO OR abs:RLHF OR abs:DPO) AND (cat:cs.CL OR cat:cs.LG)',
    '(abs:"post-training" OR abs:"instruction tuning" OR abs:"synthetic data") AND (cat:cs.CL OR cat:cs.LG)',
]

# 弱 RSI 信号：不作为 arXiv 查询条件，仅在赛道归类与排序时使用
WEAK_RSI_KEYWORDS = [
    "self-refine", "self refine", "reflexion", "self-debug", "self debug",
    "self-instruct", "self instruct",
]

STRONG_RSI_KEYWORDS = [
    "recursive self-improvement", "recursive self improvement",
    "self-evolving", "self evolving", "self-evolution", "self evolution",
    "self-rewarding", "self rewarding", "self-play", "self play",
    "godel machine", "self-referential",
    "self-generated data", "self-improvement loop", "self-improvement",
]

CODING_KEYWORDS = [
    "coding agent", "code agent", "swe-bench", "software engineering",
    "program repair", "code generation", "repository-level", "repo-level",
    "issue resolution", "pull request",
]

AGENTIC_KEYWORDS = [
    "agentic", "multi-agent", "multi agent", "tool agent", "llm agent", "agent harness",
]

# 长关键词（用于 HF Daily Papers 的补充过滤，arXiv 源不依赖此列表）
SUBSTRING_KEYWORDS = [
    "reinforcement learning", "agentic", "llm agent", "coding agent",
    "multi-agent", "tool agent", "llm training", "alignment", "reward model",
]

RL_EXACT_PATTERN = re.compile(r"\b(rl|rlhf|grpo|ppo|dpo|rlvr)\b", re.IGNORECASE)

# ===== 排除关键词：机器人 / 具身 / 世界模型 =====
# 标题命中即淘汰；正文命中 >=2 个不同信号才算，避免一句话误伤整篇。
EXCLUDE_PATTERN = re.compile(
    r"\b("
    r"robots?|robotics?|robotic|"
    r"embodied|embodiment|"
    r"humanoid|quadruped|bipedal|"
    r"locomotion|grasping|dexterous|"
    r"autonomous driving|self-driving|"
    r"world[- ]models?|world simulator|"
    r"vision-language-action|vla"
    r")\b",
    re.IGNORECASE,
)

# ===== GitHub 源：训练框架 + Coding Agent 工程动态 =====
# 旧版 scaleapi/rsi-benchmark 没有 release、quqxui/RSI-Flow 仓库不存在（均 404），已移除。
GITHUB_REPOS = [
    "volcengine/verl",
    "modelscope/ms-swift",
    "huggingface/trl",
    "sgl-project/sglang",
    "vllm-project/vllm",
    "SWE-agent/SWE-agent",
    "OpenHands/OpenHands",
]
GITHUB_MAX_ITEMS = int(os.getenv("GITHUB_MAX_ITEMS", "6"))


# ================= 2. 通用工具 =================
def http_get_with_retry(url: str, **kwargs) -> requests.Response | None:
    last_err = None
    for attempt in range(HTTP_RETRIES):
        try:
            resp = requests.get(url, timeout=HTTP_TIMEOUT, **kwargs)
            if resp.status_code == 429:
                wait = resp.headers.get("Retry-After") or "5"
                try:
                    time.sleep(min(int(float(wait)), 30))
                except (TypeError, ValueError):
                    time.sleep(5)
                last_err = "HTTP 429"
                continue
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(2 ** attempt)
                continue
            return resp
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < HTTP_RETRIES - 1:
                time.sleep(2 ** attempt)
    print(f"⚠️ 请求失败 {url}: {last_err}")
    return None


def call_llm(prompt: str, temperature: float = 0.2, max_tokens: int = 8000) -> str | None:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(HTTP_RETRIES):
        try:
            resp = requests.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=HTTP_TIMEOUT * 4,
            )
            resp.raise_for_status()
            data = resp.json()
            if "choices" not in data or not data["choices"]:
                print(f"❌ LLM 响应异常: {str(data)[:300]}")
                return None
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ LLM 调用失败 (attempt {attempt + 1}): {e}")
            if attempt < HTTP_RETRIES - 1:
                time.sleep(2 ** attempt)
    return None


def parse_json_response(content: str | None) -> Any:
    if not content:
        return None
    content = content.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json  # 可选依赖

            return json.loads(repair_json(content))
        except Exception as e:  # noqa: BLE001
            print(f"❌ JSON 修复后仍然失败: {e}")
            print(f"📄 内容末尾 500 字符:\n{content[-500:]}")
            return None


def _is_recent(published_str: Any, days: int = RECENT_DAYS) -> bool:
    """日期缺失 / 解析失败一律按「不近期」处理（旧版返回 True，会把旧论文混进来）。"""
    if not published_str:
        return False
    try:
        pub = datetime.strptime(str(published_str)[:10], "%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return False
    delta = (TODAY - pub).days
    return -1 <= delta <= days


def _title_excluded(text: str) -> bool:
    """标题命中排除词即淘汰。"""
    return bool(EXCLUDE_PATTERN.search(text or ""))


def _body_exclusion_hits(text: str) -> int:
    """正文里命中了多少个不同的排除信号。"""
    return len({m.lower() for m in EXCLUDE_PATTERN.findall(text or "")})


def _body_excluded(text: str, threshold: int = 2) -> bool:
    return _body_exclusion_hits(text) >= threshold


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()


# ================= 3. 论文获取：多源聚合 =================
def _feed_entry_to_record(entry: Any) -> dict | None:
    """把 feedparser 的 entry 转成内部记录。独立成函数便于离线测试。"""
    raw_id = entry.get("id") or ""
    arxiv_id = re.sub(r"v\d+$", "", raw_id.split("/abs/")[-1]).strip()
    title = _clean(entry.get("title") or "")
    summary = _clean(entry.get("summary") or "")
    if not title or not summary:
        return None

    published = (entry.get("published") or "")[:10]

    authors_raw = entry.get("authors") or []
    author_names = [
        a.get("name", "") for a in authors_raw if isinstance(a, dict) and a.get("name")
    ]
    authors_str = ", ".join(author_names[:3])
    if len(author_names) > 3:
        authors_str += " et al."

    tags = entry.get("tags") or []
    cat_str = ", ".join(
        t.get("term", "") for t in tags if isinstance(t, dict) and t.get("term")
    )
    if not cat_str:
        cat_str = "cs.AI, cs.LG"

    return {
        "source": "arxiv_query",
        "kind": "paper",
        "arxiv_id": arxiv_id,
        "title": title,
        "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
        "authors": authors_str or "N/A",
        "abstract": summary,
        "published": published,
        "categories": cat_str,
    }


def _fetch_arxiv_papers() -> list[dict]:
    base = "https://export.arxiv.org/api/query"
    results: list[dict] = []
    seen_ids: set[str] = set()

    for query in ARXIV_QUERIES:
        params = {
            "search_query": query,
            "start": 0,
            "max_results": 50,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = http_get_with_retry(base, params=params)
        if resp is None or resp.status_code != 200:
            print(f"⚠️ arXiv 查询失败: {query[:60]}...")
            continue
        try:
            feed = feedparser.parse(resp.content)
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ arXiv 解析失败 [{query[:50]}]: {e}")
            continue

        kept = 0
        for entry in feed.entries:
            rec = _feed_entry_to_record(entry)
            if not rec:
                continue
            if rec["arxiv_id"] and rec["arxiv_id"] in seen_ids:
                continue
            if _title_excluded(rec["title"]):
                continue
            if _body_excluded(rec["abstract"]):
                continue
            if not _is_recent(rec["published"]):
                continue
            if rec["arxiv_id"]:
                seen_ids.add(rec["arxiv_id"])
            results.append(rec)
            kept += 1
        print(f"      arXiv 保留 {kept} 条 · {query[:56]}")
        time.sleep(3.0)  # arXiv API 礼貌间隔

    return results


def _hf_item_to_record(item: dict) -> dict | None:
    paper = item.get("paper") or {}
    title = _clean(paper.get("title") or "")
    summary = _clean(paper.get("summary") or "")
    if not title or not summary:
        return None

    combined = f"{title} {summary}".lower()
    matched = bool(RL_EXACT_PATTERN.search(combined)) or any(
        kw in combined for kw in SUBSTRING_KEYWORDS
    )
    if not matched:
        return None

    authors_list = paper.get("authors") or []
    if authors_list and isinstance(authors_list[0], dict):
        author_names = [a.get("name", "") for a in authors_list if isinstance(a, dict)]
    else:
        author_names = [a for a in authors_list if isinstance(a, str)]
    authors_str = ", ".join(author_names[:3])
    if len(author_names) > 3:
        authors_str += " et al."

    arxiv_id = str(paper.get("id") or "")
    published = (paper.get("publishedAt") or "")[:10]
    return {
        "source": "hf_daily",
        "kind": "paper",
        "arxiv_id": arxiv_id,
        "title": title,
        "url": f"https://huggingface.co/papers/{arxiv_id}" if arxiv_id else "",
        "authors": authors_str or "N/A",
        "abstract": summary,
        "published": published,
        "categories": "cs.AI, cs.LG",
    }


def _fetch_hf_daily() -> list[dict]:
    resp = http_get_with_retry("https://huggingface.co/api/daily_papers")
    if resp is None or resp.status_code != 200:
        print("⚠️ HuggingFace Daily Papers 获取失败，跳过该源。")
        return []

    results: list[dict] = []
    for item in (resp.json() or [])[:60]:
        if not isinstance(item, dict):
            continue
        rec = _hf_item_to_record(item)
        if not rec:
            continue
        if _title_excluded(rec["title"]) or _body_excluded(rec["abstract"]):
            continue
        if not _is_recent(rec["published"]):
            continue
        results.append(rec)
    return results


def _release_to_record(repo: str, release: dict) -> dict | None:
    tag = release.get("tag_name") or release.get("name") or "release"
    published = (release.get("published_at") or "")[:10]
    if not published:
        return None
    body = _clean(release.get("body") or "No release note")
    return {
        "source": "github_release",
        "kind": "framework",
        "arxiv_id": None,
        "title": f"[Framework Update] {repo} {tag}",
        "url": release.get("html_url") or f"https://github.com/{repo}",
        "authors": repo,
        "abstract": f"Release Note: {body[:1200]}",
        "published": published,
        "categories": "Framework, GitHub",
    }


def _fetch_github_releases() -> list[dict]:
    """用 /releases 列表（而不是 latest）抓取，窗口 GITHUB_DAYS 天。"""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    records: list[dict] = []
    for repo in GITHUB_REPOS:
        resp = http_get_with_retry(
            f"https://api.github.com/repos/{repo}/releases",
            params={"per_page": 5},
            headers=headers,
        )
        if resp is None or resp.status_code != 200:
            status = getattr(resp, "status_code", "?")
            print(f"⚠️ {repo} release 获取失败（HTTP {status}）")
            continue
        releases = resp.json()
        if not isinstance(releases, list):
            continue

        kept = 0
        for release in releases:
            if not isinstance(release, dict) or release.get("draft"):
                continue
            rec = _release_to_record(repo, release)
            if not rec:
                continue
            if not _is_recent(rec["published"], GITHUB_DAYS):
                continue
            if _title_excluded(rec["title"]) or _body_excluded(rec["abstract"]):
                continue
            records.append(rec)
            kept += 1
        print(f"      GitHub {repo} 保留 {kept} 条")
        time.sleep(0.4)

    records.sort(key=lambda r: r["published"], reverse=True)
    return records[:GITHUB_MAX_ITEMS]


def _deduplicate(papers: list[dict]) -> list[dict]:
    """按 arXiv ID 和标题去重，arXiv 源优先保留。"""
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    deduped: list[dict] = []

    papers = sorted(papers, key=lambda p: 0 if p.get("source") == "arxiv_query" else 1)
    for p in papers:
        aid = p.get("arxiv_id")
        title_key = re.sub(r"[^a-z0-9]+", "", p["title"].lower())
        if aid and aid in seen_ids:
            continue
        if title_key in seen_titles:
            continue
        if aid:
            seen_ids.add(aid)
        seen_titles.add(title_key)
        deduped.append(p)
    return deduped


# ================= 4. 赛道预判与预排序 =================
def _predict_track(paper: dict) -> str:
    """把论文粗分到赛道，只用于「决定在哪一批里评」，最终以 LLM 的 track 为准。"""
    combined = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()

    if any(kw in combined for kw in STRONG_RSI_KEYWORDS):
        return "rsi"
    if any(kw in combined for kw in CODING_KEYWORDS):
        return "coding_agent"
    if any(kw in combined for kw in AGENTIC_KEYWORDS):
        return "agentic_rl"
    if RL_EXACT_PATTERN.search(combined) or "reinforcement learning" in combined:
        return "rl"
    return "llm_training"


def _pre_score(paper: dict) -> float:
    """本地预排序分：只决定「同一赛道里先评谁」，不进入最终报告分数。"""
    combined = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    score = 0.0
    score += min(3, sum(1 for kw in STRONG_RSI_KEYWORDS if kw in combined)) * 12.0
    score += min(3, sum(1 for kw in CODING_KEYWORDS if kw in combined)) * 10.0
    score += 6.0 if RL_EXACT_PATTERN.search(combined) else 0.0
    score += min(2, sum(1 for kw in AGENTIC_KEYWORDS if kw in combined)) * 3.0
    score += {"arxiv_query": 5.0, "hf_daily": 8.0}.get(paper.get("source", ""), 0.0)

    try:
        days = (TODAY - datetime.strptime(str(paper.get("published"))[:10], "%Y-%m-%d")).days
    except Exception:  # noqa: BLE001
        days = 99
    if days <= 1:
        score += 15.0
    elif days <= 3:
        score += 12.0
    elif days <= 7:
        score += 8.0
    elif days <= 14:
        score += 4.0
    return score


def _assign_index_and_track(papers: list[dict]) -> list[dict]:
    for i, p in enumerate(papers, 1):
        p["index"] = i
        if p.get("kind") == "framework":
            p["predicted_track"] = "framework"
            p["pre_score"] = 0.0
            continue
        p["predicted_track"] = _predict_track(p)
        p["pre_score"] = _pre_score(p)
    return papers


def fetch_papers() -> list[dict]:
    print("   → 拉取 arXiv（分类布尔查询）...")
    arxiv_papers = _fetch_arxiv_papers()
    print(f"      arXiv 返回 {len(arxiv_papers)} 条")

    print("   → 拉取 HuggingFace Daily Papers ...")
    hf_papers = _fetch_hf_daily()
    print(f"      HF Daily 返回 {len(hf_papers)} 条")

    print("   → 拉取 GitHub Releases ...")
    gh_releases = _fetch_github_releases()
    print(f"      GitHub Releases 返回 {len(gh_releases)} 条")

    merged = _deduplicate(arxiv_papers + hf_papers + gh_releases)
    merged = _assign_index_and_track(merged)

    academic = [p for p in merged if p.get("kind") != "framework"]
    print(
        f"   多源合并去重后共 {len(merged)} 条"
        f"（学术 {len(academic)} / 框架 {len(merged) - len(academic)}）"
    )
    return merged


# ================= 5. 第一次 LLM 调用：分赛道分批评分 =================
SCORE_PROMPT_HEAD = """# 角色
你是 AI 前沿论文评审专家。请对下列条目做 5 维度评分（总分 100），并指定赛道。

# 硬性排除（一票否决：total_score=0, track="reject", recommendation="reject"）
机器人 / 具身智能硬件 / 机械臂 / 运动控制 / 自动驾驶 / 导航 / 世界模型（World Model）/ 世界模拟器。
即使 RL 关键词命中，只要核心场景属于上述方向，也必须 reject。

# 评分维度（总分 100）
1. 机构权威性(30)：顶校大厂 25-30；知名院校 15-24；普通 5-14；无法判断给 12
2. 关键词相关性(30)：直接命中 RL / RLHF / GRPO / PPO / coding agent / SWE-bench / agentic /
   LLM training / 递归自我改进 等 25-30；间接相关 15-24
3. 时效性(20)：3 天内 18-20；1 周内 13-17；2 周内 7-12
4. 分类匹配度(10)：cs.LG / cs.AI / cs.CL / cs.SE / stat.ML 等核心 8-10；相关 4-7
5. 标题热度信号(10)：有新方法/新基准/强结论 8-10；一般 4-7

# 赛道（只能选一个）
"rl" | "coding_agent" | "agentic_rl" | "llm_training" | "rsi" | "reject"

# RSI 判定
- 强 RSI（自修改、自生成数据再训练、自我奖励、开放式进化、Godel Machine 类闭环）→ track="rsi"
- 弱 RSI（一次性 self-refine / reflexion / self-debug / self-instruct）→ 只有同时涉及 coding agent
  或训练闭环时才归 rsi，且 recommendation 最多 "worth_knowing"；否则按主要内容归入其他赛道。

# recommendation
"strong"（>=80 或赛道内前列）| "worth_knowing"（60-79）| "reject"（<60）

# 输出要求
纯 JSON，不要 Markdown 代码块。**必须为输入里的每一个 index 都返回一条评分**，不得遗漏。
{
  "scores": [
    {
      "index": 1,
      "total_score": 86,
      "score_breakdown": {
        "institution_authority": 24,
        "keyword_relevance": 28,
        "timeliness": 18,
        "category_match": 9,
        "title_heat": 7
      },
      "track": "coding_agent",
      "recommendation": "strong",
      "reason": "20 字以内判断依据"
    }
  ]
}
"""


def _score_prompt(batch: list[dict]) -> str:
    lines = []
    for p in batch:
        lines.append(
            f"条目{p['index']}：\n"
            f"- 来源：{p.get('source', 'unknown')}\n"
            f"- 预分桶：{p.get('predicted_track', 'unknown')}\n"
            f"- 标题：{p['title']}\n"
            f"- 摘要：{(p.get('abstract') or '')[:1000]}\n"
            f"- 发布日期：{p.get('published', '')}\n"
            f"- 分类：{p.get('categories', '')}\n"
        )
    return (
        f"{SCORE_PROMPT_HEAD}\n# 待评分条目（共 {len(batch)} 条，index 必须全覆盖）\n"
        + "\n".join(lines)
    )


def _clamp(value: Any, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(float(value))))
    except (TypeError, ValueError):
        return low


def _heuristic_score(rec: dict) -> dict:
    """LLM 缺分时的确定性兜底：用预排序分折算成 0-100。"""
    total = int(max(0, min(100, round(42 + rec.get("pre_score", 0.0)))))
    if total >= SCORE_STRONG:
        recommendation = "strong"
    else:
        recommendation = "worth_knowing"
    return {
        "index": rec["index"],
        "total_score": total,
        "score_breakdown": {
            "institution_authority": 12,
            "keyword_relevance": min(30, 2 * int(rec.get("pre_score", 0.0))),
            "timeliness": 10,
            "category_match": 7,
            "title_heat": 5,
        },
        "track": rec.get("predicted_track", "llm_training"),
        "recommendation": recommendation,
        "reason": "启发式兜底评分",
        "fallback": True,
    }


def _sanitize_score(raw: Any, rec: dict) -> dict:
    if not isinstance(raw, dict):
        return _heuristic_score(rec)

    breakdown = raw.get("score_breakdown")
    if not isinstance(breakdown, dict):
        breakdown = {}

    track = str(raw.get("track") or "").strip()
    if track not in TRACK_ORDER + ["reject"]:
        track = rec.get("predicted_track", "llm_training")

    recommendation = str(raw.get("recommendation") or "").strip()
    if recommendation not in ("strong", "worth_knowing", "reject"):
        recommendation = "worth_knowing"

    total = _clamp(raw.get("total_score"), 0, 100)
    if track == "reject":
        total, recommendation = 0, "reject"

    return {
        "index": rec["index"],
        "total_score": total,
        "score_breakdown": {
            "institution_authority": _clamp(breakdown.get("institution_authority"), 0, 30),
            "keyword_relevance": _clamp(breakdown.get("keyword_relevance"), 0, 30),
            "timeliness": _clamp(breakdown.get("timeliness"), 0, 20),
            "category_match": _clamp(breakdown.get("category_match"), 0, 10),
            "title_heat": _clamp(breakdown.get("title_heat"), 0, 10),
        },
        "track": track,
        "recommendation": recommendation,
        "reason": _clean(str(raw.get("reason") or ""))[:80],
    }


def _bucket_for_scoring(papers: list[dict]) -> dict[str, list[dict]]:
    """按预判赛道分桶，桶内按预排序分降序，并截断到 SCORE_PER_TRACK_CAP。"""
    buckets: dict[str, list[dict]] = {key: [] for key in TRACK_ORDER}
    for p in papers:
        key = p.get("predicted_track") or "llm_training"
        if key not in buckets:
            key = "llm_training"
        buckets[key].append(p)
    return {
        key: sorted(items, key=lambda p: p.get("pre_score", 0.0), reverse=True)[
            :SCORE_PER_TRACK_CAP
        ]
        for key, items in buckets.items()
    }


def _interleave_buckets(buckets: dict[str, list[dict]]) -> list[dict]:
    """各赛道轮流取一条，保证每个批次里都有全部赛道，尾部不会被整段截断。"""
    pools = {key: list(items) for key, items in buckets.items() if items}
    ordered: list[dict] = []
    while pools:
        for key in list(pools.keys()):
            pool = pools.get(key)
            if pool:
                ordered.append(pool.pop(0))
            if not pool:
                pools.pop(key, None)
    return ordered


def _batch_track_summary(batch: list[dict]) -> str:
    counter: dict[str, int] = {}
    for p in batch:
        key = p.get("predicted_track", "?")
        counter[key] = counter.get(key, 0) + 1
    return ", ".join(f"{k}={v}" for k, v in counter.items())


def _score_batch(batch: list[dict]) -> dict[int, dict]:
    content = call_llm(_score_prompt(batch), temperature=0.2, max_tokens=SCORE_MAX_TOKENS)
    data = parse_json_response(content)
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
    return got


def score_papers(papers: list[dict]) -> dict[int, dict]:
    """分赛道、小批多次评分；缺分只重试缺失条目，仍缺则用启发式兜底。"""
    academic = [p for p in papers if p.get("kind") != "framework"]
    if not academic:
        return {}

    buckets = _bucket_for_scoring(academic)
    ordered = _interleave_buckets(buckets)
    batches = [
        ordered[i : i + SCORE_BATCH_SIZE] for i in range(0, len(ordered), SCORE_BATCH_SIZE)
    ]
    print(f"   送评 {len(ordered)} 条（每赛道上限 {SCORE_PER_TRACK_CAP}），分 {len(batches)} 批")
    for key in TRACK_ORDER:
        print(f"      桶 {key:14s} 取 {len(buckets[key]):2d} 条送评")

    score_map: dict[int, dict] = {}
    for no, batch in enumerate(batches, 1):
        print(f"   批次 {no}/{len(batches)}（{len(batch)} 条：{_batch_track_summary(batch)}）")
        got = _score_batch(batch)

        missing = [p for p in batch if p["index"] not in got]
        if missing:
            print(f"      ⚠️ 缺 {len(missing)} 条评分，单独重试一次")
            got.update(_score_batch(missing))
            missing = [p for p in batch if p["index"] not in got]
            if missing:
                print(f"      ⚠️ 仍有 {len(missing)} 条缺分，用启发式兜底")

        for p in batch:
            score_map[p["index"]] = _sanitize_score(got.get(p["index"]), p)
        time.sleep(1.0)

    return score_map


# ================= 6. 赛道配额与自适应档位 =================
def _select_report_items(papers: list[dict], score_map: dict[int, dict]) -> dict[str, dict]:
    """按赛道选条目：高分优先，名额不足时逐档放宽（80 -> 60 -> SCORE_FLOOR）。

    放宽只作用于「值得知道」，「强烈推荐」始终要求 >= SCORE_STRONG。
    返回 {track: {"recommended": [...], "worth_knowing": [...], "floor": 实际用到的最低档}}
    """
    by_track: dict[str, list[dict]] = {key: [] for key in TRACK_ORDER}
    for p in papers:
        if p.get("kind") == "framework":
            continue
        s = score_map.get(p["index"], {})
        if s.get("recommendation") == "reject":
            continue
        track = s.get("track")
        if track not in by_track:
            track = p.get("predicted_track", "llm_training")
        by_track[track].append(p)

    selected: dict[str, dict] = {}
    for track in TRACK_ORDER:
        items = sorted(
            by_track[track],
            key=lambda p: score_map.get(p["index"], {}).get("total_score", 0),
            reverse=True,
        )
        strong = [
            p
            for p in items
            if score_map.get(p["index"], {}).get("total_score", 0) >= SCORE_STRONG
        ][:STRONG_PER_TRACK]

        taken = {p["index"] for p in strong}
        room = max(0, TRACK_MAX[track] - len(strong))

        worth: list[dict] = []
        floor_used = SCORE_OK
        for floor in (SCORE_OK, SCORE_FLOOR):
            for p in items:
                if len(worth) >= room:
                    break
                if p["index"] in taken:
                    continue
                if score_map.get(p["index"], {}).get("total_score", 0) < floor:
                    continue
                worth.append(p)
                taken.add(p["index"])
                floor_used = min(floor_used, floor)
            if len(strong) + len(worth) >= TRACK_MIN[track]:
                break

        if len(strong) + len(worth) < TRACK_MIN[track]:
            print(
                f"   ⚠️ {track} 赛道只有 {len(strong) + len(worth)} 条够 {SCORE_FLOOR} 分"
                f"（目标 >={TRACK_MIN[track]}）"
            )

        selected[track] = {
            "recommended": strong,
            "worth_knowing": worth,
            "floor": floor_used,
        }
    return selected


def _selection_total(selection: dict[str, dict]) -> int:
    return sum(len(v["recommended"]) + len(v["worth_knowing"]) for v in selection.values())


# ================= 7. 第二次 LLM 调用：成稿 =================
REPORT_JSON_TEMPLATE = r"""
{
  "report_date": "DATE_PLACEHOLDER",
  "executive_summary": {
    "rl": "强化学习(RL)领域本周最重要发现（1-2句）",
    "coding_agent": "Coding Agent / SWE-bench 领域本周最重要发现（1-2句）",
    "agentic_rl": "通用 Agentic RL / 多智能体领域本周最重要发现（1-2句）",
    "llm_training": "LLM 训练/对齐领域本周最重要发现（1-2句）",
    "rsi_self_evolution": "RSI / 自进化领域本周最重要发现（1-2句）",
    "framework_updates": "框架/仓库本周动态（1-2句，无更新写本周无重要更新）"
  },
  "cross_insights": [
    {"title": "洞察标题", "content": "洞察内容，2-3 句"}
  ],
  "paper_tracks": [
    {
      "track_name": "TRACK_NAME_PLACEHOLDER",
      "recommended": [
        {
          "title": "论文标题（必须与给定条目完全一致）",
          "url": "链接",
          "authors": "作者信息",
          "published": "发布日期",
          "total_score": 88,
          "score_breakdown": {
            "institution_authority": 24,
            "keyword_relevance": 28,
            "timeliness": 18,
            "category_match": 9,
            "title_heat": 7
          },
          "core_contribution": "核心贡献：问题->方法->结果，100-150 字，严格来自摘要",
          "technical_highlights": "技术亮点，1-2 句",
          "difficulty": "Low"
        }
      ],
      "worth_knowing": [
        {
          "title": "论文标题（必须与给定条目完全一致）",
          "url": "链接",
          "one_line_summary": "一句话总结",
          "highlights": "亮点，1 句"
        }
      ]
    }
  ],
  "top_papers": [
    {"title": "论文标题", "url": "链接", "reason": "推荐理由（2-3句）"}
  ]
}
"""


def _report_prompt(
    selection: dict[str, dict],
    score_map: dict[int, dict],
    frameworks: list[dict],
    report_date: str,
) -> str:
    blocks: list[str] = []
    for track in TRACK_ORDER:
        chosen = selection[track]
        blocks.append(
            f"## {TRACK_LABELS[track]}（{len(chosen['recommended'])} 篇强烈推荐 + "
            f"{len(chosen['worth_knowing'])} 篇值得知道）"
        )
        for field, label in (("recommended", "强烈推荐"), ("worth_knowing", "值得知道")):
            for p in chosen[field]:
                s = score_map.get(p["index"], {})
                blocks.append(
                    f"- [{label}] 条目{p['index']}｜{p['title']}\n"
                    f"  链接：{p['url']}\n"
                    f"  作者：{p.get('authors', 'N/A')}｜发布：{p.get('published', '')}"
                    f"｜来源：{p.get('source', '')}\n"
                    f"  预评分：{s.get('total_score', 'N/A')}｜赛道={s.get('track', track)}"
                    f"｜评分明细={json.dumps(s.get('score_breakdown', {}), ensure_ascii=False)}\n"
                    f"  摘要：{(p.get('abstract') or '')[:1200]}\n"
                )
        if chosen["floor"] < SCORE_OK:
            blocks.append(
                f"  （本周该赛道核心论文不足，已把标准从 {SCORE_OK} 分放宽到 "
                f"{chosen['floor']} 分，这批属于「值得知道」，不要写成重大突破）"
            )
        blocks.append("")

    if frameworks:
        blocks.append(f"## {FRAMEWORK_TRACK_LABEL}（{len(frameworks)} 条）")
        for p in frameworks:
            blocks.append(
                f"- 条目{p['index']}｜{p['title']}\n"
                f"  链接：{p['url']}\n"
                f"  发布：{p.get('published', '')}\n"
                f"  内容：{(p.get('abstract') or '')[:900]}\n"
            )
    else:
        blocks.append(f"## {FRAMEWORK_TRACK_LABEL}（本周无更新）")

    template = REPORT_JSON_TEMPLATE.replace("DATE_PLACEHOLDER", report_date).replace(
        "TRACK_NAME_PLACEHOLDER", TRACK_LABELS["rl"]
    )

    return f"""# 角色
你是 AI 前沿论文评审专家兼周报编辑，只做这五类学术内容：RL、Coding Agent、Agentic RL、
LLM 训练/对齐、RSI/自进化；另外汇总训练框架与基准仓库的更新。
⚠️ 不关注机器人、具身智能硬件、自动驾驶、世界模型。

# 任务
下面每个赛道的条目**已经由程序按分数与配额选定**（共 {_selection_total(selection)} 篇学术论文）。
你要做的是给这些条目写正文，而不是重新挑选：

- 严禁删除任何给定条目，也不要把条目从 A 赛道挪到 B 赛道
- 严禁自行新增条目（包括你在别处见过的论文）
- 「强烈推荐」的条目写全 core_contribution / technical_highlights / difficulty
- 「值得知道」的条目写 one_line_summary / highlights
- total_score 与 score_breakdown 直接照抄给定预评分，不要修改分数
- 框架更新条目只放「{FRAMEWORK_TRACK_LABEL}」赛道，评分字段填 "N/A"
- top_papers 给 {TOP_PAPERS_COUNT} 篇（从「强烈推荐」里挑），reason 说明为什么值得读
- cross_insights 给 2-3 条跨赛道洞察
- 每个赛道对应 executive_summary 里的一个字段；某赛道本周确实薄弱就如实写

# 绝对真实性
「核心贡献」「技术亮点」只能来自给定摘要，禁止编造数字、指标、结论、机构。
摘要没提代码就写「摘要未提及」。

# 输出
严格按下面 JSON 结构，纯 JSON，不要任何解释文字或 Markdown 代码块：

{template}

# 已选定的条目（按赛道）
{chr(10).join(blocks)}
"""


def _auto_recommended(rec: dict, score: dict) -> dict:
    abstract = _clean(rec.get("abstract") or "")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s", abstract) if s.strip()]
    return {
        "title": rec["title"],
        "url": rec.get("url", ""),
        "authors": rec.get("authors", "N/A"),
        "published": rec.get("published", ""),
        "total_score": score.get("total_score", 0),
        "score_breakdown": score.get("score_breakdown", {}),
        "core_contribution": " ".join(sentences[:3])[:300] or "见原文摘要",
        "technical_highlights": "",
        "difficulty": "N/A",
        "auto_filled": True,
    }


def _auto_worth_knowing(rec: dict, score: dict) -> dict:
    abstract = _clean(rec.get("abstract") or "")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s", abstract) if s.strip()]
    return {
        "title": rec["title"],
        "url": rec.get("url", ""),
        "authors": rec.get("authors", "N/A"),
        "published": rec.get("published", ""),
        "total_score": score.get("total_score", 0),
        "one_line_summary": (sentences[0][:120] if sentences else "见原文摘要"),
        "highlights": " ".join(sentences[1:2])[:160],
        "auto_filled": True,
    }


def _title_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def _build_report(
    data: Any,
    selection: dict[str, dict],
    frameworks: list[dict],
    score_map: dict[int, dict],
    report_date: str,
) -> dict:
    """把 LLM 的成稿结果规整成确定结构：赛道构成以代码的 selection 为准。"""
    data = data if isinstance(data, dict) else {}

    # 1) 把 LLM 写出的条目按标题收拢（它可能把条目放错赛道）
    written: dict[str, dict] = {}
    for track in data.get("paper_tracks") or []:
        if not isinstance(track, dict):
            continue
        for field in ("recommended", "worth_knowing"):
            for item in track.get(field) or []:
                if isinstance(item, dict) and item.get("title"):
                    written.setdefault(_title_key(item["title"]), item)

    tracks: list[dict] = []
    for track in TRACK_ORDER:
        chosen = selection[track]
        entry: dict = {"track_name": TRACK_LABELS[track], "recommended": [], "worth_knowing": []}
        for field, factory in (
            ("recommended", _auto_recommended),
            ("worth_knowing", _auto_worth_knowing),
        ):
            for rec in chosen[field]:
                score = score_map.get(rec["index"], {})
                item = written.get(_title_key(rec["title"]))
                if not item:
                    item = factory(rec, score)
                else:
                    item = dict(item)
                    item["title"] = rec["title"]  # 统一用候选里的原始标题
                    item["url"] = rec.get("url", "")
                    item.setdefault("authors", rec.get("authors", "N/A"))
                    item.setdefault("published", rec.get("published", ""))
                    item["total_score"] = score.get("total_score", item.get("total_score", 0))
                    item["score_breakdown"] = score.get(
                        "score_breakdown", item.get("score_breakdown", {})
                    )
                    if field == "recommended" and not item.get("core_contribution"):
                        item["core_contribution"] = _auto_recommended(rec, score)[
                            "core_contribution"
                        ]
                    if field == "worth_knowing" and not item.get("one_line_summary"):
                        item["one_line_summary"] = _auto_worth_knowing(rec, score)[
                            "one_line_summary"
                        ]
                item["source"] = rec.get("source", "")
                entry[field].append(item)
        tracks.append(entry)

    framework_items = [
        {
            "title": fw["title"],
            "url": fw["url"],
            "authors": fw.get("authors", "N/A"),
            "published": fw.get("published", ""),
            "total_score": "N/A",
            "score_breakdown": {"institution_authority": "N/A"},
            "core_contribution": (fw.get("abstract") or "")[:400],
            "technical_highlights": "",
            "difficulty": "N/A",
            "source": fw.get("source", "github_release"),
        }
        for fw in frameworks
    ]
    tracks.append(
        {"track_name": FRAMEWORK_TRACK_LABEL, "recommended": framework_items, "worth_knowing": []}
    )

    # 2) 执行摘要
    summary = data.get("executive_summary")
    if not isinstance(summary, dict):
        summary = {}
    for key in (
        "rl",
        "coding_agent",
        "agentic_rl",
        "llm_training",
        "rsi_self_evolution",
        "framework_updates",
    ):
        if not summary.get(key):
            summary[key] = "本周无显著更新"
    if not frameworks:
        summary["framework_updates"] = "本周无重要更新"
    elif summary.get("framework_updates") in ("", "本周无显著更新"):
        # LLM 没写摘要时的确定性兜底：至少把仓库和版本列出来
        names = [re.sub(r"^\[Framework Update\]\s*", "", fw["title"]) for fw in frameworks]
        summary["framework_updates"] = (
            f"本周 {len(frameworks)} 个仓库有更新：" + "、".join(names[:4])
        )

    # 3) top_papers：只允许已选条目，不足 8 条从「强烈推荐」补齐
    allowed = {
        _title_key(rec["title"]): rec
        for track in TRACK_ORDER
        for field in ("recommended", "worth_knowing")
        for rec in selection[track][field]
    }
    top: list[dict] = []
    seen: set[str] = set()
    for item in data.get("top_papers") or []:
        if not isinstance(item, dict):
            continue
        key = _title_key(str(item.get("title") or ""))
        rec = allowed.get(key)
        if not rec or key in seen:
            continue
        seen.add(key)
        top.append(
            {
                "title": rec["title"],
                "url": rec.get("url", ""),
                "reason": _clean(str(item.get("reason") or ""))[:200],
            }
        )
    for track in TRACK_ORDER:
        for rec in selection[track]["recommended"]:
            if len(top) >= 8:
                break
            key = _title_key(rec["title"])
            if key in seen:
                continue
            seen.add(key)
            top.append(
                {
                    "title": rec["title"],
                    "url": rec.get("url", ""),
                    "reason": str(score_map.get(rec["index"], {}).get("reason") or "")[:160],
                }
            )

    cross = data.get("cross_insights")
    cross = [i for i in cross if isinstance(i, dict)] if isinstance(cross, list) else []

    return {
        "report_date": report_date,
        "executive_summary": summary,
        "cross_insights": cross,
        "paper_tracks": tracks,
        "top_papers": top,
    }


def generate_report_with_llm(
    papers: list[dict],
    score_map: dict[int, dict],
    selection: dict[str, dict],
) -> dict | None:
    if not papers:
        return None

    report_date = datetime.now().strftime("%Y-%m-%d")
    frameworks = [p for p in papers if p.get("kind") == "framework"]
    selection_total = _selection_total(selection)
    if selection_total == 0:
        print("❌ 没有选中任何论文，无法生成周报。")
        return None

    prompt = _report_prompt(selection, score_map, frameworks, report_date)
    print(
        f"   成稿输入 {selection_total} 篇论文 + {len(frameworks)} 条框架"
        f"（约 {len(prompt) // 4} tokens）"
    )
    content = call_llm(prompt, temperature=0.2, max_tokens=REPORT_MAX_TOKENS)
    data = parse_json_response(content)
    if not isinstance(data, dict):
        print("❌ 大模型未返回有效 JSON，改用纯代码兜底稿（正文按摘要生成）。")
        data = {}

    report = _build_report(data, selection, frameworks, score_map, report_date)

    # 兜底：只做标题级排除（正文命中在抓取阶段已判定，这里再用正文会误删）
    for track in report["paper_tracks"]:
        for field in ("recommended", "worth_knowing"):
            kept = [i for i in track[field] if not _title_excluded(str(i.get("title", "")))]
            if len(kept) != len(track[field]):
                print(
                    f"   ⚠️ {track['track_name']} 剔除 "
                    f"{len(track[field]) - len(kept)} 条标题命中排除词"
                )
            track[field] = kept
    report["top_papers"] = [
        i for i in report["top_papers"] if not _title_excluded(str(i.get("title", "")))
    ]
    return report


# ================= 8. Markdown 转 HTML =================
MD_FIELDS = {
    "core_contribution",
    "technical_highlights",
    "one_line_summary",
    "highlights",
    "application_tip",
    "content",
    "reason",
    "rl",
    "coding_agent",
    "agentic_rl",
    "llm_training",
    "rsi_self_evolution",
    "framework_updates",
}


def process_markdown_to_html(report_data: dict) -> dict:
    md = markdown.Markdown(extensions=["extra"])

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


# ================= 9. 渲染 HTML =================
def render_html(report_data: dict) -> None:
    os.makedirs("templates", exist_ok=True)
    template_path = os.path.join("templates", "report.html")
    if not os.path.exists(template_path):
        print(f"❌ 模板文件不存在: {template_path}")
        return

    env = Environment(loader=FileSystemLoader("templates"))
    template = env.get_template("report.html")
    html_content = template.render(**report_data)

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    print("✅ 精美 HTML 周报已生成: index.html")


# ================= 10. 保存 Markdown =================
def save_as_markdown(report_data: dict) -> str:
    os.makedirs("reports", exist_ok=True)
    date_str = report_data.get("report_date", datetime.now().strftime("%Y-%m-%d"))
    filename = f"reports/{date_str}.md"

    md_content = f"# 🤖 AI 前沿周报 - {date_str}\n\n"

    md_content += "## 📌 执行摘要\n\n"
    summary = report_data.get("executive_summary", {})
    for key, label in [
        ("rl", "🧠 **强化学习 (RL)**"),
        ("coding_agent", "💻 **Coding Agent**"),
        ("agentic_rl", "🤖 **Agentic RL / 多智能体**"),
        ("llm_training", "🏋️ **LLM 训练/对齐**"),
        ("rsi_self_evolution", "🔄 **RSI / 自进化**"),
        ("framework_updates", "🛠️ **框架与基准动态**"),
    ]:
        md_content += f"- {label}: {summary.get(key, '本周无显著更新')}\n"
    md_content += "\n"

    if report_data.get("cross_insights"):
        md_content += "## 💡 跨领域洞察\n\n"
        for insight in report_data["cross_insights"]:
            md_content += f"### {insight.get('title', '')}\n{insight.get('content', '')}\n\n"

    for track in report_data.get("paper_tracks", []):
        md_content += f"## 📚 {track['track_name']}\n\n"

        if track.get("recommended"):
            md_content += "### 🌟 强烈推荐\n\n"
            for p in track["recommended"]:
                md_content += f"#### [{p['title']}]({p['url']})\n\n"
                md_content += (
                    f"**作者**: {p.get('authors', 'N/A')} | "
                    f"**发布**: {p.get('published', 'N/A')}\n\n"
                )

                sb = p.get("score_breakdown") or {}
                if str(sb.get("institution_authority")) == "N/A":
                    md_content += "*<sub>📊 框架/基准更新，不参与学术评分</sub>*\n\n"
                else:
                    md_content += (
                        f"*<sub>📊 评分明细: 权威 {sb.get('institution_authority', '-')}"
                        f" | 相关 {sb.get('keyword_relevance', '-')}"
                        f" | 时效 {sb.get('timeliness', '-')}"
                        f" | 分类 {sb.get('category_match', '-')}"
                        f" | 热度 {sb.get('title_heat', '-')}"
                        f" ➔ **总分: {p.get('total_score', 'N/A')}**</sub>*\n\n"
                    )

                md_content += f"{p.get('core_contribution', '')}\n\n"
                if p.get("technical_highlights"):
                    md_content += f"**技术亮点**: {p['technical_highlights']}\n\n"
                md_content += f"**落地难度**: {p.get('difficulty', 'N/A')}\n\n---\n\n"

        if track.get("worth_knowing"):
            md_content += "### 📖 值得知道\n\n"
            for p in track["worth_knowing"]:
                md_content += (
                    f"- **[{p['title']}]({p['url']})**: {p.get('one_line_summary', '')}\n"
                )
                if p.get("highlights"):
                    md_content += f"  - ✨ {p['highlights']}\n"
                if p.get("application_tip"):
                    md_content += f"  - 💡 {p['application_tip']}\n"
            md_content += "\n"

    if report_data.get("top_papers"):
        md_content += "## 🏆 值得深入阅读的 Top Papers\n\n"
        for i, p in enumerate(report_data["top_papers"], 1):
            md_content += f"{i}. **[{p['title']}]({p['url']})**\n   > {p.get('reason', '')}\n\n"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"✅ Markdown 周报已保存: {filename}")
    return filename


# ================= 11. 推送通知 =================
def push_notification(page_url: str) -> None:
    if not WEBHOOK_URL:
        print("⚠️ 未配置 WEBHOOK_URL，跳过推送。")
        return

    payload = {
        "msgtype": "text",
        "text": {"content": f"🚀 本周 AI 前沿周报已生成！\n✨ 点击查看精美网页版：{page_url}"},
    }
    try:
        requests.post(WEBHOOK_URL, json=payload, timeout=HTTP_TIMEOUT)
        print("✅ 推送通知已发送")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 推送失败: {e}")


# ================= 12. 主流程 =================
def main() -> None:
    parser = argparse.ArgumentParser(description="AI 前沿周报")
    parser.add_argument("--collect-only", action="store_true", help="只采集，不调用 LLM")
    parser.add_argument("--days", type=int, default=None, help="覆盖 RECENT_DAYS")
    args = parser.parse_args()

    global RECENT_DAYS
    if args.days:
        RECENT_DAYS = args.days

    started = time.time()
    print("1. 正在从多源获取论文与框架数据...")
    papers = fetch_papers()
    print(f"   最终候选 {len(papers)} 条。")

    if not papers:
        print("❌ 未找到条目，退出。")
        raise SystemExit(0)

    academic = [p for p in papers if p.get("kind") != "framework"]
    buckets = _bucket_for_scoring(academic)
    print("   分桶情况（决定各赛道送评条数）：")
    for key in TRACK_ORDER:
        print(f"      {key:14s} {len(buckets[key]):3d} 条送评")

    if args.collect_only:
        for p in papers:
            print(f"   [{p['index']}] ({p['source']}/{p['predicted_track']}) {p['title'][:80]}")
        print(f"✅ 采集完成，用时 {time.time() - started:.1f}s")
        return

    if not LLM_API_KEY:
        print("❌ 未配置 LLM_API_KEY（或用 --collect-only 只采集）")
        raise SystemExit(1)

    print("2. 第一次 LLM 调用：分赛道分批评分...")
    score_map = score_papers(papers)
    print(f"   已评分 {len(score_map)} 条。")

    print("3. 按赛道配额与自适应档位选稿...")
    selection = _select_report_items(papers, score_map)
    for key in TRACK_ORDER:
        chosen = selection[key]
        print(
            f"      {key:14s} 强烈推荐 {len(chosen['recommended'])} + 值得知道 "
            f"{len(chosen['worth_knowing'])}（档位 {chosen['floor']}）"
        )
    print(
        f"   合计 {_selection_total(selection)} 篇"
        f"（目标 {REPORT_PAPER_TARGET_MIN}-{REPORT_PAPER_TARGET_MAX}）"
    )

    print("4. 第二次 LLM 调用：生成完整周报...")
    report_data = generate_report_with_llm(papers, score_map, selection)
    if not report_data:
        print("❌ 大模型未能返回有效的 JSON 数据，请检查 API 配置或重试。")
        raise SystemExit(1)

    print("5. 正在处理 Markdown 格式并渲染精美 HTML...")
    clean_data = process_markdown_to_html(report_data)
    render_html(clean_data)

    print("6. 正在生成 Markdown 归档文件...")
    save_as_markdown(report_data)

    owner = os.getenv("GITHUB_REPOSITORY_OWNER", "")
    repo_full = os.getenv("GITHUB_REPOSITORY", "")
    if owner and repo_full:
        repo_name = repo_full.split("/")[-1]
        github_pages_url = f"https://{owner}.github.io/{repo_name}/"
    else:
        github_pages_url = "（本地运行，未配置 GitHub Pages 地址）"

    push_notification(github_pages_url)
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
