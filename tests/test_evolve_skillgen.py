"""AC-25：同一能力第二次生成必须是 `patch` 而非 `create`。

`evolve/skillgen.py:415 _match_catalog` 决定 C-13 payload 的 `action`：
目录里已有同名技能（或描述高度重合）→ `patch` + `base_revision`；
否则 → `create` 且**不得**携带 `base_revision`。

这条判据此前只有实现、零测试（0.2.0 审计发现）。
"""

from __future__ import annotations

import json

import pytest

from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.skillgen import SkillBudget, SkillGenerator, _match_catalog, _validate


def _draft(**over):
    payload = {
        "name": "deploy-checklist",
        "description": "在部署前检查配置、备份与回滚路径",
        "when_to_use": "当用户要求部署服务时使用。",
        "procedure": ["读取配置", "备份数据库", "执行部署"],
        "pitfalls": ["跳过备份会导致无法回滚"],
        "verification": ["检查服务健康端点返回 200"],
    }
    payload.update(over)
    return _validate(payload)


# --------------------------------------------------------------------------
# _match_catalog：纯函数层
# --------------------------------------------------------------------------


def test_same_name_in_catalog_yields_patch_with_the_active_revision():
    """同名技能在目录里 → patch，且 base_revision 取目录里的 revision。"""
    draft = _draft()
    catalog = [{"name": "deploy-checklist", "revision": 7, "description": "旧描述"}]

    action, base_revision = _match_catalog(draft, catalog)

    assert action == "patch"
    assert base_revision == 7


def test_empty_catalog_yields_create_with_zero_base_revision():
    """目录为空 → create，base_revision 必须是 0。"""
    action, base_revision = _match_catalog(_draft(), [])

    assert action == "create"
    assert base_revision == 0


def test_high_word_overlap_with_a_differently_named_skill_also_yields_patch():
    """名字不同但描述词重叠 ≥4 → 仍判 patch（避免同一能力长出两个技能）。

    注意：分词器是 `[\\w\\u4e00-\\u9fff]+`，**整段连续中文是一个 token**。
    所以重叠要落在英文/数字词上才数得够——这是实现的真实行为，不是测试取巧。
    中文短句场景由下面的 `test_chinese_only_descriptions_cannot_reach_the_overlap_threshold`
    单独钉住。
    """
    draft = _draft(
        name="deploy-preflight",
        description="deploy check config backup rollback path preflight",
    )
    catalog = [
        {
            "name": "release-runbook",
            "revision": 3,
            "description": "deploy check config backup rollback path steps",
        }
    ]

    action, base_revision = _match_catalog(draft, catalog)

    assert action == "patch"
    assert base_revision == 3


def test_chinese_only_descriptions_cannot_reach_the_overlap_threshold():
    """已知局限：纯中文描述下「词重叠 ≥4」分支实际失效，只剩同名匹配。

    `[\\w\\u4e00-\\u9fff]+` 把连续中文整段当一个 token，两条语义高度相似的中文
    描述通常只重叠 1 个 token。这里钉住当前行为，防止有人以为它按中文分词工作。
    """
    draft = _draft(name="deploy-preflight", description="在部署前检查配置、备份与回滚路径")
    catalog = [
        {
            "name": "release-runbook",
            "revision": 3,
            "description": "在部署前检查配置、备份与回滚路径的完整步骤",
        }
    ]

    action, _ = _match_catalog(draft, catalog)

    assert action == "create", "纯中文重叠达不到阈值；同名才会走 patch"


def test_unrelated_catalog_entry_does_not_force_patch():
    """词重叠不足 → 不能误判成 patch，否则会把无关技能改坏。"""
    draft = _draft(name="deploy-checklist", description="在部署前检查配置、备份与回滚路径")
    catalog = [
        {"name": "write-poem", "revision": 9, "description": "根据主题写一首中文现代诗"}
    ]

    action, base_revision = _match_catalog(draft, catalog)

    assert action == "create"
    assert base_revision == 0


def test_catalog_entries_that_are_not_mappings_are_skipped():
    """目录里混入脏数据不能炸，也不能被当成匹配。"""
    action, base_revision = _match_catalog(_draft(), ["not-a-mapping", None, 42])

    assert action == "create"
    assert base_revision == 0


# --------------------------------------------------------------------------
# maybe_propose：接线层（C-13 payload 形状）
# --------------------------------------------------------------------------


class _ScriptedLLM:
    """按顺序返回预设 JSON 字符串的假 LLM。"""

    def __init__(self, *payloads):
        self.payloads = list(payloads)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        item = self.payloads.pop(0) if self.payloads else "{}"
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)


def _turns():
    """越过 gate 的最小轨迹：全部 completed、≥5 次成功调用、≥2 种工具。"""
    return [
        {
            "turn_id": "t1",
            "state": "completed",
            "tool_calls": [
                {"tool": "read_file", "ok": True},
                {"tool": "read_file", "ok": True},
                {"tool": "shell", "ok": True},
            ],
        },
        {
            "turn_id": "t2",
            "state": "completed",
            "tool_calls": [
                {"tool": "shell", "ok": True},
                {"tool": "read_file", "ok": True},
            ],
        },
    ]


def _generator(llm):
    settings = EvolveSettings(enabled=True)
    return SkillGenerator(
        settings,
        llm=llm,
        budget=SkillBudget(settings.session_budget_skills, settings.daily_budget_skills),
    )


def _llm_payload(**over):
    base = {
        "name": "deploy-checklist",
        "description": "在部署前检查配置、备份与回滚路径",
        "when_to_use": "当用户要求部署服务时使用。",
        "procedure": ["读取配置", "备份数据库", "执行部署"],
        "pitfalls": ["跳过备份会导致无法回滚"],
        "verification": ["检查服务健康端点返回 200"],
    }
    base.update(over)
    return base


@pytest.mark.asyncio
async def test_second_proposal_for_the_same_skill_is_a_patch_carrying_base_revision():
    """AC-25 本体：目录已有该技能时，payload 是 patch 且带 base_revision。"""
    gen = _generator(_ScriptedLLM(_llm_payload()))

    payload = await gen.maybe_propose(
        session_id="s1",
        turns=_turns(),
        catalog=[{"name": "deploy-checklist", "revision": 4, "description": "旧版"}],
    )

    assert payload is not None, "gate 已通过、LLM 有输出，必须产出提案"
    assert payload["action"] == "patch"
    assert payload["base_revision"] == 4


@pytest.mark.asyncio
async def test_first_proposal_is_a_create_without_base_revision():
    """首次生成是 create，且**不得**出现 base_revision（C-13：create 必须缺省/0）。"""
    gen = _generator(_ScriptedLLM(_llm_payload()))

    payload = await gen.maybe_propose(session_id="s1", turns=_turns(), catalog=[])

    assert payload is not None
    assert payload["action"] == "create"
    assert "base_revision" not in payload


@pytest.mark.asyncio
async def test_patch_revision_comes_from_the_catalog_not_from_the_model():
    """base_revision 必须取自目录的真实 revision，模型无权决定。"""
    gen = _generator(_ScriptedLLM(_llm_payload(base_revision=999)))

    payload = await gen.maybe_propose(
        session_id="s1",
        turns=_turns(),
        catalog=[{"name": "deploy-checklist", "revision": 2, "description": "旧版"}],
    )

    assert payload is not None
    assert payload["base_revision"] == 2, "模型自报的 999 必须被目录值覆盖"


@pytest.mark.asyncio
async def test_a_rejected_draft_produces_no_proposal():
    """草稿不合法 → None，不能退化成 create 硬发出去。"""
    bad = _llm_payload(name="Not A Valid Name!!")
    gen = _generator(_ScriptedLLM(bad, bad))

    payload = await gen.maybe_propose(session_id="s1", turns=_turns(), catalog=[])

    assert payload is None
