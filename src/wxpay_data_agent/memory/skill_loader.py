"""Progressive Disclosure Skill Loader for hot-pluggable skills/*.md SOPs."""

from __future__ import annotations

import threading
from pathlib import Path

import yaml

from wxpay_data_agent.config import get_settings
from wxpay_data_agent.schemas.common import UserRole
from wxpay_data_agent.schemas.runtime import SkillPack
from wxpay_data_agent.schemas.tools import LoadSkillOutput


class SkillAccessError(ValueError):
    """Raised when requesting an unknown, path-traversal, or unauthorized skill."""


def _parse_frontmatter(raw_text: str) -> tuple[dict, str]:
    text = raw_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, raw_text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, raw_text
    meta = yaml.safe_load(parts[1])
    body = parts[2].lstrip("\r\n")
    return (meta if isinstance(meta, dict) else {}), body


class SkillLoader:
    """Loads compact skill menus upfront and full SOP bodies strictly on demand."""

    def __init__(self, skills_dir: Path | str | None = None) -> None:
        self.skills_dir = (
            Path(skills_dir) if skills_dir else get_settings().resolved_skills_dir
        )
        self._lock = threading.RLock()

    def list_skills(self, role: UserRole | None = None) -> list[SkillPack]:
        with self._lock:
            if not self.skills_dir.is_dir():
                return []
            packs: list[SkillPack] = []
            for path in sorted(self.skills_dir.glob("*.md")):
                raw = path.read_text(encoding="utf-8")
                meta, _ = _parse_frontmatter(raw)
                sname = str(meta.get("skill_name") or path.stem)
                allowed = [str(r) for r in meta.get("allowed_roles", [])]
                if role is not None and allowed and role.value not in allowed:
                    continue
                packs.append(
                    SkillPack(
                        skill_name=sname,
                        summary=str(meta.get("summary") or sname),
                        trigger_hint=str(meta.get("trigger_hint") or ""),
                        file_path=str(path),
                        content=None,
                    )
                )
            return packs

    def get_skill_menu(self, role: UserRole | None = None) -> str:
        """Render a compact Progressive Disclosure menu (~100 tokens) for Turn-1 prompt."""
        packs = self.list_skills(role=role)
        if not packs:
            return "(暂无可用排障技能手册)"
        lines = ["可用按需排障技能菜单（仅命中对应场景时调用 load_skill 加载全文）："]
        for p in packs:
            lines.append(f"- {p.skill_name}: {p.summary}（{p.trigger_hint}）")
        return "\n".join(lines)

    def load_skill(
        self, skill_name: str, role: UserRole | None = None
    ) -> LoadSkillOutput:
        """Load full Markdown SOP body with strict whitelist & traversal check."""
        cleaned = skill_name.strip().removesuffix(".md")
        if not cleaned or any(sep in cleaned for sep in ("/", "\\", "..")):
            raise SkillAccessError(
                f"Invalid skill_name '{skill_name}': path traversal is forbidden."
            )

        with self._lock:
            available = {p.skill_name: p for p in self.list_skills(role=None)}
            pack = available.get(cleaned)
            if pack is None:
                raise SkillAccessError(
                    f"Unknown skill '{skill_name}'. Available skills: {sorted(available)}"
                )

            raw = Path(pack.file_path).read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            allowed = [str(r) for r in meta.get("allowed_roles", [])]
            if role is not None and allowed and role.value not in allowed:
                raise SkillAccessError(
                    f"Role '{role.value}' is not allowed to load skill '{cleaned}'."
                )
            return LoadSkillOutput(skill_name=cleaned, content=body.strip())
