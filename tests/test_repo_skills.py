"""Verify the checked-in agent skill entrypoints and local references."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / ".github" / "skills"
SKILLS = ("vishtuti-data-curator", "vishtuti-checkpoint-auditor", "vishtuti-review-gate")


class RepoSkillsTests(unittest.TestCase):
    def test_skill_frontmatter_discovery(self):
        for name in SKILLS:
            with self.subTest(skill=name):
                path = SKILL_ROOT / name / "SKILL.md"
                text = path.read_text(encoding="utf-8")
                _, metadata, body = text.split("---", 2)
                fields = dict(line.split(":", 1) for line in metadata.strip().splitlines())
                self.assertEqual(fields["name"].strip(), name)
                self.assertRegex(name, r"^[a-z0-9-]{1,64}$")
                self.assertTrue(fields["description"].strip())
                self.assertTrue(body.strip())

    def test_local_workflow_references_resolve_within_repo(self):
        documents = [ROOT / "docs" / "WORKFLOW-ARCHITECTURE.md"]
        documents += [SKILL_ROOT / name / "SKILL.md" for name in SKILLS]
        for path in documents:
            for destination in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if "://" in destination or destination.startswith("#"):
                    continue
                target = (path.parent / destination.split("#", 1)[0]).resolve()
                with self.subTest(document=path.name, link=destination):
                    self.assertTrue(ROOT in target.parents, f"reference outside repo: {destination}")
                    self.assertTrue(target.is_file(), f"missing local reference: {destination}")


if __name__ == "__main__":
    unittest.main()
