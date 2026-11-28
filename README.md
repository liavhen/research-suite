# research-skills

Agent skills for reading and working with research papers, written for [Claude Code](https://claude.com/claude-code).

| Skill | What it does |
|---|---|
| [`paper-digest`](paper-digest/SKILL.md) | Fast, critical digest of one unfamiliar paper: positioning among rival approaches, main message, contributions, key insight, a claims-vs-evidence table, credibility, limitations, and a read/skim/skip verdict. |

## Install

```bash
git clone https://github.com/liavhen/research-skills.git
mkdir -p ~/.claude/skills
ln -s "$PWD/research-skills/paper-digest" ~/.claude/skills/paper-digest
```

## Use

```
/paper-digest 2603.14504
/paper-digest https://arxiv.org/abs/2604.27147
/paper-digest ~/Downloads/paper.pdf
```

For arXiv papers it reads the LaTeX source when available (exact equations and tables), and falls back to the PDF.
Venue/acceptance status is taken from arXiv metadata, the paper's style file, or a web search, and the source is always stated.
