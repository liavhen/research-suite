# research-suite

Agent skills and tools for running a research project with [Claude Code](https://claude.com/claude-code): reading papers, and running experiments on a GPU cluster.

| Skill | What it does |
|---|---|
| [`gpu-dispatcher`](gpu-dispatcher/SKILL.md) | Makes one session the central job dispatcher on a Slurm cluster: a queue for every run request (from you or other sessions), placement on free GPUs inside your held allocations, GPU→CPU stage chaining, and automatic handling of OOM, preemption and transient failures, with Slack alerts. Ships its daemon + `fwd` CLI (stdlib Python). |
| [`paper-digest`](paper-digest/SKILL.md) | Fast, critical digest of one unfamiliar paper: positioning among rival approaches, main message, contributions, key insight, a claims-vs-evidence table, credibility, limitations, and a read/skim/skip verdict. |

## Install

```bash
git clone https://github.com/liavhen/research-suite.git
mkdir -p ~/.claude/skills ~/.local/bin
ln -s "$PWD/research-suite/paper-digest" ~/.claude/skills/paper-digest
ln -s "$PWD/research-suite/gpu-dispatcher" ~/.claude/skills/gpu-dispatcher
ln -s "$PWD/research-suite/gpu-dispatcher/dispatch/fwd" ~/.local/bin/fwd     # dispatcher CLI
```

## Use

```
/gpu-dispatcher        # in the session that should own the GPUs; then follow its setup steps
fwd submit --name train --cmd 'python train.py' --gpu-mem 40 --exclusive    # from any session
```


```
/paper-digest 2603.14504
/paper-digest https://arxiv.org/abs/2604.27147
/paper-digest ~/Downloads/paper.pdf
```

For arXiv papers it reads the LaTeX source when available (exact equations and tables), and falls back to the PDF.
Venue/acceptance status is taken from arXiv metadata, the paper's style file, or a web search, and the source is always stated.
