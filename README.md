# market-psychology-risk-lab

[![tests](https://github.com/XaroDXC/market-psychology-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/XaroDXC/market-psychology-risk-lab/actions/workflows/ci.yml)

A test bench for trading ideas. Each idea runs with double fees, with its trades reversed, and against random days. Of the eight included here, two pass.

![Three strategies on made-up prices, with the last year kept hidden until the end](assets/equity_comparison.svg)

This is the public part of my trading system. The real one is private. Everything here runs on made-up prices, so it runs without an account or a key.

## Run it

You need Python 3.11 or newer and nothing else.

```bash
PYTHONPATH=src python -B -m risklab.cli run
python -B -m unittest discover -s tests
```

In PowerShell, set the path first with `$env:PYTHONPATH="src"`.

## What to look at first

**An idea that looks fine until you pay for it.** `breaker_trap` makes 4.94% before costs and 0.25% after them. Double the costs and it loses 4.10%. That one is thrown out. The code is in [`playbooks/controls.py`](src/risklab/playbooks/controls.py).

**An append-only list of ideas.** Every idea is written to a database before its test runs. The database refuses to change or delete a row, so failed ideas stay visible. See [`forward_veto.py`](src/risklab/forward_veto.py).

**Position size based on closed profit.** Risk grows only from closed profit. An open trade that happens to be up $2,400 changes the next size by $0. See [`progressive_risk.py`](src/risklab/progressive_risk.py).

**Three failure cases.** Each has a drill that repeats it, for example cancelling the old stop before the new one is confirmed. They are in [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md).

## What it doesn't show

It doesn't show that any of this makes money. The prices are generated, and real markets are harsher.

All tables are in [docs/RESULTS.md](docs/RESULTS.md), and the nine checks required before real orders are in [docs/LIVE_9_GATES.md](docs/LIVE_9_GATES.md).

## How it was made

I designed it and decided what counts as a failure. The code was written with AI agents, and a second model reviewed it.

You can try the sizing rules on a live price at [daniel-arnaut.pages.dev](https://daniel-arnaut.pages.dev/#try).
