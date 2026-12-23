# Forecasting bot for the Metaculus FutureEval bot tournaments

A small, self-contained bot that answers forecasting questions without any person in the loop.
It is written for the Metaculus bot tournaments (rules: https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/).

## What it does

Status: the 20-minute timer is switched off and the bot posts nothing until the practice runs have been checked.

When the timer is on (GitHub Actions schedule, every 20 minutes) it:

1. lists the open questions in the tournaments it is entered in and skips the ones it already answered;
2. researches each new question in several steps:
   - the model writes 4 search queries from the question and its resolution rules,
   - the bot collects headlines from Google News and Bing News (and AskNews when a key is set),
   - opens the top articles and keeps the readable text,
   - looks up open prediction markets on the same subject (Manifold, Polymarket),
   - the model condenses all of it into a short factual brief;
3. asks the model for a forecast 5 times and combines the answers
   (median for yes/no, mean for multiple choice, averaged curve for numbers);
4. posts the forecast and a private comment with the research and reasoning.

It handles all four question types (yes/no, multiple choice, numeric, discrete) and grouped questions.

Safety rails: probabilities are kept between 3% and 97% (a confident miss costs far more than a
confident hit earns under log scoring); every option in a multiple-choice question keeps some
probability; numeric curves are checked against the Metaculus format rules before posting.

## Files

| File | Purpose |
| --- | --- |
| `bot.py` | the whole bot (needs only `requests` and `numpy`) |
| `test_bot.py` | offline checks; run before every scheduled run |
| `.github/workflows/forecast.yaml` | the 20-minute schedule |
| `requirements.txt`, `LICENSE` (MIT) | |

## Settings

Secrets (GitHub: Settings > Secrets and variables > Actions > New repository secret):

| Name | Needed | What it is |
| --- | --- | --- |
| `METACULUS_TOKEN` | yes | the bot account's API key from Metaculus |
| one of `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `NEBIUS_API_KEY`, `OPENAI_API_KEY` | yes | the model the bot thinks with |
| `ASKNEWS_API_KEY` | no | extra news search, free for registered bot makers |

Variables (same page, "Variables" tab), all optional:

| Name | Default | Meaning |
| --- | --- | --- |
| `MODEL` | depends on the key | model name, e.g. `anthropic/claude-sonnet-5.6` on OpenRouter. Several names separated by commas make the bot rotate through them, so each forecast combines more than one model |
| `RUNS_PER_QUESTION` | 5 | model answers combined per question |
| `TOURNAMENTS` | `minibench,fall-futureeval-2026` | tournaments to enter; a new FutureEval bot season is also picked up by itself |
| `UPDATE_TOURNAMENTS` | empty | tournaments where forecasts are refreshed every 72 hours (Market Pulse) |

## Running it by hand

```
pip install -r requirements.txt
python test_bot.py                                   # offline checks
MOCK_LLM=1 DRY_RUN=1 TOURNAMENTS=bot-testing-area python bot.py   # full pipeline, canned model, posts nothing
DRY_RUN=1 OPENROUTER_API_KEY=... python bot.py       # real model, posts nothing
```

Do not use dry runs on open tournament questions to tune the bot: the rules forbid previewing the
bot's forecasts on open questions and then changing it. Test on `bot-testing-area`.

## Model calls and cost

Per question: 1 call to plan searches, 1 to write the brief, 5 to forecast = 7 calls,
roughly 6,000 words in and 800 out each. A season has 300-400 questions.

## Known weak point: the schedule

Questions stay open about 3 hours. GitHub's own timer can skip runs: the maker of another open-source bot
(nostreambot) measured that GitHub delivered about 22% of scheduled runs over 12 days in 2026 and added an outside
timer (cron-job.org) that starts the workflow twice an hour. Do the same before a scored season, or questions will be missed.

## Status

Tested on 2026-12-22 against live Metaculus questions in dry-run mode with a canned model
(no forecasts posted, no real model called). Not yet run with a real model or a real token.
