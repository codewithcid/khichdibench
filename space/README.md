---
title: KhichdiBench
emoji: 🍲
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: true
license: apache-2.0
short_description: LLM leaderboard for code-mixed Indian languages
tags:
  - leaderboard
  - code-mixing
  - hinglish
  - tanglish
  - indic
  - multilingual
---

# KhichdiBench leaderboard

How well do language models understand the way India actually types? Hinglish, Tanglish,
Malayalam-English and more, often in Roman script.

This Space shows the live results from
[codewithcid/khichdibench](https://github.com/codewithcid/khichdibench). Scores update
automatically: a GitHub workflow evaluates requested models and commits `results/all.json`,
which this app reads.

[Request a model](https://github.com/codewithcid/khichdibench/issues/new?template=model-request.yml)
· [Contribute test cases](https://github.com/codewithcid/khichdibench/blob/main/cases/README.md)
