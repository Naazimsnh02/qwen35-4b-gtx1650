"""Additional workloads for a same-build A/B, distinct from the three tuning prompts."""

import sys

from release_eval import server

workloads = [
    (
        "debug",
        "A Python service starts fast but builds up memory after a few hours. Give a junior engineer a concrete debugging plan. Cover a reproducible test, measurements, likely causes, and how to check a fix.",
    ),
    (
        "sql",
        "Write a SQL query for SQLite to find the three best-selling items each month by quantity. Table sales has columns purchased_at, item_id and qty. Handle ties, then explain the query and give a small test case.",
    ),
    (
        "writing",
        "Write the opening 250 words of a children's story in which a tiny lighthouse floats down a river. Include a conversation and a surprising sound.",
    ),
    (
        "planning",
        "Plan a 90-minute training session for first-time open source contributors learning git. Provide a timetable, two hands-on exercises, a checklist and likely mistakes.",
    ),
    (
        "summary",
        "Write a project retrospective with a timeline, root cause, and three actions with owners and due dates. Only use these notes and flag any missing details. Monday: feedback portal opened to 50 people. Tuesday: 12 empty tickets appeared. Wednesday: Mira found an optional text field in the mobile form. Thursday: Jo made it required on the server. Friday: 20 more people joined. No new empty tickets appeared.",
    ),
    (
        "js",
        "Write a JavaScript debounce function that supports cancellation, preserves the calling context, and forwards arguments. Include a demonstration and explain how to test trailing calls.",
    ),
    (
        "explanation",
        "A friend keeps confusing probability with odds. Explain both with a bag of red and green marbles, show the conversions in both directions and finish with two practice questions.",
    ),
    (
        "format",
        "Create a JSON array of 12 fictional library books for testing a catalog. Each has an integer id, title, author, year and Boolean available. Use varied titles and authors. Return only JSON.",
    ),
]
for mode in sys.argv[1:]:
    if mode not in ("balanced", "control"):
        raise ValueError(mode)
    with server("ab_" + mode, mode, 68) as (d, m, ask, save, now):
        for task, prompt in workloads:
            row = ask(prompt, 160)
            row["task"] = task
            d["rows"].append(row)
            save()
            print(
                mode,
                task,
                row["n"],
                round(1000 * (row["n"] - 1) / row["ms"], 2),
                flush=True,
            )
