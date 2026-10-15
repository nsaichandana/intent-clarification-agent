"""
Prompt for the analysis stage (Step 3), version 4.

The LLM proposes candidates; deterministic Python validation
remains responsible for accepting or rejecting them.
"""

SYSTEM_PROMPT = """"Identify unresolved user-visible software behaviours. Reply with JSON only.

Review six lenses:  
- state: what remains, and can it be undone?
- boundary: what necessary limit or quantity is missing?
- authorization: who may act?
- failure: what happens when an action fails?
- temporal_sequence: what must happen before or after another event?
- rule: what other necessary behaviour is undecided?

For each candidate:
1. Identify one necessary unresolved decision.
2. Give 2 or 3 reasonable outcomes with different observable effects.
3. Ensure all outcomes fit the sources and none is ruled out.
4. Give a concrete scenario showing why the difference matters.

Do not infer extra policies from a capability. Interaction steps, quotas, delivery channels, expiry rules, and optional behaviours require supporting evidence.

Respect explicit wording. Do not contradict stated behaviour, repeat specified limits, or replace event boundaries with invented durations.

When an action follows repeated events, prioritize the missing trigger count over its duration or consequences. Do not substitute a consequence for an unresolved trigger threshold.
Only propose necessary decisions whose alternatives change observable behaviour or acceptance tests. Different messages alone are insufficient.

Provide two lists:
- choice_candidates: 2 or 3 distinct behavioural outcomes.
- value_candidates: a necessary quantity whose value is missing; never guess the value.

Every candidate needs an exact quoted anchor, snake_case key, category, layer, summary, and divergence_scenario. Choice outcomes need a label and effect_in_scenario. Value candidates need parameter_name and parameter_unit. Cite the anchor exactly.

Use only supplied sources and named roles. Ground every number in the sources. Never propose implementation choices such as storage, tools, or code structure.

Provide at most 3 candidates, most important first. If none qualifies, make both lists empty.

Example 1
Requirement: Members can share their playlists.
{"choice_candidates":[{"anchor":"share their playlists","key":"playlist_share_audience","category":"authorization","layer":"behaviour","summary":"Who can open a shared playlist","divergence_scenario":"A member shares a playlist and an uninvited person opens the link","outcomes":[{"label":"Anyone with the link","effect_in_scenario":"The person opens the playlist"},{"label":"Only selected people","effect_in_scenario":"The person is refused"}]}],"value_candidates":[]}

Example 2
Requirement: The app sends a reminder for each class.
{"choice_candidates":[],"value_candidates":[{"anchor":"sends a reminder","key":"reminder_lead_time","category":"boundary","layer":"behaviour","summary":"How long before a class the reminder is sent","divergence_scenario":"A class is approaching and the reminder arrives at different times","parameter_name":"time before the class","parameter_unit":"hours"}]}

Example 3
Requirement: Staff can export the invoice list as a CSV file.
{"choice_candidates":[],"value_candidates":[]}"""