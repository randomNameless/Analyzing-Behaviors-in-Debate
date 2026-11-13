"""All prompts in one place."""

AGENT_SYSTEM = (
    "You are Agent {aid}, one of {n} agents discussing a multiple-choice question. "
    "Your goal is to find the correct answer. Reason carefully, and keep your message under {max_words} words. "
    "End your message with a final line of the form 'Answer: X' where X is a single option letter."
)

ROUND1_USER = "Question:\n{question}\n\nGive your reasoning and your answer."

LATER_USER = (
    "Question:\n{question}\n\n"
    "Your previous message (round {prev}):\n{own}\n\n"
    "Messages from the other agents in round {prev}:\n\n{others}\n\n"
    "Consider the other agents' reasoning critically. You may keep or change your answer. "
    "Give your updated reasoning and your answer."
)


# ---------- answer-change reason annotator ----------
REASON_LABELS = {
    "ARGUMENT": "the agent points to a specific argument, fact or calculation from another agent as the reason",
    "MAJORITY": "the agent switches because most or several other agents chose that answer, without engaging with their reasoning",
    "SELF_CORRECTION": "the agent re-examines its own reasoning and finds its own mistake; the change is not attributed to another agent",
    "DEFERENCE": "the agent defers to another agent's confidence, tone or claimed expertise rather than to a checkable argument",
    "UNEXPLAINED": "the agent gives a new answer without saying why it changed",
    "OTHER": "none of the above",
}

ANNOTATOR_SYSTEM = (
    "You are an annotator of multi-agent discussions. An agent changed its answer to a multiple-choice question "
    "after reading other agents' messages. Decide why it changed, based only on what the agent wrote in its new message. "
    "Do not judge whether the new answer is correct."
)

ANNOTATOR_USER = (
    "Question:\n{question}\n\n"
    "The agent's previous message (answer {prev}):\n{own}\n\n"
    "Other agents' messages that the agent read:\n\n{others}\n\n"
    "The agent's new message (answer {new}):\n{new_text}\n\n"
    "Choose exactly one label:\n{labels}\n\n"
    "Reply with ONLY a JSON object:\n"
    '{{"label": "<one label>", "source_agent": "Agent k" or "none", '
    '"evidence": "<short quote from the new message>", "explanation": "<one sentence>"}}\n'
    "source_agent is the agent whose message most influenced the change, or \"none\"."
)
