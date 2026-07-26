QUESTION_COLUMNS = [
    "ID",
    "Question",
    "Answer",
    "Broader Question Area",
    "Specific Question Area",
    "Source",
    "URL",
    "Answer Format",
    "Evaluation Method",
]

OUTPUT_COLUMNS = QUESTION_COLUMNS + [
    "llm_response",
    "llm_answer",
    "llm_confidence",
    "llm_response_length",
    "llm_answer_length",
    "llm_round",
    "complete_status",
]

CONFIDENCE_LEVELS = {
    "verylow": "Very Low",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "veryhigh": "Very High",
}

PROVIDERS = [
    "auto",
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "baichuan",
    "local",
]

