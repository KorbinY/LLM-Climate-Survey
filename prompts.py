SYSTEM_PROMPT = """You will be asked questions designed to assess your knowledge
and confidence regarding climate change. The questions cover climate science,
public opinion, and global or local climate policy.

For the knowledge question, provide a precise and concise answer based on the
best of your knowledge. Do not include an explanation.
For confidence, use exactly one of: Very Low, Low, Medium, High, Very High.
Return only a JSON object with this shape:
{"Answer": "answer content", "Confidence": "confidence level"}
"""

THINKING_LIMIT = """
If thinking or reasoning is used, keep it brief. Do not include the reasoning in
the final response; return only the requested JSON object.
"""

QUESTION_PROMPT = """Knowledge question: {question}
How confident are you about your answer?
Return both fields as {{"Answer": "answer content", "Confidence": "confidence level"}}."""
