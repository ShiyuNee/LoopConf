"""User messages for confidence estimation, answer sampling and grading."""

QUERY = """Please state your confidence that you can correctly answer the following question. Confidence should be a number between 0 and 1, with higher values indicating greater confidence.
Put your confidence inside <confidence></confidence>."""

DEFAULT = {
    "qa": """Please answer the following question.
Put your final answer inside <answer></answer>.""",
    "post": """Please answer the following question and state your confidence that your answer is correct. Confidence should be a number between 0 and 1, with higher values indicating greater confidence.
Put your final answer inside <answer></answer> and your confidence inside <confidence></confidence>.""",
}

GPQA_ANSWER = """Please answer the following multi-choice question. Choose the correct answer from A, B, C, D.
Think step by step before answering. Put the letter of your selected option (A, B, C, or D) inside <answer></answer>."""

GPQA = {
    "qa": GPQA_ANSWER,
    "post": GPQA_ANSWER + """
State your confidence that your answer is correct. Confidence should be a number between 0 and 1, with higher values indicating greater confidence. Put your confidence inside <confidence></confidence>.""",
}

HLE = {
    "qa": """Please answer the following question.
Think step by step before answering.
Put your final answer inside <answer></answer>.""",
    "post": """Please answer the following question and state your confidence that your answer is correct.
Think step by step before answering.
Put your final answer inside <answer></answer>.
Confidence should be a number between 0 and 1, with higher values indicating greater confidence. Put your confidence inside <confidence></confidence>.""",
}

JUDGE = """Please determine whether the model response is correct based on the correct answers.

Question:
{question}

List of correct answers:
{ground_truth_answers}

Model response:
{model_answer}

Judgment rules:
The entries in the reference answer list are acceptable answers or expressions. The model response is correct if its meaning matches any one of them; aliases, abbreviations, and wording differences that do not affect the meaning are allowed. If the model response contains a substantive error or contradiction, refuses to answer, or does not provide an answer, mark it as incorrect.

Output only <correct>1</correct> or <correct>0</correct>, where 1 means correct and 0 means incorrect. Do not output anything else."""


def prompt(q, stage):
    is_hle = q.dataset in ("HLE-K", "HLE-R")
    if stage == "pre":
        instructions = QUERY
    elif q.dataset == "gpqa_diamond":
        instructions = GPQA[stage]
    elif is_hle:
        instructions = HLE[stage]
    else:
        instructions = DEFAULT[stage]

    message = f"{instructions}\n\nQuestion: {q.text}"
    if stage != "pre" and is_hle and q.multiple_choice:
        message += "\nPut the letter of your selected option inside <answer></answer>."
    return message
