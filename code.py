# lcel_no_json_example.py

from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import RunnableLambda

from langchain_groq import ChatGroq

import os 
from dotenv import load_dotenv
load_dotenv()


import re

 

# 1) Decomposer: ask LLM to return numbered sub-questions like:

# "1. ...\n2. ...\n3. ..."

decompose_prompt = PromptTemplate.from_template(

    "Split the question into up to 3 concise sub-questions. "

    "Return them as a numbered list (1., 2., 3.), nothing else.\n\nQuestion:\n{question}"

)

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.0,max_tokens=500)

decomposer = decompose_prompt | model

 

def parse_numbered_subquestions(base_msg):

    text = getattr(base_msg, "content", str(base_msg)).strip()

    # find lines starting with "1." or "1)"

    lines = re.split(r"\r?\n", text)

    subqs = []

    for line in lines:

        m = re.match(r"\s*\d+\s*[.)]\s*(.*\S.*)$", line)

        if m:

            subqs.append(m.group(1).strip())

    # fallback: if nothing matched, treat whole text as one subquestion

    if not subqs and text:

        subqs = [text]

    return subqs

 

parse_subq_runnable = RunnableLambda(parse_numbered_subquestions)

 

# 2) Answer each sub-question returning plain text with label lines:

# "Answer: <one-line answer>\nSteps:\n- step1\n- step2"

answer_prompt = PromptTemplate.from_template(

    "You are a concise assistant. For the sub-question below, produce:\n"

    "Answer: <one-line answer>\nSteps:\n- <step1>\n- <step2>\nKeep it short.\n\nSub-question: {subq}"

)

answer_chain = answer_prompt | model

 

def run_answers(subquestions):

    # call in batch: prepare inputs

    inputs = [{"subq": q} for q in subquestions]

    outputs = answer_chain.batch(inputs)  # returns list of BaseMessage-like

    parsed = []

    for out in outputs:

        text = getattr(out, "content", str(out)).strip()

        # extract Answer line and Steps bullet lines

        answer_line = None

        steps = []

        for line in text.splitlines():

            if line.lower().startswith("answer:"):

                answer_line = line.split(":", 1)[1].strip()

            elif re.match(r"\s*[-•]\s+", line):

                steps.append(re.sub(r"^\s*[-•]\s+", "", line).strip())

        # fallback: if nothing parsed, keep raw text

        parsed.append({"answer": answer_line or text, "steps": steps or ["(no steps parsed)"], "raw": text})

    return parsed

 

run_answers_runnable = RunnableLambda(run_answers)

 

# 3) Combiner: synthesize final short answer from the list of plain sub-answers

combine_prompt = PromptTemplate.from_template(

    "Synthesize a single concise final answer from these numbered sub-answer blocks.\n\n"

    "Input (each item is like 'Answer: ...' and 'Steps: - ...'):\n{subanswers_text}\n\n"

    "Return exactly three lines:\n1) Final Answer: <one line>\n2) Key points: - <p1>; - <p2>\n3) Confidence: <low/medium/high>"

)

# helper to format subanswers into a plaintext block

def format_subanswers_block(ans_list):

    blocks = []

    for i, a in enumerate(ans_list, start=1):

        blocks.append(f"{i}. Answer: {a['answer']}")

        blocks.append("   Steps:")

        for s in a["steps"]:

            blocks.append(f"   - {s}")

    return "\n".join(blocks)

 

format_runnable = RunnableLambda(lambda answers: {"subanswers_text": format_subanswers_block(answers)})

combiner = format_runnable | combine_prompt | model

 

# Pipeline composition

pipeline = decomposer | parse_subq_runnable | run_answers_runnable | combiner

 

def run_question_with_details(question):
    """Execute the pipeline and return all intermediate results."""
    print(f"\n{'='*80}")
    print(f"QUESTION: {question}")
    print(f"{'='*80}\n")
    
    # Step 1: Decomposition
    decomposed = decomposer.invoke({"question": question})
    subquestions = parse_numbered_subquestions(decomposed)
    
    print("DECOMPOSED SUB-QUESTIONS:")
    for i, sq in enumerate(subquestions, 1):
        print(f"{i}. {sq}")
    print()
    
    # Step 2: Answer sub-questions
    subanswers = run_answers(subquestions)
    
    print("SUB-ANSWERS:")
    for i, sa in enumerate(subanswers, 1):
        print(f"\n{i}. Answer: {sa['answer']}")
        print("   Steps:")
        for step in sa['steps']:
            print(f"   - {step}")
    print()
    
    # Step 3: Final synthesis
    final = combiner.invoke(subanswers)
    final_text = getattr(final, "content", str(final))
    
    print("FINAL SYNTHESIS (3 lines):")
    print(final_text)
    print()
    
    return {
        "question": question,
        "subquestions": subquestions,
        "subanswers": subanswers,
        "final": final_text
    }


if __name__ == "__main__":
    # Question 1
    q1 = "How can I reduce latency in a web app that serves ML predictions?"
    result1 = run_question_with_details(q1)
    
    # Question 2
    q2 = "What are the best practices for securing a REST API?"
    result2 = run_question_with_details(q2)