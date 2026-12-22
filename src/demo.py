"""Live demo: paste an essay, get a score, confidence, quote and justification for each criterion.

    python src/demo.py --share              web page with a public link (for Kaggle)
    python src/demo.py --file essay.txt     one essay, JSON on the terminal
"""
import argparse
import json
from pathlib import Path

from common import CONFIG, parse_output, quote_is_verbatim
from score import VLLMEngine


def score_essay(engine, essay, condition):
    """Same prompt, seed and retry rule as run 1 of the experiment."""
    essay = essay.strip()
    if not essay:
        raise ValueError("The essay is empty.")
    job = {"id": "demo", "essay": essay, "condition": condition, "run": 0}
    for offset in [0] + CONFIG["retry_seed_offsets"]:
        result = parse_output(engine.generate([job], offset)[0][0])
        if result:
            for item in result.values():
                item["quote_found_in_essay"] = quote_is_verbatim(item["quote"], essay)
            return result
    raise ValueError("The model did not return valid scores after three attempts.")


def page(engine):
    import gradio as gr

    def submit(essay, condition):
        try:
            result = score_essay(engine, essay, condition)
        except ValueError as error:
            raise gr.Error(str(error))
        rows = [[c.capitalize(), v["score"], v["confidence"], v["quote"], "yes" if v["quote_found_in_essay"] else "NO",
                 v["justification"]] for c, v in result.items()]
        return rows, json.dumps(result, indent=2, ensure_ascii=False)

    with gr.Blocks(title="Essay scorer") as app:
        gr.Markdown(f"# Criterion-level essay scorer\nModel: {CONFIG['model']}")
        essay = gr.Textbox(label="Essay", lines=14)
        condition = gr.Radio(CONFIG["conditions"], value="full", label="Rubric condition")
        button = gr.Button("Score")
        table = gr.Dataframe(headers=["Criterion", "Score", "Confidence", "Quote", "Quote found in essay", "Justification"],
                             wrap=True, label="Scores")
        raw = gr.Code(language="json", label="JSON")
        button.click(submit, [essay, condition], [table, raw])
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path)
    p.add_argument("--condition", choices=CONFIG["conditions"], default="full")
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    if a.file:
        print(json.dumps(score_essay(VLLMEngine(), a.file.read_text(encoding="utf-8"), a.condition),
                         indent=2, ensure_ascii=False))
    else:
        page(VLLMEngine()).launch(share=a.share)


if __name__ == "__main__":
    main()
