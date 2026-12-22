
# rcg-iot-rag-defense

## Note on row_id in the demo outputs

In `results/pipeline_demo*/pipeline_demo_examples.json`, `row_id` is copied from the predictions CSV. For Edge-IIoTset it comes from `row_in_sample`. For CICIoT2023 it comes from `row_in_deduped_sample`, so it points into the deduplicated sample, not the raw test set.

## Manual LLM mode

Run `python src/llm/run_demo.py <dataset>`, paste each `example_N_<name>_prompt.txt` into the LLM, and save the reply as `example_N_<name>_report.txt` in the same folder. `example_N_<name>_generated_report.txt` is rewritten on every run and is not committed.

Record for the committed reports: AI used = ChatGPT Classic, date = 21 December 2026. Prompts are the committed `_prompt.txt` files, pasted unchanged.