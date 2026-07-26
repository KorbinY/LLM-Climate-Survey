# Climate LLM Survey

This project repeatedly asks climate knowledge questions to language models and
records each answer, self-reported confidence level, and response length.

## Project structure

```text
run.py           Command-line entry point and survey workflow
constants.py     Schemas, confidence levels, and provider choices
llm_utils.py     LLM provider clients
utils.py         Dataset, path, resume, and CSV utilities
text_utils.py    Response parsing and validation
prompts.py       Prompt text
data/            Question datasets
tests/           Unit tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python run.py --model gpt-4o
```

To use a local or another OpenAI-compatible endpoint:

```bash
python run.py \
  --model Qwen/Qwen3-8B \
  --provider local \
  --base-url http://localhost:8100/v1
```

## Parameters

### Model configuration

- `--model`, `-m`: Model name. The default is `gpt-4o`.
- `--provider`: Model provider. Available values are `auto`, `openai`,
  `anthropic`, `gemini`, `deepseek`, `baichuan`, and `local`. The default is
  `auto`.
- `--base-url`: Custom OpenAI-compatible API endpoint.
- `--api-key`: API key passed directly to the client. If omitted, the
  corresponding SDK uses its environment configuration.
- `--temperature`, `-t`: Sampling temperature. The default is `1.0`.
- `--max-tokens`: Maximum number of generated tokens per response. The default
  is `4096`.

### Questions and rounds

- `--input`, `-f`: Question CSV file. The default is
  `data/question_set_main.csv`.
- `--rounds`, `-r`: Number of complete repetitions of the question set. The
  default is `10`. The default dataset contains 30 questions, producing 300
  output rows.

The question CSV must contain these columns:

```text
ID, Question, Answer, Broader Question Area, Specific Question Area,
Source, URL, Answer Format, Evaluation Method
```

`Answer` contains the reference answer. The program records model responses but
does not automatically score them against the reference answers.

### Execution and output

- `--outdir`, `-o`: Output directory. The default is `output`.
- `--identifier`, `-i`: Run identifier. Reusing an identifier processes only
  incomplete records or records whose responses could not be parsed.
- `--max-attempts`: Maximum number of API attempts per record. The default is
  `5`.
- `--retry-delay`: Base retry delay in seconds. The default is `3.0`.
- `--report-interval`: Number of processed records between progress messages.
  The default is `17`.
- `--verbose`: Show API exception details.
- `--mock`: Test the pipeline and output format without calling a real model.

## Output files

Each run creates two CSV files:

```text
<outdir>/Climate_<model>_<identifier>.csv
<outdir>/history/Climate_<model>_<identifier>.csv
```

The first file is the final survey dataset. It contains the raw model response,
parsed answer and confidence level, response lengths, round number, and
completion status. The second file additionally preserves failed responses and
retry history.

Results are saved after every question. An interrupted run can continue by
reusing the same `--identifier`.
