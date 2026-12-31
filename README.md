# social-post-emotion-triage

Tagging social posts with the emotion behind them, so a social-listening dashboard does not
read every post literally. Four tags: **anger, joy, optimism, sadness**.

The question this repo answers: if you have no labelled training data, can a small open LLM
running on a laptop CPU replace a keyword-rule tagger, and how close does it get to a
supervised model? Measured, not asserted.

## The problem

A social-listening table built from keyword counting is cheap but blunt. "Great, my flight got
cancelled" scores as positive. Counting cue words is what I did in an earlier project on 24,573
social posts, and it is the obvious first version for anyone working in pandas.

So: build the same tagger three ways, score all three on the same held-out posts, and report
where each one breaks.

## Data

[`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), the `emotion`
subset: real tweets, human-labelled with one of four emotions. Public, no key, downloaded by
`python -m data.prepare_data`.

| split | posts |
|---|---|
| train | 3,257 |
| validation (used for every number below) | 374 |
| test (untouched) | 1,421 |

Class mix in the validation split: anger 160, joy 97, sadness 89, optimism 28. Optimism is the
hard, rare class and it shows in every result.

## The three systems

1. **`src/rules_baseline.py` — keyword rules.** Count cue words per emotion, take the highest,
   fall back to `joy`. This is the "before": ~30 lines, no model, no training data.
2. **`src/tfidf_baseline.py` — supervised reference.** TF-IDF (word 1-2 grams + character 3-5
   grams) and logistic regression, trained on all 3,257 labelled posts. This is the
   "what labels buy you" line.
3. **`src/llm_tagger.py` — local LLM, zero training data.** Qwen2.5-1.5B-Instruct, 4-bit GGUF,
   CPU only, no API key. The prompt is a codebook (one definition per emotion) plus eight
   labelled examples, and the model must reply with a single tag.

## Results (374 held-out posts, macro-F1)

| system | accuracy | macro-F1 | anger | joy | optimism | sadness |
|---|---|---|---|---|---|---|
| keyword rules | 0.414 | 0.345 | 0.368 | 0.465 | 0.083 | 0.464 |
| TF-IDF + logistic regression (3,257 labels) | 0.658 | 0.595 | 0.758 | 0.634 | 0.382 | 0.606 |
| local LLM, no labels | **0.684** | **0.619** | 0.822 | 0.561 | 0.375 | 0.717 |

Bootstrap 95% intervals on the macro-F1 difference (2,000 resamples of the 374 posts):

- LLM minus keyword rules: **+0.274, CI [0.201, 0.342]** — a real improvement.
- LLM minus TF-IDF: +0.024, CI [-0.037, 0.086] — **a tie, not a win.** On 374 posts that gap is
  inside the noise, and TF-IDF is far cheaper per post.

So the honest headline: with **no training data at all**, the local LLM matches a supervised
model and beats the keyword rules by 27 macro-F1 points. It does not beat the supervised model.

## What I changed, and how I knew it worked

The first LLM version was a one-line prompt ("classify the emotion as anger, joy, optimism or
sadness"). It scored **0.512 macro-F1** on the first 120 validation posts. The codebook prompt
plus eight examples scored **0.568** on the same 120 posts. What changed:

- **Definitions instead of labels.** Optimism was being used for anything vaguely positive;
  defining it as "hope or anticipation about the future" cut that.
- **Eight in-prompt examples, two per class**, so the model sees what a `sadness` post looks
  like rather than guessing from the word.
- **One-word output.** Free-text answers made parsing unreliable.

Every change was judged on the same 120 posts, and the final prompt was then run once on all
374.

## What did not work

- **Sarcasm detection was the first task and it failed.** On `tweet_eval/irony`, the same 1.5B
  model scored 0.313-0.375 macro-F1 against 0.61-0.72 for TF-IDF: it labelled almost every post
  ironic, including "my grandmother passed away". Sarcasm needs world knowledge this model size
  does not have. Emotion with a codebook is a task it can actually do.
- **Optimism is still broken.** F1 0.375, barely better than TF-IDF's 0.382, and the LLM sends
  39 joy posts to optimism. The class has 28 validation examples; there is not enough signal.
- **A prompt with more examples (12 instead of 8) did not help** and doubled prompt cost.
- **The 0.5B version of the same model was unusable**: it ignored the output instruction
  entirely. 1.5B is the smallest size that follows the format.

## Cost and speed

Zero API cost. The GGUF model is 1.1 GB, runs on CPU, and took **0.85 s per post on a single
core** (374 posts in about 5 minutes). The rules baseline is ~2,000 posts/second and TF-IDF is
instant after training. If this were a production pipeline over millions of posts, the LLM would
run only on the posts the cheap model is unsure about.

## Run it

```bash
python -m data.prepare_data                     # downloads the three parquet splits
pip install -r requirements.txt                 # llama-cpp-python needs no key
# download the model into models/ (about 1.1 GB):
# https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

python -m src.llm_tagger --input data/validation.parquet --out results/llm_val.jsonl
python -m src.evaluate --split data/validation.parquet --pred llm=results/llm_val.jsonl
```

Any OpenAI-compatible endpoint works instead of the local file, e.g. Ollama:

```bash
python -m src.llm_tagger --backend openai --base-url http://localhost:11434/v1 \
    --model qwen2.5:1.5b-instruct --input data/validation.parquet --out results/llm_val.jsonl
```

`--limit 100` gives a quick end-to-end run in about a minute and a half.

## What I would do next

1. **Distill the LLM into the cheap model.** Use the LLM to tag 20,000 unlabelled posts, train
   TF-IDF on those labels, and compare with the 3,257 human labels. If it holds up, the pipeline
   is fast and free at serving time.
2. **Add a `neutral` class.** Many real posts express nothing, and forcing a tag is the biggest
   source of joy/optimism confusion.
3. **Run it on my own 24,573-post dataset** from
   [social-content-reactions-analysis](https://github.com/funnnkey/social-content-reactions-analysis)
   and compare the emotion mix with the keyword counts there.
4. **Try a 7B model** to see whether the optimism class is a model-size problem or a data
   problem.

## Files

```
data/prepare_data.py     download the dataset
src/rules_baseline.py    keyword-rule baseline
src/tfidf_baseline.py    supervised reference model
src/llm_tagger.py        local LLM tagger (llama.cpp or any OpenAI-compatible endpoint)
src/evaluate.py          accuracy, macro-F1, per-class report, confusion matrix
results/metrics.json     the numbers in the table above
results/llm_val.jsonl    every LLM prediction on the 374 validation posts
```

Dataset: Barbieri et al., *TweetEval* (2020), CardiffNLP. Code: MIT.
