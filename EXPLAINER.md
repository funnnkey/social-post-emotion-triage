# The one-page version

**What it does.** Tags a social post with the emotion behind it: anger, joy, optimism or
sadness. Built for a social-listening table, where counting keywords reads sarcasm and
complaints as positive.

**The data.** `tweet_eval/emotion`, 3,257 training posts, 374 held-out validation posts, 1,421
untouched test posts. Public dataset, no API key.

**The baseline.** A keyword rule set: count cue words per emotion, take the winner. That is the
version I would have written a year ago in pandas, and it is what my earlier social-post project
did. On the 374 held-out posts it scores **0.345 macro-F1**. It almost never finds optimism
(F1 0.083).

**The improvement.** A 1.5B open model (Qwen2.5-1.5B-Instruct, 4-bit, CPU, no key, zero cost)
with a codebook prompt: one plain-English definition per emotion, eight labelled examples in the
prompt, one-word output. It scores **0.619 macro-F1**, accuracy 0.684.

**The number to quote.** 0.345 to 0.619, **+27 macro-F1 points over the keyword rules**, with no
labelled training data. For comparison, a TF-IDF + logistic-regression model trained on all
3,257 labels scores 0.595. The LLM matches it (the +2.4 point gap is inside the noise on 374
posts). It does not beat it.

**How I knew it worked.** Same 374 posts for all three systems, macro-F1 rather than accuracy
because optimism is rare, a bootstrap 95% interval on each difference (+0.201 to +0.342 against
the rules), a per-class breakdown, and a confusion matrix. The improvement is not a vibe; it is a
measured interval that does not cross zero.

**What did not work.** Sarcasm detection was my first task and the same model failed it badly
(0.31-0.37 macro-F1 versus 0.61-0.72 for TF-IDF, because it labelled nearly everything ironic).
Optimism is still weak (0.375) and the model confuses it with joy. A 0.5B model could not follow
the output format at all.

---

## Three questions an interviewer will ask

**1. "Isn't a fine-tuned model better than prompting?"**
Yes, if you have labels and compute. On this data a fine-tuned transformer would likely beat both
systems. The point of the project was the constraint: no labels, no GPU, no API budget, and a
result in five minutes on a laptop. The honest next step is distillation: use the LLM to label
20,000 unlabelled posts and train the cheap model on those, then compare with human labels. That
is listed as step one in the README.

**2. "Your LLM only ties the TF-IDF model. Why is that an improvement?"**
Because the TF-IDF model needed 3,257 hand-labelled posts and the LLM needed zero. For a new
client or a new taxonomy, that is the difference between shipping this week and waiting on an
annotation budget. And against the baseline it actually replaces, the keyword rules, the gain is
27 points and statistically solid. I would not claim it beats supervised training; the README
says so explicitly.

**3. "374 evaluation posts is small. How much do you trust the numbers?"**
Enough to trust the +27 point gap, not enough to trust the 2.4 point lead over TF-IDF. That is
why I bootstrapped the differences: the rules comparison interval is [0.201, 0.342], the TF-IDF
interval is [-0.037, 0.086] and crosses zero. The right next move is the full 1,421-post test
split plus a second dataset, which is a few hours of CPU time, not a redesign.
