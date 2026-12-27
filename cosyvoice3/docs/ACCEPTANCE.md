# Acceptance criteria

Written on 2026-12-24, before any quality or engine speed result existed. Limits are not to be relaxed to make a run pass;
if one turns out to be ill-posed, the change and the reason are recorded at the bottom.

## 1. Numerical equivalence (stages that are deterministic given their input)

Reference: unmodified upstream modules executed **in the same process and library versions**, TF32 disabled, so that library
noise cannot mask an arithmetic mistake. Agreement with tensors dumped from the stock environment is reported as well, next
to upstream's own reproducibility across library versions.

| Stage | Limit |
| --- | --- |
| Vocoder, single and padded batch | SNR >= 60 dB against upstream |
| Flow decoder, single and packed batch | relative L2 error of the mel <= 2e-3, and below upstream's own fp16 mode |
| Text normalisation, splitting, tokenisation | identical on the whole text corpus |
| Prompt features (speech tokens, speaker embedding, mel) | tokens identical; embedding cosine >= 0.99999; mel max error <= 1e-3 |

## 2. Language model

* Teacher-forced KL(upstream fp32 || engine) must not exceed KL(upstream fp32 || upstream bf16). bf16 is what upstream
  itself ships for its vLLM path, so the engine may not be further from the reference than upstream's own fast path. The
  weight format (8 or 10 bit) is chosen by this test, not by speed.
* The on-GPU sampler follows upstream's repetition-aware sampling law: exact enumeration of the law, plus a goodness-of-fit
  test on tokens drawn by the real kernel (p > 0.001).
* A request's tokens do not depend on what else is in the batch (bitwise).

## 3. Speech quality (end to end, sampled audio)

Paired design: same texts and voices through upstream and engine; several voices, Chinese and English, short to long. 95 %
bootstrap confidence intervals over utterances. The engine is non-inferior if every interval stays inside:

| Metric | Margin (engine - upstream) |
| --- | --- |
| Character/word error rate from an independent recogniser | <= +0.5 percentage points |
| Speaker similarity to the prompt (cosine, model not used by CosyVoice) | >= -0.01 |
| Predicted MOS | >= -0.05 |
| Duration ratio | within 0.97 .. 1.03 |

## 4. Speed

Measured on an otherwise idle RTX 4090 after warm-up, wall clock at the API boundary, with distributions rather than single
numbers. Compared with (a) upstream default, (b) upstream's fastest supported configuration (vLLM + TensorRT). Target: >=
20x on latency (one request at a time) and on throughput. Each cell is reported whether or not it passes. Caching is
reported separately: results with a cold voice prompt are always shown.

## 5. Robustness

* Bounded GPU memory: runs inside a hard cap of 10 GB (the engine shares a 24 GB card with other models).
* Overload returns 503 quickly and recovers; cancelled or timed-out requests release their resources.
* Malformed audio, empty/huge/odd text, runaway generation: clean 4xx or bounded output, the service stays up.
* Soak under mixed load: no errors, no memory growth, no latency drift.

## 6. Compatibility

The engine was made for an application that used upstream's model server behind an HTTP service of its own.

* Contract tests against that service's routes, status codes, headers, formats, caching and authentication.
* The application's own client code gets valid audio from the engine without modification.
* None of its traffic is switched as part of this work.

## Changes to this document

* 2026-12-25, section 1, prompt mel. "Mel max error <= 1e-3" against upstream is ill-posed: upstream evaluates the STFT in
  fp32, and in near-silent bands its own rounding error reaches 1.8e-3 (measured against the same formula in fp64), so even
  an exact implementation misses the limit. The engine now computes this stage in fp64. New limits: error against the exact
  formula <= 5e-6 (fp32 storage), and difference from upstream no larger than upstream's own error. Speech tokens and
  speaker embedding keep their limits; their fp32 reference is onnxruntime on the CPU (its CUDA convolutions use TF32), for
  the speaker model without graph optimisation (equal to the pinned 1.18 release; later optimisers change its pooling).
* 2026-12-24 21:18 UTC, section 3, before the engine's speech was scored for the first time. The limits decide for three
  groups of jobs: all, Chinese, English. The smaller groups in the report (mode, language and length; 20 to 240 jobs) are
  too small for intervals of this width; they are shown to reveal large differences, not to pass or fail. "Predicted MOS"
  means each of the three predictors (DNSMOS P.835, DNSMOS P.808, UTMOS22). Upstream's speech has one round per job at
  first. If an interval is too wide to decide, more rounds are made for both systems, not only for one, and all rounds
  count.
* 2026-12-24 22:17 UTC, section 3, after the first scoring. The engine's speech is made again, because the two systems had
  not been given the same recordings: `benchmarks/service.py` sent 16-bit copies, upstream read the original 32-bit files.
  Some of the recordings are so quiet that the copy is a worse prompt: of those below -55 dBFS it changes 16 to 20 % of the
  speech tokens. The first result (four rounds of the engine against one of upstream, 95 % intervals) was

  | | all | Chinese | English |
  | --- | --- | --- | --- |
  | error rate, percentage points | -0.01 [-0.30, +0.26] | -0.31 [-0.76, +0.07] | **+0.42 [+0.08, +0.78]** |
  | speaker similarity | -0.002 [-0.005, +0.002] | +0.003 [-0.003, +0.010] | **-0.006 [-0.011, -0.002]** |

  so the limits were missed for English. The client now sends the files unchanged.

  The same scoring showed that about 1 % of the segments fail in both systems, because the model does not find an end or
  makes no speech at all, and that they cause a tenth of all errors. The engine has since been changed to make such segments
  again (`COSYVOICE_ATTEMPTS`, default 3), which upstream does not do. Therefore two variants are scored: with one attempt,
  which shows the effect of the optimisation alone, and with the default. Each has to meet the limits. Upstream gets a
  second round.
* 2026-12-24 23:20 UTC, an experiment that section 3 did not ask for. In both runs of the engine there were more mute
  English clips than in upstream's one round (10 and 14 of 1164 against 0 of 291), but only in recordings below -52 dBFS and
  only 21 texts, so few that chance could not be excluded. Therefore each of these texts was made 192 times more by both
  systems, with upstream's own fp32 language model and input assembly on one side and the same decoder for both: 345 of 4032
  clips of upstream were mute and 349 of the engine; 448 and 476 had no end. A control on the three worst texts, with
  upstream's sampling function itself instead of a vectorised copy: 146 and 161 of 576 mute, 207 and 229 without an end. All
  differences are within one and a half standard errors. The failures are a property of the model.
* 2026-12-25 00:01 UTC, section 3, after error rates and similarities had been scored for two rounds of upstream and four of
  each variant. The default variant meets these limits in all three groups. The variant with one attempt meets them for all
  and for Chinese; for English the interval of the error rate is too wide to decide (+0.30 [-0.24, +0.88]). Upstream's
  second round against its own first one would miss the limits for English as well (+0.84 [+0.08, +1.73]). So there will be
  more rounds of the English jobs: upstream gets four more (six in total), both variants of the engine four more (eight in
  total). This number is final: the result with these rounds counts, whatever it is.
* 2026-12-25 02:26 UTC, section 3, the final result: `results/quality_default.txt` and `results/quality_one_attempt.txt`.
  Upstream has 2928 clips, each variant of the engine 4372; the predictors of naturalness heard four of upstream's six
  rounds of the English jobs.
  - Default variant: all 18 intervals (six measures, three groups) are within the limits.
  - One attempt: 17 of 18. **For the error rate in English, non-inferiority is not established: +0.25 [-0.10, +0.61].** The
    difference stems from the few clips in which more than half of the text is wrong: 40 of 2968, against 26 of 2226 of
    upstream (1.35 and 1.17 %). They contribute +0.30 [-0.00, +0.64] points, all other clips -0.05 [-0.21, +0.11]. How often
    both systems fail in this way was measured directly in the experiment above, on 4032 clips each, without a significant
    difference. With the default, 11 of 2968 clips are left.
* 2026-12-25, section 5, soak. The first long run failed by its own rule: 5 of 8624 clips contained no audible speech. They
  were segments that failed in the model three times in a row, which `/metrics` counts. Such clips are allowed since then,
  but not more of them than the engine itself reports as failed.
* 2026-12-25, after the evaluation of section 3. When several engines and other processes shared the card, engines died of
  "illegal memory access" (README, "One stream"). The engine was changed: one stream for everything and no parallel branch
  in a graph. Besides, Fourier transforms and convolutions whose size used to follow the recording or the text now have a
  few constant sizes, because the libraries keep a plan for every size forever; the last step of the vocoder is added up in
  another way, because its rounding used to vary from run to run; and the numbers of guesses are others. The speech was not
  made again, because it would be the same: the version that was evaluated and the final one yield identical features for
  500 recordings, and for 300 jobs of the evaluation with fixed seeds identical speech tokens and bit-identical mel
  spectrograms. The waveforms differ in 0.01 % of the samples, by one step of 16 bits.
* 2026-12-25 10:44 UTC, section 3, the evaluation is repeated. The entry of 23:20 UTC concluded from the number of failed
  clips that both systems fail equally often. That was too much to conclude: such counts would not show a difference below
  one or two percentage points. Another text of the evaluation, on which the model fails often, gave 1058 and 1093 mute
  clips of 4096 each, and 1850 and 1900 without an end. So the difference was measured in another way. Every one of 16,256
  sequences of speech tokens, half of them from each system, for 22 texts on which the model fails often, got its exact
  probability under both language models. Weighted with these, both sets estimate both failure rates, and most of the chance
  in the sampling cancels:

  | percentage points, all sequences together (see the last entry) | upstream | engine |
  | --- | --- | --- |
  | no end | 28.3 | +0.88 ± 0.15 |
  | mute | 17.3 | +0.55 ± 0.09 |

  So the engine did fail more often, by 3 % of the failures: 1.03 instead of 1.00 of a hundred segments. The cause was the
  rounding of the language model's weights to the nearest 10-bit integers. The same rounding in upstream's own fp32 model
  has the same effect (on one of the texts +1.14 and +0.86 points; engine +1.19 and +0.90). The weights are now rounded so
  that the errors compensate for each other (`training/rounding.py`), with the same format and speed. In the simulation with
  upstream's model that removed the difference (-0.09 ± 0.14 and +0.05 ± 0.06).

  This changes the predictions, so the speech of both variants is made again: the same jobs, the same number of rounds
  (four, and four more for English), against the same clips of upstream. The new result replaces the old one, whatever it
  is. The old one: 18 of 18 intervals within the limits by default; 17 of 18 with one attempt, the error rate in English
  being +0.25 [-0.10, +0.61]. The exact comparison above is repeated as well.
* 2026-12-25 11:44 UTC, section 3, the final result (with corrections in the next entry): `results/quality_default.txt` and
  `results/quality_one_attempt.txt`. **All 18 intervals of both variants are within the limits.** The one that was not
  established before, the error rate in English with one attempt, is -0.10 [-0.36, +0.17] now. The predictors of naturalness
  heard all clips this time. Five of the 722 texts also occur, with other voices, among the sentences from which the
  rounding was made; without them the result is the same.

  The exact comparison, with the same sequences of upstream and as many new ones of the engine:

  | percentage points, all sequences together (see the next entry) | upstream | engine, before | engine, now |
  | --- | --- | --- | --- |
  | no end | 28.3 | +0.88 ± 0.15 | +0.09 ± 0.11 |
  | mute | 17.3 | +0.55 ± 0.09 | -0.05 ± 0.06 |

  One small difference is left on purpose: fewer segments are shorter than the minimum length, 2 speech tokens per text
  token (-0.11 ± 0.04). Until then the engine forbids all 200 tokens that end the speech, as upstream does with vLLM;
  upstream's own loop forbids only one of them.
* 2026-12-25 13:35 UTC, sections 2 and 3, corrections after a review. The conclusions are the same, some numbers above are
  not.
  - **The engine's cross-lingual clips had been made from another text than upstream's.** Upstream got the text with the
    system prompt in front, and leaves such a text as it is. The client for the engine had left the prompt out, so the
    engine added it, but normalised the text first. The 412 clips of each variant were made again from upstream's text, and
    scored again. `results/` contains the new scores: all 18 intervals of both variants are within the limits, as before.
    The error rate in English with one attempt is -0.10 [-0.37, +0.16].
  - With one attempt, the new cross-lingual clips are longer than upstream's: ratio 1.035 [1.001, 1.066] for the 23 Chinese
    texts, 1.038 [1.015, 1.060] for the 40 English ones. Such small groups do not decide, but it could have been a defect.
    So every text was spoken 24 times more by the service, and 64 times more by both language models alone, upstream's in
    fp32. With everything counted the ratio is 0.994 ± 0.005 for Chinese and 1.000 ± 0.004 for English (± standard error),
    so it was chance (`results/cross_lingual_lengths.txt`).
  - The better error rate in English with one attempt, -0.10 instead of +0.25, is mostly chance as well, and not an effect
    of the new rounding. Both evaluations together give +0.07 [-0.20, +0.35].
  - **The failure rates above are those of all sequences together, and half of the sequences belong to one text.** Here
    every text has the same weight. The effect of the old rounding is smaller, but still there. The last two columns are a
    repetition by `benchmarks/failures.py`, with new sequences from both systems (`results/failures.txt`):

    | percentage points, mean of 22 texts | upstream | engine, before | engine, now | upstream again | engine, now, again |
    | --- | --- | --- | --- | --- | --- |
    | no end | 12.7 | +0.60 ± 0.17 | +0.24 ± 0.13 | 14.2 | -0.02 ± 0.12 |
    | mute | 9.3 | +0.24 ± 0.13 | -0.14 ± 0.10 | 9.3 | +0.01 ± 0.08 |

    Both measurements of the final weights together give +0.11 ± 0.09 and -0.05 ± 0.06.
  - Section 2: the divergence of the language model had only been measured for requests with a speech prompt, which all
    reference cases have. It is higher without one, but more than ten times lower than with bf16, which is the limit. The
    means of 48 sequences of each kind, from 8 random jobs of the evaluation:

    | KL divergence from fp32, 10⁻⁵ | engine | with the nearest integers | bf16 |
    | --- | --- | --- | --- |
    | with a speech prompt | 0.6 | 3.2 | 18 |
    | cross-lingual | 1.4 | 4.7 | 27 |
    | with an instruction | 1.8 | 4.4 | 33 |

    Six other jobs with an instruction gave 3.8 for the engine (bf16 was not measured for these). A new test covers both
    kinds of requests.

  The version that was evaluated and the final one give bit-identical waveforms for 300 jobs of the evaluation with fixed
  seeds.
* 2026-12-25, sections 5 and 6, for publication. The application for which the engine was made is described in general
  terms. No limit was changed.
* 2026-12-25 17:00 UTC, sections 2 to 4, after two more reviews. No limit was changed.
  - Section 4 calls vLLM + TensorRT upstream's fastest supported configuration. That is not certain: upstream's repository
    also has a runtime with TensorRT-LLM, which was not measured (README, "Speed").
  - The shortest and the longest speech allowed for a segment follow from the length of its text. For cross-lingual
    requests, upstream counts the system prompt or the instructions in front of the text as a part of it, and now the engine
    does the same. That does not affect the evaluation, in which the cross-lingual texts are whole sentences.
  - The version that was evaluated and the published one were compared again, this time with all 722 jobs of the evaluation
    and fixed seeds: speech tokens, mel spectrograms and waveforms are identical, bit for bit (two hours of speech).
* 2026-12-25 19:00 UTC, section 5, after the last measurements. No limit was changed.
  - The GPU memory for unusually long segments had been understated. One such request takes up to 2.6 GiB more than the idle
    engine, which the README gave as the limit, but 16 at a time took 4.2 GiB. Segments of more than 41 seconds are computed
    without a CUDA graph. Their buffers had eight different sizes, and PyTorch's allocator cannot use the memory of one size
    for the next larger one. Now they all have the same size, and need 2 GiB, however many there are.
  - The change does not affect the evaluation, which has no segment of that length: once more, all 722 jobs give the same
    waveforms as the version that was evaluated, bit for bit.
  - On a card on which another process leaves exactly 10 GB, the service starts, and serves such requests and ordinary load
    without an error (`results/engine_memory.txt`).
* 2026-12-25 23:40 UTC, sections 3 and 5, after a longer run. No limit was changed.
  - The service ran for three hours under the load of section 5: 131,503 requests, 326 hours of speech, no error, and level
    GPU memory, threads and open files (`results/robustness_three_hours.txt`).
  - One of the 106,257 clips has the usual volume, but ends after a third of its text. The engine does not notice this kind
    of failure, and it had not been compared with upstream. `benchmarks/failures.py` now also measures how probable an end
    before half of the usual length is. For the 22 texts on which the model fails often, that is 0.60 % in upstream's model,
    and the engine differs by +0.005 ± 0.006 percentage points. For 99 ordinary texts, every seventh of the evaluation, it
    is 0.17 % and -0.001 ± 0.002. The other two failures were measured for these texts as well: 1.59 % have no end, and the
    engine differs by -0.070 ± 0.031; 0.84 % are mute, with a difference of -0.011 ± 0.017 (`results/failures.txt`).
* 2026-12-26 06:15 UTC, sections 1, 4 and 5, after publication. No limit was changed.
  - The published version was installed from GitHub on a third computer with an RTX 4090. All tests passed there, and
    upstream's default configuration took 28 to 53 times as long as the engine (`results/third_*.json`).
  - Two tests depended on chance. They passed on all computers so far, but upstream makes their inputs on the computer at
    hand, and other last digits lead to other rounding errors. The test of a completely full batch of the flow decoder
    compared it with the same segments computed alone, so that the errors of both added up: to 1.6 to 2.4e-3 for 33 inputs
    that differ by 1e-6. Now it compares with upstream, as section 1 demands. The error is 1.3 to 1.7e-3 there, and that of
    upstream's fp16 mode 9e-3. The test of both stages together compares waveforms, whose phase depends on these errors.
    According to 12 runs with such inputs, the engine would have been further from upstream than its fp16 mode on about 3 %
    of all computers, although it is closer on average. Now the mean of five runs counts.
  - `benchmarks/robustness.py` found three more threads at the end of its run there, and allowed for two. They belonged to
    the thread pools of the service, which start a thread when all others are busy; now it allows for eight. NumPy had
    started 63 more, to no use, because the variable `OMP_NUM_THREADS` was not set as in the measurements before.
    `deploy/run.sh` sets it now. Speed and throughput are the same with and without it.
  - `results/equivalence.txt` is now from that computer, with the corrected tests.
* 2026-12-27 01:31 UTC, section 5, after publication. No limit was changed. All of this was found by reviews, of this engine
  and of the next one in this repository, and by the endurance test, and is corrected in version 1.0.1. Nothing that computes
  speech was changed.
  - **A server behind `prompt_audio_url` could fill the memory.** The size of a recording was only checked after the HTTP
    library had decompressed what came: a body of 294 bytes, compressed several times over, took 8.5 GiB. And when a server
    redirects, the library first loads all that it sends along, without any limit. Now the service follows redirects by
    itself, reads nothing that it does not need, and refuses compressed answers.
  - **Such a server could also bring the service to a standstill**, for up to a minute. With a recording that comes one byte
    at a time, or with headers that do not end, it kept the thread busy that serves all requests, and a short sentence took
    1.4 seconds instead of 68 ms. Now downloads have a thread of their own, and it takes 119 ms.
  - **Large recordings could take many seconds** on a computer whose memory is in pieces. NumPy asks Linux for huge pages when
    it makes a large array, and the kernel then tries to put some together. On the computer of the measurements that once took
    25 seconds for 64 MiB, instead of 30 ms without huge pages. `deploy/run.sh` and the tests now switch them off.
  - **Some mute segments went unnoticed**, most of them with very quiet recordings. The endurance test found one: 15 seconds
    of near silence instead of a sentence. A segment counted as mute if it was 12 dB quieter than the recording and its level
    varied by less than 15 dB. But nothing is left in 16 bits of the softer parts of such noise, so its level seemed to vary
    more, and with the quietest recordings the noise is not always 12 dB quieter. Now it has to be 6 dB quieter, the limit for
    the variation is 4 dB more than that distance, and levels below -90 dB count as -90. In 14,772 segments with one attempt
    each, mostly with very quiet recordings or difficult texts, 507 are mute by this rule and 473 by the old one. A speech
    recogniser finds nothing of the text in 25 of the 34 others, a part in 7, and all of it in 2 with a loud tone in their
    recording. Most of the 34 have no end either, and were made again for that reason; two mute ones would have been delivered
    (`results/mute.txt`).
  - The HTTP library kept the cookies that servers had set, and sent them along with later requests to the same host. A
    password that was part of a malformed URL could get into the answer and into the log.
  - Ctrl+C reached the process that decodes a recording as well. The request was then refused with 400, as if the recording
    was unusable, although the service first answers the open requests.
  - **Impatient clients could cause a restart.** If all of them gave up before a single segment was finished, and tried again
    at once, for 30 seconds, the service took itself for hung. Now every pass of the language model counts as progress.
  - **One kind of hang would have gone unnoticed.** If the thread that delivers the audio had got stuck, the language model
    would have gone on with other requests, and none of them would have got its audio. Now the service also starts again if
    one batch of audio is not delivered in time.
  - When no page-locked memory was left, of which there is little under WSL2, requests failed with 503. Now the engine goes on
    with ordinary memory.
  - Settings with invalid values made `run.sh` start the service again and again. Now it ends with the reason.
  - After it had been interrupted at a certain point, the installer stopped with an error until `assets/` was deleted.
  - Two tests failed with the Python 3.11 of Ubuntu 22.04, which is 3.11.0rc1. There, an exception that leaves an asynchronous
    context manager stays in memory until the garbage collector runs, and with it the recording it refers to. With this
    version, these tests are skipped. It does no harm: the first 120 recordings of 24 MiB that could not be decoded took 340
    MiB, and 600 more took nothing.
  - With the corrected version, all parts of `benchmarks/robustness.py` were repeated, and all tests except those that compare
    with upstream's code, because the stages that they compare are the same as before: twelve requests with recordings in four
    formats give the same clips with both versions, bit for bit. So do 1,922 more with fixed seeds, among them all 722 of the
    evaluation. In the endurance test, half of the requests for speech now name the recording by a signed URL, as those of a
    website do. In ten minutes there were 7,097 requests, 2,839 of them with URLs, and no error; three of the clips are mute,
    because the model failed three times in a row (`results/robustness_urls.txt`). Half an hour more had 9,209 requests, and
    no error either; RAM rose by 3 % from the second quarter to the last.
