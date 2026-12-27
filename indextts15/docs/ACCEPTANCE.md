# Acceptance criteria

Written on 2026-12-26, 01:52 UTC, before any speech of upstream or of the engine had been scored. What was known at that time:
the numerical checks of sections 1 and 2, with which the formats of the weights had been chosen, and preliminary speed
measurements (a single sentence about 10 to 13 times faster than upstream, long texts about 20 times). Limits are not to be
relaxed to make a run pass; if one turns out to be ill-posed, the change and the reason are [recorded
below](#changes-to-this-document).

"Upstream" is https://github.com/Ksuriuri/index-tts-vllm, tag `IndexTTS-vLLM-1.0` (`fd648f3`) with vLLM 0.9.0, started as
the application of [section 6](#6-compatibility) starts it: V0 engine, one request at a time. Its newer `master` (`5f9d024`,
vLLM 0.16.0) is measured for speed as well.

## 1. Numerical equivalence (stages that are deterministic given their input)

Reference: the same network in fp32, with plain PyTorch operations and TF32 disabled. Upstream's own distance from it is
given for comparison: its convolutions use TF32.

| Stage | Limit |
| --- | --- |
| Voice analysis (conditioning latents, speaker embedding) | error of the output <= -60 dB |
| Latent vectors of the speech tokens (second pass) | error <= -55 dB |
| Vocoder, single and several sentences | error <= -50 dB, or not larger than upstream's for the same input (replaced, see [below](#changes-to-this-document)) |
| Text normalisation, splitting, tokenisation | identical on the whole text corpus |

## 2. Language model

* KL(exact || engine) per token must not exceed that of plain rounding of the weights to 8 bits, 1.35e-4. Every format
  (weights, cache, prompt) is held against this limit, not against its speed. Decoder with calibrated 8-bit weights and
  8-bit cache; prompt and latent vectors with 10 bits and an fp16 cache.
* The sampler reproduces the one of upstream's vLLM exactly: same random numbers for the same seed, same order of
  penalties, top-k and top-p, same ties. Given the same logits it draws the same token.
* The draft network must not influence what is said: a sentence's tokens are the same for every layout of the guesses,
  alone or together with other sentences.

## 3. Speech quality (end to end, sampled audio)

Paired design: the same requests, with the same seeds, to upstream's HTTP service and to the engine's; 100 voices that
neither the draft network nor the weights were trained with, Chinese and English, from a few words to several sentences;
single voices, voice fusion (2 to 5 recordings) and voices of the other language. 95 % bootstrap confidence intervals over
the jobs, whose rounds are averaged first. The engine is non-inferior if every interval stays inside:

| Metric | Margin (engine - upstream) |
| --- | --- |
| Character/word error rate from an independent recogniser | <= +0.5 percentage points |
| Speaker similarity to the recording (cosine, model not used by IndexTTS); for a fusion, to the mean of the recordings | >= -0.01 |
| Predicted MOS (each of DNSMOS P.835, DNSMOS P.808, UTMOS22) | >= -0.05 |
| Duration ratio | within 0.97 .. 1.03 |

The limits decide for four groups of jobs: all, Chinese, English, and voice fusion. Smaller groups are shown to reveal
large differences, not to pass or fail. Both systems get the same number of rounds, two at first. If an interval is too
wide to decide, more rounds are made for both, and all rounds count. How many clips are mute or have no end is counted for
both systems.

## 4. Speed

Measured on an otherwise idle RTX 4090 after warm-up, wall clock at the HTTP boundary, with the same client and the same
requests for all systems. Target: >= 20x on latency (one request at a time) and on throughput. Each cell is reported
whether or not it passes. New voices and voices that the engine has met before are reported separately; upstream analyses
the voice again for every request.

## 5. Robustness

* Bounded GPU memory: runs inside a hard cap of 8 GB (the engine shares a 24 GB card with other models).
* Overload returns 503 quickly and recovers; cancelled or timed-out requests release their resources.
* Malformed audio, empty/huge/odd text, runaway generation: a clean error or bounded output, the service stays up.
* Soak under mixed load: no errors, no memory growth, no latency drift.

## 6. Compatibility

The engine was made for an application that uses upstream's server.

* Contract tests against the routes, status codes, headers and formats of upstream's service, as the application uses it.
* The application's own client code gets valid audio from the engine without modification.
* None of its traffic is switched as part of this work.

## Outcome on 26 December 2026

| Criterion | Outcome |
| --- | --- |
| 1. Voice analysis | met: every recording of the tests within -60 dB |
| 1. Latent vectors | met: -61.6 to -62.4 dB for the three sentences of `tests/test_lm.py` |
| 1. Vocoder | met with the changed limit, see below: the mean error of 60 sentences is -54.9 dB (upstream -51.4), the worst -43.8 dB (upstream -37.5) ([vocoder.txt](results/vocoder.txt)) |
| 1. Text | met: identical for 1,311 texts, and for 38,591 random ones; 49 more are too much for upstream itself ([text.txt](results/text.txt)) |
| 2. Weights and cache | met: 2.8 to 4.7e-5, limit 1.35e-4; prompt and latent vectors 2.6e-6 ([rounding.txt](results/rounding.txt)) |
| 2. Sampler, draft network | met: `tests/test_lm.py`; besides, 740 of 740 clips are the same bit for bit with two different draft networks |
| 3. Quality | met for all metrics in all four groups, with two rounds each ([quality.txt](results/quality.txt)). No clip is mute, and none goes on without an end: the longest one is 1.5 times as long as the median for its text, with both systems |
| 4. Latency of single sentences | **not met: 9.3 to 13 times** instead of 20 against release 1.0, 7 to 10 times against `master` |
| 4. Latency of several sentences | against release 1.0, **met for long texts in Chinese** (21 to 23 times for 250 characters, 24 to 25 for 500), **not met** for three sentences (16 to 19) and for a paragraph in English (14 to 16); **not met** against `master` (10 to 19 times) |
| 4. Throughput | met against release 1.0 with one request at a time, as the application runs it (34 to 37 times); **not met** against upstream with up to 16 at a time (16 to 17 times for release 1.0, 13 to 14 for `master`) |
| 5. Memory | met: 4.9 GiB in normal use, 5.0 with a recording of 60 seconds, and 0.4 more with the rules of `master` ([memory.txt](results/memory.txt)) |
| 5. Overload, hanging up | met ([robustness_quiet.txt](results/robustness_quiet.txt)) |
| 5. Unusable input | met: 71 of 71 checks ([robustness_invalid.txt](results/robustness_invalid.txt)) |
| 5. Soak | met: half an hour on a quiet card with 52,911 requests, and ten minutes next to three other programs with 4,093; no error, the same GPU memory, and short requests as fast afterwards as before ([robustness_quiet.txt](results/robustness_quiet.txt), [robustness_neighbours.txt](results/robustness_neighbours.txt)); the same with the rules of `master` ([robustness_master.txt](results/robustness_master.txt)) |
| 6. Contract, client code | met: the client code of the application was run against the engine, 27 of 27 checks |
| 6. No traffic switched | met |

The target for single sentences is out of reach on this card with these weights: reading them from its memory takes 0.50 ms per
pass, a pass gives 2.4 to 2.6 tokens, and upstream needs 2.8 ms per token. Without any other work, the tokens would come 14 to 15
times faster ([details.txt](results/details.txt), 3).

## Changes to this document

* **The limit for the vocoder** was checked with eight sentences at first. With all 60 different sentences of the speed benchmark,
  except those of the paragraph in English, two miss it, by 0.1 and 0.2 dB. It was ill-posed: the network amplifies the rounding
  errors of both systems, by an amount that depends on the sentence, and latent vectors that are off by a millionth move the error
  for the same sentence by 3 dB in the median and by up to 9 dB. With nine such inputs for each of the two, the mean error of the
  engine is smaller than that of upstream. The limit now applies to all sentences together: their mean error is at most -50 dB and
  not larger than upstream's, and the worst one is not worse than the worst of upstream ([vocoder.txt](results/vocoder.txt)).
* **Mute clips.** The report used to count clips whose peak was below 2 % of full scale as "without audible sound": 479 of
  upstream's and 480 of the engine's. They are as quiet as the recordings of their voices, and all of them were recognised. That
  count was removed ([details.txt](results/details.txt), 12); a clip is mute if nothing is recognised in it. For the same reason,
  the soak compares the peak of a clip with that of the recordings of its voice: below a fiftieth of it, the clip counts as mute.
* **Clips that are too short.** The soak used to count every clip as an error that is mute, or much too short or too long for its
  text. A run of half an hour failed because of one among 32,902 clips: 0.44 seconds, nearly mute, for a sentence of five seconds.
  That was no mistake of the engine. The model itself ends the speech there, and upstream makes the same 0.44 seconds of the same
  request ([details.txt](results/details.txt), 17). Now such a request is sent again. If the answer is another one, that is an
  error as before; if it is the same, the clip counts as odd, and more than one in 1,000 of them would be an error. With this
  check the run was repeated from the start. It sends the same requests, so this clip came again, among 32,950.
* **For publication**, the document says what "the application" is. No limit was changed.

## Checked again

* **Small groups.** In the first two rounds, short English sentences with a single voice stood out (40 jobs): similarity lower by
  0.008 [0.004, 0.013]. Ten more rounds of them with both systems, 400 clips each: +0.002 [-0.001, +0.004]
  ([quality_short_en.txt](results/quality_short_en.txt)). When the final version of the code was evaluated, it was long English
  texts with a single voice (20 jobs): errors +0.50 points [+0.06, +0.94], DNSMOS P.835 -0.059 [-0.095, -0.025], P.808 -0.037
  [-0.063, -0.009]. Ten more rounds, 200 clips each: -0.01 points [-0.35, +0.24], -0.012 [-0.027, +0.004] and -0.006 [-0.018,
  +0.008] ([quality_long_en.txt](results/quality_long_en.txt)). The similarity and the errors were chance, as is to be expected
  among ten small groups with six metrics each. In the naturalness of the long texts, a small difference may remain: over all
  twelve rounds it is -0.020 [-0.034, -0.006] for P.835 and -0.011 [-0.021, -0.000] for P.808, within the limit of 0.05, and
  exaggerated, because the first two rounds, for which the group was chosen, are among them.
* **Naturalness.** The differences were within the limits, but nearly all of them had the same sign. So both systems spoke all 740
  jobs in four more rounds, and a slow program in plain PyTorch spoke them in five, with the published weights and without any
  rounding ([quality_rounds.txt](results/quality_rounds.txt)). Over all six rounds, DNSMOS P.808 is lower by 0.006 [0.002, 0.009]
  than upstream's, DNSMOS P.835 by 0.003 [0.000, 0.006]; for UTMOS and the duration no difference is found. Exact arithmetic is as
  good as upstream in P.808 (-0.002 [-0.004, +0.001]), and better than the engine (by 0.005 [0.001, 0.009]). So the difference in
  P.808 is real, and it comes from the rounding, mostly to 8 bits, that makes the engine fast; the one in P.835 is probably real,
  too. They are an eighth and a sixteenth of the limit. The means of two rounds of upstream differ by up to 0.013 in P.808.

## Defects that the evaluation has found

All of them are corrected, and each has a test that fails without the correction, as far as a test can show it. Speed, load,
robustness and memory were measured again afterwards, with the final code; for the quality, see the end of this section. Six
could be noticed:

* **A crash, in about one of 17,000 requests.** During the measurement of the speed, the GPU reported a "misaligned address", and
  `run.sh` started the service again within 16 seconds. The language model kernel fetches keys and values ahead of time, and to
  make a load wait for the answer to the one before, it added `x == 0x12345679` to the address, as if this word never occurred.
  Among the keys and values it does. Now it adds `x & 0`, with a zero of which the compiler does not know, and that is right for
  every word. `tests/test_lm.py` fills the whole cache with the word above, which stopped the old kernel without fail.
* **A package was missing** in `requirements.txt`: after an installation from nothing, the service did not start.
  `tests/test_requirements.py` now compares the list with what the code imports, and the installation was repeated from nothing
  with Python 3.11 and 3.12.
* **Single requests took 74 to 101 ms** instead of 17 in the median, when PyTorch had to ask the driver for more memory. The
  engine now keeps the memory that usual requests need. In two runs of 1,000 new requests each it did not have to ask once: 17 ms
  in the median, 99 % within 33, and the longest 42 ([memory.txt](results/memory.txt)).
* **Some texts led to an error, as in upstream.** A sentence of more than 120 tokens is divided at its commas, or else at its
  hyphens. If it has both, but where neither can be the end of a part, upstream tries them in turn until Python stops it, and so
  did the engine. Random texts have shown it, made to be difficult: it concerns 49 of 38,640. These sentences are divided after
  120 tokens now. And if a text was cut in the middle of an emoji, the rest of it is spoken; upstream refuses all of it.
* **Everything could stand still for a quarter to half a second**, soon after the start and then about once in 25,000 new texts:
  Python's garbage collector went through all that had been loaded. Now that is exempt from it. A complete pass would take 0.05
  seconds, and there is none under load.
* **New voices took longer than necessary if their recordings were compressed**, above all in blends: with two MP3 files 180 ms
  instead of 98 with WAV files. FFmpeg decodes every recording in a process of its own; it takes 0.1 seconds to start one, and
  only one was kept ready. Now there are as many as a request can use at the same time, and the samples come back in the form in
  which the decoders have them: 114 ms. The old and the new code were compared with 1,043 files in more than 30 formats, most of
  them damaged on purpose: the samples were the same, bit for bit, or there was the same error. Ogg files, and damaged ones in
  rarer formats, were decoded with FFmpeg in both, because it reads them now instead of libsndfile.

The others were found by reading the code again, with NVIDIA's compute-sanitizer, and by running the scheduler on a simulated GPU,
see below. No failure is known that they have caused:

* **An abandoned sentence could come back to life.** A launch of the decoder is submitted while the one before still runs. If all
  of its sentences had ended when it began, it did not leave the order of its places behind; and if the engine had not noticed by
  then that they had ended, its next launch went on with whatever had these places in the launch before, possibly a sentence whose
  client had hung up. That could spoil other speech, or make the service hang until `run.sh` started it again. A launch without
  work now leaves its order, too, and the engine asks which launches are complete before it looks at what they have done, not
  afterwards. For the same reason, a launch could have got too little room for the scores of the attention, if its sentences had
  made progress about twice as fast as usual.
* **One request could stop the engine**: if there was no GPU memory for its voice at the very moment when its sentence was to be
  rendered, or if its recording had an odd rate, like 48,001 Hz, and just the maximum length. The cause of the latter also made
  recordings with 11,025, 22,050 or 44,100 Hz one sample longer or shorter than upstream does, for some lengths.
* **A race in the analysis of a voice.** The blocks of one kernel wrote to where others might still read. In 141,400 repetitions
  next to a busy neighbour, the result was always the same.
* **What a kernel reported was not read.** A block that waits for the others in vain gives up after a while, so that the GPU does
  not hang, and leaves a note that the results are worth nothing. The engine did not look at it and would have delivered them. Now
  it stops, and `run.sh` starts it again.
* **A missing barrier** where a token is drawn from all logits, which is only necessary if the best 8 of every SM may not contain
  the best 30. A thread that was late by about 1,000 clocks would have read flags that had been cleared.
* **Two gaps in the hand-over of the weights** within an SM. One group of threads writes them to a ring in shared memory, the
  others read them there and give the place back. For that, the memory model of PTX asks for a fence that was missing in one of
  two cases, and for a barrier where a thread writes to a place whose release another one has seen. The hardware keeps this order
  without them.
* **An unfounded assumption.** The threads that fetch keys and values ahead of time look up which rows are being computed, while
  others may be replacing that list. Each of them read it for itself, as if all had to see the same. Now one thread reads it for
  all.
* **Memory without a useful limit.** The text front end remembers the steps of its transducers, up to a million of them. With
  random characters, these would have taken gigabytes. Now it counts what the memory is needed for: 180,000 ordinary texts take
  0.1 GB, and with random ones it stays below 0.2 GB. And a blend of voices kept the voices it was made of on the GPU, even when
  they had been forgotten: up to 0.7 GB, if each of the last 256 was a blend of 16.
* **A needless restart.** If nobody got a sentence for 30 seconds, because all clients gave up before and tried again at once, the
  service took itself for hung. Now every pass of the language model counts as progress.
* **A hang that nobody would have noticed.** If the thread that delivers the sound had got stuck, the service would not have been
  started again as long as the language model went on with other sentences. Now it also counts for how long each sound has been in
  work.
* **Work done twice.** If two clients sent the same new blend of voices at the same time, its recordings were forgotten and had to
  be analysed again when they were used in another request.
* **Page-locked memory**, from which the GPU copies by itself, was not given back, and the engine stopped if there was none left.
  Under WSL2 there is little of it. Now it goes on with ordinary memory, and gives back what it does not need any longer.
* **From Python, not over HTTP:** a recording of less than 0.04 or more than 106 seconds stopped the engine for everybody, and a
  seed that is not an integer left a request open forever.
* **An access beyond the end of the weights.** The language model kernel fetches its weights in windows of 8 KB, and the last one
  reached up to 4 KB beyond them. Nothing from there was used, and it could not fail as long as PyTorch takes memory in steps of 2
  MB. The memory of the weights now ends with a whole window.

None of the corrections changes a result, with two exceptions: the length of some recordings with 11,025, 22,050 or 44,100 Hz,
and the last digits of the samples of Ogg files, which FFmpeg decodes now instead of libsndfile (-61 dB for Opus). All 1,480 clips
of the evaluation are the same bit for bit as before, so it holds for the corrected version.

## Defects that a review has found

When everything above was done, code and documents were reviewed once more, independently of the work on them. What follows is
corrected, too. Each correction of the service has a test that fails without it; those of the installer were tried by hand.

* **A server behind a URL could fill the memory.** The size of a recording was only checked after the HTTP library had
  decompressed what came. 294 bytes, compressed several times over, took 8.5 GiB and stopped the service for 14
  seconds, and a larger body would have ended it. Besides, when a server redirects, the library first loads all that it sends
  along, without any limit. Now the service follows redirects by itself, reads nothing that it does not need, and refuses
  compressed answers ([details.txt](results/details.txt), 21).
* **Such a server could also bring the service to a standstill**, for up to a minute. With a recording that comes one byte at a
  time, or with headers that do not end, it kept the thread busy that serves all requests, and a short sentence took 2.0 seconds
  instead of 25 ms. Now downloads have a thread of their own, and it takes 57 ms (same place).
* **Large recordings could take minutes** on a computer whose memory is in pieces. NumPy asks Linux for huge pages when it makes a
  large array, and the kernel then tries to put some together: for 64 MiB this took up to 25 seconds, instead of 30 ms without
  huge pages, and a large recording ran into the time limit. `run.sh` now switches them off
  ([details.txt](results/details.txt), 23).
* **The recording was blamed for what the host had done.** If the process that decodes it was killed because the memory ran out,
  or could not be started, the answer was 500, which means that the request cannot succeed. Now it is 503. Ctrl+C reached these
  processes, too, so that requests failed whose recording was just being decoded, although the service first answers the open
  ones.
* **Downloads were not independent of each other.** The HTTP library kept the cookies that servers had set, and sent them along
  with later requests to the same host. Now every download has its own.
* **A password or a signature could get into the log and into the answer**, if it was part of a URL that does not begin with
  `http://` or `https://`, or whose host has characters that do not belong there.
* **The installer** stopped with an error after it had been interrupted at a certain point, until a directory was deleted. When it
  was run again without `UPSTREAM_PYTHON`, it replaced upstream's versions of the packages that read the texts by its own. And
  older versions of WeTextProcessing would have used grammars that another version had made.
* **Settings with invalid values** made `run.sh` start the service again and again. Now it ends with the reason.
* **Two tests could not fail.** The one for playlists that name files of the host had only such playlists as FFmpeg refuses
  anyway, and the one for hours of silence in a small file passed without the limit that it was made for. Both protections had
  worked.

All of this is in what surrounds the engine; nothing that computes speech was changed. The whole test suite, the comparison of
the 1,480 clips, and all measurements of speed, load, robustness and memory were repeated with the corrected version. In the
endurance test, half of the requests name their recordings by URL since then.

## The scheduler on a simulated GPU

Several threads hand sentences to each other, clients leave at any time, and the GPU writes its results into the memory of the
program while it goes on. An order of events that fails may be rare enough to miss any test on a card. So `tests/simulation.py`
runs the real code of the scheduler with a simulated GPU: at any line another thread, or the GPU, may go on, at random, every
kernel checks all that it relies on, and every sound is compared with the one that text, voice and seed have to give. In 4,602
runs with 170,274 requests there was no error ([simulation.txt](results/simulation.txt)). To see whether it notices mistakes, 28
of them were made on purpose: it found 27, and the last one is found by a test on the card
(`test_a_recording_is_not_kept_if_another_request_was_faster`). 78 short runs are part of the tests.

## Memory and synchronisation

After these corrections, NVIDIA's compute-sanitizer (2025.1) has nothing to report. For this, every tensor was an allocation of
its own, so that no access beyond its end stays unnoticed, and the engine did everything it can: recordings of 0.043 to 106
seconds in all kinds of formats, blends of 2 to 16 voices, 1 to 20 sentences at a time, 1 to 12 that go on until a sentence cannot
get longer, a long text, and the rules of `master`. [details.txt](results/details.txt), 14, lists all runs.

* `memcheck`, for accesses outside of an allocation or to a misaligned address: no error in 15 runs that cover all of this.
* `synccheck`, for barriers that not all threads reach: no error in 4 runs, with recordings, with up to 20 sentences, and with the
  longest ones.
* When the launches of the decoder had got their final lengths, three of the runs of `memcheck` and one of `synccheck` were
  repeated: no error.
* `racecheck`, for races in shared memory: none in the kernels for the vocoder and for the voices. It cannot follow the decoder,
  whose threads wait for flags in shared memory instead of barriers where they can. That kernel was read barrier by barrier
  instead; two of the defects above were found that way.
* `initcheck`, for memory that was never written: nothing in the kernels for the voices, and in the vocoder what follows.

The vocoder reads memory that was never written. That is intended: its kernels read up to 13 positions ahead, and compute the
positions between and behind the sentences as well, which the next layer sets to zero. A version of the kernels without these
reads gave the same 18 results bit for bit, and then there was nothing to report either. Since then, `tests/test_vocoder.py` fills
the memory with NaN before it compares results.
