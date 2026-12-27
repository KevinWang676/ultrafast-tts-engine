"""Upstream's server with what the comparison needs: upstream_server.py CHECKOUT/api_server.py OUT.py

It gets `response_format` (Opus by way of ffmpeg), and a limit for the requests that are in the model at the same time
(INDEX_TTS_MAX_CONCURRENCY, default 1).  OUT.py has to be in the checkout, too.  Nothing of the synthesis is changed.
"""

import sys

HELPERS = """
import subprocess
slot = asyncio.Semaphore(max(1, int(os.getenv("INDEX_TTS_MAX_CONCURRENCY", "1"))))


def audio_response(wav_bytes, response_format):
    if response_format != "opus":
        return Response(content=wav_bytes, media_type="audio/wav")
    command = "ffmpeg -hide_banner -loglevel error -i pipe:0 -c:a libopus -b:a 32k -application voip -vbr on"
    command = (command + " -f ogg pipe:1").split()
    done = subprocess.run(command, input=wav_bytes, capture_output=True, check=True, timeout=30)
    return Response(content=done.stdout, media_type="audio/ogg", headers={"X-Voice-Transport-Format": "opus"})


tts = None
"""


def replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"found {text.count(old)} times, not once: {old!r}")
    return text.replace(old, new)


if len(sys.argv) != 3:
    sys.exit(__doc__)
source, out = sys.argv[1:]
with open(source, encoding="utf-8") as f:
    text = f.read()
text = replace(text, "\ntts = None\n", HELPERS)
seed = '        seed = data.get("seed", 8)\n'
wanted = '        response_format = str(data.get("response_format", "wav")).strip().lower()\n'
text = replace(text, seed, seed + wanted)
text = replace(
    text,
    "        sr, wav = await tts.infer(audio_paths, text, seed=seed)\n",
    "        async with slot:\n            sr, wav = await tts.infer(audio_paths, text, seed=seed)\n",
)
head, tail = text.split('@app.post("/tts",', 1)
head = replace(
    head,
    'return Response(content=wav_bytes, media_type="audio/wav")\n    \n    except',
    "return audio_response(wav_bytes, response_format)\n\n    except",
)
with open(out, "w", encoding="utf-8") as f:
    f.write(head + '@app.post("/tts",' + tail)
