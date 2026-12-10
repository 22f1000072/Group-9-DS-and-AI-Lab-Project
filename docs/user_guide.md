# User guide: the transcription assistant

This guide is for the person using the app, for example an interviewer who recorded a conversation in a noisy place.
No programming is needed once the app is running. To install and start it, see the
[README quick start](../README.md#quick-start).

## What the app does

1. It writes down what was said (English), even with background noise.
2. It **highlights the words that are probably wrong**, so you only check those, not the whole recording.
3. Click a word to **hear the audio around it** (±1 s) and correct it.
4. **Glossary:** before you start, type the names, places and terms you expect. The app writes them correctly into
   the transcript when the audio supports them.
5. Optional: an AI language model (LLM) proposes fixes for the highlighted words.
6. Download the result as text, subtitles (SRT) or a detailed JSON file.

## Step 1: open the app

Open **http://localhost:7862** (or the address you were given). Without installing anything, you can also try the online
demo at **https://huggingface.co/spaces/ChemYukti/clearscribe**: it has the same model and features, but no language model, so a few more words are wrong. The
local app looks like this:

![The app before transcribing: glossary box, mode, options, live / upload tabs](images/app_start.png)

*Figure 1. The start screen. Left: settings and input. Right (empty until you transcribe): the transcript.*

## Step 2: type your glossary (optional, before recording)

In **"Glossary for this interview"** type up to **20** terms, **one per line**: people's names, places, organisations,
acronyms, technical words. For example:

```
Talmash
Lady Vavasour
Aniruddha
```

Below the box the app confirms the terms (*"3/20 terms ready"*) and says which ones its language model has never seen.
Those are exactly the words the glossary helps most with.

Tips:
* Write names the way you want them **spelled** in the transcript.
* Acronyms in capitals (EPFO, ISRO) are also matched when spelled out letter by letter (with aggressive spotting on).
* Do not add ordinary words; the glossary is for rare words.

## Step 3: choose the options

| Option | What it does | Recommended |
| :---- | :---- | :---- |
| **Glossary mode: Apply** | Glossary terms the audio supports are written into the transcript at once (green). You can undo each. | default |
| **Glossary mode: Suggest only** | Terms are only proposed (blue); you accept or reject each one. | noisy recordings of Indian-accented speech, where the glossary is less precise |
| **Aggressive name spotting** | Also searches the audio for each name and its spelling variants (GULSHAN ~ GULSAN), and for words the model ran together (HINDEFILM → HINDI FILM). Finds a few more names, and a few more wrong ones. | off; try it for name-heavy interviews |
| **LLM correction** | Sends only the highlighted words (no audio) to a free online AI model, which proposes fixes (purple). Greyed out if the server has no key. | off for confidential interviews |
| **Flag sensitivity** | Lower = more words highlighted (more errors caught, more words to check). Higher = fewer. | 0.5 |

## Step 4: record or upload

* **🎙 Live:** click *Record*, speak, click *Stop*. The transcript appears segment by segment while you speak
  (segments end at pauses, every 6–15 s). The microphone only works when the page is opened as `localhost` or `https`.
* **📁 Upload:** drop an audio file (wav, flac, mp3, m4a, …) and click **Transcribe**. Or click one of the two
  **examples** under the button (LibriSpeech, clean and with white noise at 5 dB); clicking an example transcribes it
  immediately.

A 1-minute recording takes about 15 s on a normal CPU, and a few seconds on a GPU.

## Step 5: read the result

![The result: transcript with colours, the review queue and the final transcript](images/app_result.png)

*Figure 2. The example with white noise at 5 dB and the glossary above (LLM on). The glossary wrote LADY VAVASOUR and
TALMASH (the model alone heard VAVASOR and HAMISH) and did not insert ANIRUDDHA, which is not spoken. Amber words
should be checked; purple ones are LLM suggestions.*

**Colours in the transcript:**

| Colour (legend) | Meaning | What to do |
| :---- | :---- | :---- |
| red, *likely wrong* | high risk that the word is wrong | click, listen, correct |
| amber, *check* | moderate risk | click and listen if it matters |
| green, *glossary applied* | a glossary term written into the transcript | nothing; undo if wrong |
| blue, *glossary suggestion* | a glossary term proposed (Suggest mode) | accept or reject |
| light purple, *glossary term* | a glossary term the model already wrote correctly | nothing |
| purple, *LLM fix* / *LLM suggestion* | applied / proposed by the LLM | check, accept or reject |
| *edited* | a word you changed | — |

Below the settings the app shows a summary, e.g. *"Audio 0:33.85 · words 88 · flagged 5 · glossary 2 in transcript …"*.
The accordion **"Glossary details"** shows each term's status: 🟢 applied, 🔵 suggested, ⚪ not heard.

![The transcript with colour legend](images/app_transcript.png)

*Figure 3. Close-up of the transcript and its colour legend.*

## Step 6: check and correct

**Click any word** in the transcript. The app plays about 1 s before and after it, and puts the word in the
*"Correction for the selected word"* box. Then:

| Button | Effect |
| :---- | :---- |
| **Replace** (or press Enter in the box) | replaces the word with what you typed (several words are allowed) |
| **Delete** | removes the word |
| **Revert / undo** | restores the original word, or turns an applied glossary / LLM change back into a suggestion |

**The review queue** (bottom left) lists every flagged word and every glossary / LLM change, in time order:

![The review queue](images/app_review_queue.png)

*Figure 4. The review queue: type, what the model heard, the suggestion, its score and its status.*

* Click a row to hear it and select it.
* A multi-word term (e.g. LADY VAVASOUR) has a **whole term** row and one **└ word k/n** row per word, so you can
  accept the whole term or only one of its words.
* **✔ Accept selected** / **✘ Reject selected** act on the selected suggestion. If the selected word has no suggestion
  (an ordinary flagged word), the app shows a short note instead: correct it with Replace or Delete.
* You can also correct a word that a glossary or LLM change wrote: select it and use Replace / Delete.

## Step 7: export

Click **Export TXT / SRT / JSON**. You get:

* `transcript.txt`: the final text;
* `transcript.srt`: subtitles with times;
* `transcript.json`: every word with its time, confidence and risk, and every change with its source (glossary, LLM,
  your edit). See [api_doc.md](api_doc.md#export-format-export--transcriptjson);
* `transcript_standard_no_glossary.txt`: what the model wrote without the glossary, for comparison;
* in live mode, also the recording.

Nothing is stored on the server after you close the page; export what you want to keep.

## Good to know

* The app is trained on **read English audiobooks**. Conversational speech and strong accents have more errors:
  on Indian-accented English the word error rate is about 30 %, against 3–7 % on audiobooks. Names are the hardest
  part, which is what the glossary is for.
* The LLM step uses a free service with a limit of 50 requests per day. When the limit is reached, the app simply
  continues without it.
* If something does not work, see the troubleshooting table in [technical_doc.md](technical_doc.md#10-troubleshooting).
