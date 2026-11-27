# Thai Voice Q&A Chatbot with LangChain & Ollama

![Banner: a microphone, a speech bubble, and a record player, with sound waves between them](docs/banner.png)

A Python script that listens to a spoken Thai question, answers it from a text file with LangChain and a local Ollama model, and reads the answer aloud in Thai.

Portfolio: https://suphanut.pages.dev

## What it does

1. Loads `text02new.txt` (UTF-8) and splits it into chunks of 2,000 characters with no overlap.
2. Turns the chunks into embeddings with the `sentence-transformers/LaBSE` model on the CPU, and stores them in an in-memory Chroma vector store.
3. Opens the default microphone and adjusts for background noise for 3 seconds.
4. Listens for a question and converts the speech to Thai text with Google Speech Recognition. It prints the text to the console.
5. Stops when the recognized text is `exit` (not case-sensitive). Listens again when the text is empty.
6. Runs a LangChain `RetrievalQA` chain with the Ollama model `llama3.1:8b`. The prompt asks for at most three sentences, and asks the model to say it does not know when the context has no answer. The answer streams to the console.
7. Converts the answer to Thai speech with gTTS, saves it as `temp_speak.mp3`, and plays it with pygame.
8. Goes back to step 4.

## Why

The project lets a user ask questions about the content of a Thai text file by voice, and hear the answer in Thai, without typing.

## Tech stack

- Python
- SpeechRecognition, with Google Speech Recognition for Thai (`language="th"`)
- PyAudio, which SpeechRecognition needs for microphone input
- gTTS for Thai text-to-speech, and pygame to play the audio
- LangChain (`langchain`, `langchain-community`, `langchain-ollama`, `langchain-huggingface`) with `RetrievalQA`
- Hugging Face embeddings with `sentence-transformers/LaBSE`
- Chroma vector store
- Ollama with the `llama3.1:8b` model

## How to run

You need a microphone, speakers, and an internet connection. Google Speech Recognition and gTTS are online services, and the first run downloads the LaBSE model from Hugging Face.

1. Install [Ollama](https://ollama.com/download) and download the model:

   ```bash
   ollama pull llama3.1:8b
   ```

2. Install the Python packages. `pyaudio` is not in the original list, but `sr.Microphone` needs it.

   ```bash
   pip install speechrecognition pyaudio pygame gTTS langchain langchain-community langchain-ollama langchain-huggingface chromadb
   ```

   `HuggingFaceEmbeddings` loads the model through `sentence-transformers`. If pip did not install it, run `pip install sentence-transformers`.

3. Put your knowledge file, `text02new.txt`, in the folder where you start the script. The repo does not include it.

4. Fix the module name check. As committed, `voicebot.py` uses `if _name_ == "_main_":` where Python expects `if __name__ == "__main__":`. Python stops with a `NameError` until you change that line.

5. Run the script:

   ```bash
   python voicebot.py
   ```

   The script needs no environment variables.

The script then:

1. Adjusts for background noise.
2. Waits for you to speak a question.
3. Shows the result in the console and speaks the answer.

Say `exit` to stop.

## Example

A made-up console session:

```text
กำลังปรับระดับเสียง... โปรดรอสักครู่

กรุณาพูด...
คุณพูดว่า: ภาควิชานี้ก่อตั้งเมื่อไหร่
ภาควิชาวิศวกรรมไฟฟ้า ก่อตั้งตั้งแต่ปี พ.ศ. 2550
```

In English:

- `กำลังปรับระดับเสียง... โปรดรอสักครู่`: "Adjusting the sound level... please wait."
- `กรุณาพูด...`: "Please speak..."
- `คุณพูดว่า: ภาควิชานี้ก่อตั้งเมื่อไหร่`: "You said: When was this department founded?"
- `ภาควิชาวิศวกรรมไฟฟ้า ก่อตั้งตั้งแต่ปี พ.ศ. 2550`: "The Department of Electrical Engineering was founded in 2550 BE (2007)."

The script also speaks the last line aloud. The answer is illustrative. The real answer depends on your `text02new.txt` and on the model.

## Limits

- As committed, the script does not run, because of the `_name_` and `_main_` typos (see step 4).
- `text02new.txt` is not in the repo.
- Speech recognition and text-to-speech need an internet connection.
- A bare `except: pass` wraps recognition, answering, and playback. When speech is not recognized, or when Ollama is not running, the script says nothing and listens again. The same `except` also catches Ctrl+C during those steps. Ctrl+C works while the script listens.
- The recognizer is set to Thai, but the stop word is the English `exit`. The recognizer may not return that exact word.
- The prompt does not ask for Thai answers. If the model answers in another language, gTTS still reads it with a Thai voice.
- The script writes `temp_speak.mp3` in the current folder and overwrites it for every answer.
- The vector store lives in memory. The script rebuilds it at every start.
- The code builds a new model client and chain for every question.
- The repo has no requirements file, so package versions are not pinned.

## Licence

This repository has no licence file, so default copyright applies.
