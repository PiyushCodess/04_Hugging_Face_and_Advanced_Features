from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")

result = asr("speech.wav")
print("Transcription:", result["text"])
