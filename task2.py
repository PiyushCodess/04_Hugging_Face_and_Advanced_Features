import requests
import os

API_TOKEN = os.getenv("HF_TOKEN") 
headers = {"Authorization": f"Bearer {API_TOKEN}"}

API_URL = "https://api-inference.huggingface.co/models/facebook/fastspeech2-en-ljspeech"

data = {"inputs": "Hello! This is a free Hugging Face TTS model."}

response = requests.post(API_URL, headers=headers, json=data)

if response.status_code == 200:
    with open("speech.wav", "wb") as f:
        f.write(response.content)
    print("Saved audio as speech.wav")
else:
    print("Error:", response.text)


