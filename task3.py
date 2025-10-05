import requests
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import os

HF_MODEL = "distilgpt2"

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Hello! I’m your AI Bot. Send me a message and I'll reply with AI-generated text.")

def query_huggingface(prompt: str) -> str:
    API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    headers = {"Authorization": f"Bearer {os.getenv("HF_APT_TOKEN")}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 100, "temperature": 0.7}}

    response = requests.post(API_URL, headers=headers, json=payload)

    try:
        data = response.json()
        print("DEBUG HF RESPONSE:", data)
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        elif "error" in data:
            return f"⚠️ Hugging Face Error: {data['error']}"
        else:
            return str(data)
    except Exception as e:
        return f"⚠️ Exception: {e}"


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_message = update.message.text
    bot_reply = query_huggingface(user_message)
    await update.message.reply_text(bot_reply)

def main():
    app = Application.builder().token(os.getenv("TELEGRAM_TOKEN")).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))

    print("✅ Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()



