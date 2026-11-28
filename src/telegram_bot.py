"""Telegram bot: downloads fresh data and sends tomorrow's PM2.5 forecast.

Setup (once):
1. In Telegram, write to @BotFather -> /newbot -> copy the token
2. Put it in .env:  TELEGRAM_TOKEN=your_token
3. Write any message to your bot, then run:  python src/telegram_bot.py --chat-id
4. Put the number it prints in .env:  TELEGRAM_CHAT_ID=the_number

Every evening:  python src/telegram_bot.py
On GitHub it runs by itself every evening: .github/workflows/telegram_bot.yml
Once, to send the scale (then pin it in the chat):  python src/telegram_bot.py --scale
With BOT_SERVER_URL and SERVER_SECRET set, the forecast goes to the server instead,
and the server sends it to everyone who pressed /start (server/bot_server.py).
After the server is connected, --chat-id doesn't work any more (Telegram sends messages to the server).
"""
import os
import sys

import pandas as pd
import requests
from dotenv import load_dotenv

import build_dataset
import download_aai
import download_airgradient
import download_weather
import live_archive
from config import TIMEZONE
from forecast import load_data, load_model, predict_tomorrow, recent_bias

API = "https://api.telegram.org/bot{token}/{method}"
# US EPA PM2.5 scale (2024), 24h average. For the message I use the full official scale,
# my 3 groups in evaluate.py are too rough to tell people if they can go for a walk
LEVELS = [
    (9, "🟢", "чисто", "Можно гулять всем."),
    (35.4, "🟡", "умеренно", "Гулять можно, чувствительным людям лучше не подолгу."),
    (55.4, "🟠", "вредно для чувствительных", "Пожилым, детям и людям с больными лёгкими лучше сократить прогулки."),
    (125.4, "🔴", "вредно", "Всем лучше меньше быть на улице."),
    (225.4, "🟣", "очень вредно", "Лучше остаться дома и закрыть окна."),
    (float("inf"), "🟤", "опасно", "Не выходить без необходимости."),
]
SCALE = (
    "Шкала PM2.5 (мкг/м³ за сутки, EPA):\n"
    "🟢 0-9 чисто\n"
    "🟡 9-35 умеренно\n"
    "🟠 35-55 вредно для чувствительных\n"
    "🔴 55-125 вредно\n"
    "🟣 125-225 очень вредно\n"
    "🟤 225+ опасно\n\n"
    "Каждый вечер я присылаю прогноз на завтра. Норма ВОЗ за день: 15."
)


def level(pm25):
    for upper, icon, name, advice in LEVELS:
        if pm25 <= upper:
            return icon, name, advice


def telegram(token, method, **params):
    r = requests.post(API.format(token=token, method=method), data=params, timeout=30)
    r.raise_for_status()
    return r.json()["result"]


def print_chat_ids(token):
    # the bot can't write first, so it finds you by the messages you sent to it
    updates = telegram(token, "getUpdates")
    if not updates:
        print("no messages yet, write anything to your bot in Telegram and run again")
    for u in updates:
        chat = u["message"]["chat"]
        print(f"chat id: {chat['id']}  ({chat.get('first_name') or chat.get('title')})")


def make_message():
    download_weather.main(recent_days=90)
    download_airgradient.main()
    download_aai.main()
    build_dataset.main()

    _, daily = load_data()
    model = load_model("lgbm_bot.txt")
    # this model has the inversion features and learned the log of PM2.5 (train.py step 6)
    _, tomorrow, pred = predict_tomorrow(model, daily, log=True)
    bias = recent_bias(model, daily, log=True)
    print(f"model {pred:.1f}, mean error of the last 30 days {bias:+.1f}")
    model_pred = pred
    pred = max(pred - bias, 0)
    live_archive.save(tomorrow, pred, model_pred, bias)
    icon, name, advice = level(pred)
    # GitHub often starts the run a few hours late, after midnight. Then the forecast day
    # has already started, and "завтра" in the message was wrong
    when = "сегодня" if tomorrow.date() <= pd.Timestamp.now(tz=TIMEZONE).date() else "завтра"
    # short, the scale was sent once with --scale
    return (f"Прогноз на {when} ({tomorrow:%d.%m}): {pred:.0f} мкг/м³, {icon} {name}.\n"
            f"{advice}")


def main():
    load_dotenv()
    token = os.getenv("TELEGRAM_TOKEN")
    if not token:
        raise SystemExit("Set TELEGRAM_TOKEN in .env (see the top of this file)")
    if "--chat-id" in sys.argv:
        print_chat_ids(token)
        return

    server = os.getenv("BOT_SERVER_URL")
    if server and "--scale" not in sys.argv:
        text = make_message()
        print(text)
        # the server on PythonAnywhere sends it to everyone who pressed /start (server/bot_server.py)
        r = requests.post(server.rstrip("/") + "/broadcast", json={"text": text, "scale": SCALE},
                          headers={"X-Server-Secret": os.getenv("SERVER_SECRET")}, timeout=300)
        r.raise_for_status()
        print(r.json())
        return

    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not chat_id:
        raise SystemExit("Set TELEGRAM_CHAT_ID in .env, run with --chat-id to find it")
    text = SCALE if "--scale" in sys.argv else make_message()
    print(text)
    telegram(token, "sendMessage", chat_id=chat_id, text=text)
    print("sent")


if __name__ == "__main__":
    main()
