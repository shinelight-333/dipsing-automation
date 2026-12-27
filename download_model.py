"""Однократная установка весов. При работе бот ничего не скачивает."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parent / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/" + MODEL.name
SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def check(path: Path) -> None:
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"SHA-256 не совпадает. Проверьте файл {path}.")


def main() -> None:
    if MODEL.exists():
        check(MODEL)
        print("Модель уже установлена. SHA-256 совпадает.")
        return
    MODEL.parent.mkdir(exist_ok=True)
    temp = MODEL.with_suffix(".gguf.part")
    print("Загрузка Qwen2.5 1.5B Instruct с Hugging Face (1,12 ГБ)...", flush=True)
    with urlopen(URL, timeout=90) as response, temp.open("wb") as file:
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
            if file.tell() % (100 * 1024 * 1024) == 0:
                print(file.tell() // (1024 * 1024), "МиБ", flush=True)
    check(temp)
    temp.rename(MODEL)
    print("Модель установлена. SHA-256 совпадает.")


if __name__ == "__main__":
    main()
