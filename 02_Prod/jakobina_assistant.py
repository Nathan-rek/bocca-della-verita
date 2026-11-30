
import re
import time
import subprocess
from pathlib import Path

import requests
import torch
import numpy as np
import soundfile as sf
import librosa

from qwen_tts import Qwen3TTSModel


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "jakobina:latest"

VOICE_DIR = Path("jakobina_refs")
VOICE_PROFILE_AUDIO = Path("jakobina_profil_vocal.wav")
OUTPUT_AUDIO = Path("jakobina_reponse.wav")

LANGUAGE = "French"

# Nombre maximal de tokens pour les réponses d'Ollama
MAX_TOKENS = 128

# Profil vocal
MAX_SECONDS_PER_FILE = 5
MAX_TOTAL_SECONDS = 25
REFERENCE_SAMPLE_RATE = 24000

# Prononciation du prénom dans la synthèse vocale
# Seul le texte audio est modifié, pas la réponse affichée.
TTS_NAME = "Ja-ko-bi-na"


# ============================================================
# PRÉPARATION DU PROFIL VOCAL
# ============================================================

def prepare_voice_profile():

    if not VOICE_DIR.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {VOICE_DIR}"
        )

    files = sorted(
        p for p in VOICE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    )

    if not files:
        raise FileNotFoundError(
            f"Aucun fichier WAV dans {VOICE_DIR}"
        )

    print(f"\n{len(files)} extraits trouvés pour Jakobina.")

    audio_parts = []
    total_samples = 0

    max_total_samples = (
        MAX_TOTAL_SECONDS * REFERENCE_SAMPLE_RATE
    )

    for file in files:

        if total_samples >= max_total_samples:
            break

        print(f"Analyse de : {file.name}")

        try:
            audio, sr = librosa.load(
                str(file),
                sr=REFERENCE_SAMPLE_RATE,
                mono=True
            )

            if len(audio) == 0:
                continue

            audio, _ = librosa.effects.trim(
                audio,
                top_db=35
            )

            if len(audio) == 0:
                continue

            max_file_samples = (
                MAX_SECONDS_PER_FILE * REFERENCE_SAMPLE_RATE
            )

            audio = audio[:max_file_samples]

            peak = np.max(np.abs(audio))

            if peak < 0.001:
                print("  Extrait trop silencieux, ignoré.")
                continue

            # Atténue les extraits trop forts sans amplifier
            # inutilement les bruits de fond.
            if peak > 0.8:
                audio = audio * (0.8 / peak)

            remaining = max_total_samples - total_samples
            audio = audio[:remaining]

            if len(audio) == 0:
                continue

            audio_parts.append(audio.astype(np.float32))
            total_samples += len(audio)

            silence = np.zeros(
                int(0.20 * REFERENCE_SAMPLE_RATE),
                dtype=np.float32
            )

            if total_samples + len(silence) < max_total_samples:
                audio_parts.append(silence)
                total_samples += len(silence)

        except Exception as error:
            print(f"  Erreur avec {file.name} : {error}")

    if not audio_parts:
        raise RuntimeError(
            "Impossible de construire le profil vocal."
        )

    combined_audio = np.concatenate(audio_parts)

    sf.write(
        str(VOICE_PROFILE_AUDIO),
        combined_audio,
        REFERENCE_SAMPLE_RATE
    )

    duration = len(combined_audio) / REFERENCE_SAMPLE_RATE

    print("\nProfil vocal créé.")
    print(f"Fichier : {VOICE_PROFILE_AUDIO}")
    print(f"Durée : {duration:.1f} secondes")

    return str(VOICE_PROFILE_AUDIO)


# ============================================================
# CHARGEMENT DU MOTEUR VOCAL
# ============================================================

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.bfloat16
    if torch.cuda.is_available()
    else torch.float32
)

print("\n===================================")
print("Chargement du moteur vocal Jakobina")
print("===================================")

print(f"Appareil : {DEVICE}")
print(f"Précision : {DTYPE}")

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map=DEVICE,
    dtype=DTYPE,
    attn_implementation="sdpa",
)

print("\nConstruction du profil vocal...")

reference_audio = prepare_voice_profile()

voice_prompt = tts.create_voice_clone_prompt(
    ref_audio=reference_audio,
    x_vector_only_mode=True
)

print("\nLa voix de Jakobina est prête !")


# ============================================================
# MÉMOIRE DE CONVERSATION
# ============================================================

messages = []


# ============================================================
# GÉNÉRATION DU TEXTE AVEC OLLAMA
# ============================================================

def generate_text(question):

    messages.append({
        "role": "user",
        "content": question
    })

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_predict": MAX_TOKENS
                }
            },
            timeout=300
        )

        response.raise_for_status()

        data = response.json()
        answer = data["message"]["content"].strip()

        if not answer:
            raise ValueError("Réponse vide reçue d'Ollama.")

        messages.append({
            "role": "assistant",
            "content": answer
        })

        return answer

    except Exception:
        if messages and messages[-1]["role"] == "user":
            messages.pop()

        raise


# ============================================================
# NETTOYAGE ET PRONONCIATION DU TEXTE
# ============================================================

def clean_text_for_voice(text):

    # Remplace les liens
    text = re.sub(
        r"https?://\S+",
        " lien ",
        text
    )

    # Supprime les blocs de code
    text = re.sub(
        r"```.*?```",
        " ",
        text,
        flags=re.DOTALL
    )

    # Retire quelques éléments Markdown
    text = re.sub(r"[`*_#>]", "", text)

    # Supprime une étiquette éventuelle au début
    # Exemple : "Jakobina : Je sais pas."
    text = re.sub(
        r"^\s*Jakobina\s*[:：-]\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Aide Qwen à prononcer le prénom
    # uniquement dans le texte envoyé à la synthèse.
    text = re.sub(
        r"\bJakobina\b",
        TTS_NAME,
        text,
        flags=re.IGNORECASE
    )

    # Nettoyage des espaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# GÉNÉRATION DE LA VOIX
# ============================================================

def generate_voice(text):

    text = clean_text_for_voice(text)

    if not text:
        raise ValueError("Aucun texte à prononcer.")

    print("\nJakobina prépare sa voix...", flush=True)

    start = time.time()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Mode inférence pour éviter les calculs inutiles
    with torch.inference_mode():

        wavs, sample_rate = tts.generate_voice_clone(
            text=text,
            language=LANGUAGE,
            voice_clone_prompt=voice_prompt,

            # Réglages de génération
            do_sample=False,
            max_new_tokens=256,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if not wavs or len(wavs[0]) == 0:
        raise RuntimeError(
            "Qwen3-TTS n'a produit aucun audio."
        )

    sf.write(
        str(OUTPUT_AUDIO),
        wavs[0],
        sample_rate
    )

    duration = time.time() - start
    audio_duration = len(wavs[0]) / sample_rate

    print(f"Synthèse : {duration:.1f} secondes.")
    print(f"Durée audio : {audio_duration:.1f} secondes.")

    return str(OUTPUT_AUDIO)


# ============================================================
# LECTURE AUDIO
# ============================================================

def play_voice():

    print("Lecture audio...")

    subprocess.run(
        [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            str(OUTPUT_AUDIO)
        ],
        check=False
    )


# ============================================================
# BOUCLE PRINCIPALE
# ============================================================

print("\n===================================")
print("       JAKOBINA EST PRÊTE")
print("Tape 'quitter' pour arrêter.")
print("===================================\n")

while True:

    try:
        question = input("Toi > ").strip()

        if question.lower() in (
            "quitter",
            "exit",
            "quit"
        ):
            print("\nJakobina > À bientôt !")
            break

        if not question:
            continue

        print("\nJakobina réfléchit...")

        start = time.time()

        answer = generate_text(question)

        print(f"\nJakobina > {answer}")

        print(
            f"[Réponse texte : {time.time() - start:.1f} s]"
        )

        try:
            generate_voice(answer)
            play_voice()

        except Exception as audio_error:
            print(f"\nErreur audio : {audio_error}")
            print("La réponse texte reste disponible.")

        print()

    except KeyboardInterrupt:
        print("\nArrêt demandé. À bientôt !")
        break

    except requests.exceptions.ConnectionError:
        print(
            "\nImpossible de joindre Ollama. "
            "Vérifie qu'il est lancé.\n"
        )

    except requests.exceptions.RequestException as error:
        print(f"\nErreur Ollama : {error}\n")

    except Exception as error:
        print(f"\nErreur : {error}\n")
