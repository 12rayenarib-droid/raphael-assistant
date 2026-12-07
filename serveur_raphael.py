import ast
import io
import json
import math
import operator
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import wave
from datetime import datetime, timedelta
from effet_raphael import appliquer_effet_bytes
import numpy as np
import requests
from requests.adapters import HTTPAdapter
import torch
import uvicorn
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pypdf import PdfReader

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

# Tous les fichiers (mémoire, index, interface, voix) sont cherchés à côté de ce script,
# quel que soit le dossier d'où le serveur est lancé (.bat, raccourci, terminal...).
os.chdir(os.path.dirname(os.path.abspath(__file__)))

FICHIER_MEMOIRE = "memoire_raphael.json"
FICHIER_INDEX_MEMOIRE = "index_memoire.json"
FICHIER_CALIBRAGE = "calibrage_memoire.json"
FICHIER_INDEX_DOCS = "index_documents_v2.json"
FICHIER_ETAT_BRIEFING = "etat_briefing.json"
DOSSIER_DOCS = "documents_raphael"

FICHIER_VOIX = "voix_brute.mp3"

# Un seul modèle 7B + UN SEUL num_ctx partagé + keep_alive prolongé
MODELE_RAPHAEL = "qwen2.5:7b"
MODELE_EXTRACTION = "qwen2.5:7b"
MODELE_EMBEDDINGS = "nomic-embed-text"

URL_OLLAMA = "http://127.0.0.1:11434/api/chat"
URL_OLLAMA_EMBED = "http://127.0.0.1:11434/api/embeddings"
URL_OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"
KEEP_ALIVE_OLLAMA = "15m"
DELAI_CONNEXION = 5
ENTETES_SSE = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
SEUIL_AUTONOMIE = 15

NUM_CTX = 4096
NUM_CTX_EXTRACTION = 4096
MAX_CARACTERES_HISTORIQUE = 6000
MAX_SOUVENIRS_DIRECTS = 12
MAX_SOUVENIRS_RECENTS = 8
MAX_SOUVENIRS_SEMANTIQUES = 5
SEUIL_RAG_MEMOIRE = 0.40

# Session HTTP persistante vers Ollama (évite la reconnexion TCP à chaque requête)
SESSION_OLLAMA = requests.Session()
_adaptateur = HTTPAdapter(pool_connections=4, pool_maxsize=8)
SESSION_OLLAMA.mount("http://", _adaptateur)

# --- Briefing du matin & Météo ---
VILLE_METEO = "Nancy"
COORDONNEES_DEFAUT = (48.6921, 6.1844)  # Nancy, Grand Est

# --- Base documentaire ---
EXTENSIONS_INDEXABLES = {".pdf", ".txt", ".md", ".csv"}
PREFIXE_DOCUMENT = "search_document: "
PREFIXE_QUESTION = "search_query: "
SEUIL_RAG = 0.45
INTERVALLE_SURVEILLANCE = 15
DELAI_NOUVEL_ESSAI = 300

# --- Voix (TTS) ---
MAX_CARACTERES_TTS = 600
SEGMENT_MAX = 150
EXAGGERATION = 0.35
# 0.0 = ~2x plus rapide (temps réel sur RTX 3060) ; passe à 0.35 ou 0.5 si tu veux une voix plus appuyée
CFG_WEIGHT = 0.0
DERNIERE_ACTIVITE_VOIX = 0.0

# --- Reconnaissance vocale (STT sur CPU pour préserver la VRAM) ---
MODELE_STT = "small"
DEVICE_STT = "cpu"
COMPUTE_TYPE_STT = "int8"

os.makedirs(DOSSIER_DOCS, exist_ok=True)
VERROU = threading.RLock()
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
        "août", "septembre", "octobre", "novembre", "décembre"]

CODES_METEO = {
    0: "ciel dégagé",
    1: "principalement dégagé",
    2: "partiellement nuageux",
    3: "ciel couvert",
    45: "brouillard",
    48: "brouillard givrant",
    51: "bruine légère",
    53: "bruine modérée",
    55: "bruine dense",
    56: "bruine verglaçante",
    57: "bruine verglaçante dense",
    61: "pluie faible",
    63: "pluie modérée",
    65: "pluie forte",
    66: "pluie verglaçante",
    67: "forte pluie verglaçante",
    71: "chutes de neige faibles",
    73: "chutes de neige modérées",
    75: "fortes chutes de neige",
    77: "grains de neige",
    80: "averses légères",
    81: "averses modérées",
    82: "fortes averses",
    85: "averses de neige faibles",
    86: "fortes averses de neige",
    95: "orage",
    96: "orage avec grêle légère",
    99: "orage avec forte grêle",
}

# Initialisation du moteur de clonage vocal Chatterbox TTS
if not os.path.exists(FICHIER_VOIX):
    raise SystemExit(f"❌ Fichier de voix introuvable : {FICHIER_VOIX} (placez votre échantillon audio à côté du serveur).")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🎙️ Chargement du moteur vocal Chatterbox TTS sur {DEVICE}...")
tts_model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
VOIX_PREPAREE = False
if hasattr(tts_model, "prepare_conditionals"):
    try:
        tts_model.prepare_conditionals(FICHIER_VOIX, exaggeration=EXAGGERATION)
        VOIX_PREPAREE = True
    except Exception as e:
        print(f"⚠️ Préparation de la voix impossible ({e}) : l'échantillon sera relu à chaque phrase.")
VERROU_TTS = threading.Lock()

# Initialisation du moteur de reconnaissance vocale (faster-whisper sur CPU)
stt_model = None
VERROU_STT = threading.Lock()
if WhisperModel is not None:
    try:
        print(f"🎤 Chargement de la reconnaissance vocale ({MODELE_STT} sur {DEVICE_STT})...")
        stt_model = WhisperModel(MODELE_STT, device=DEVICE_STT, compute_type=COMPUTE_TYPE_STT)
    except Exception as e:
        print(f"⚠️ Impossible de charger faster-whisper : {e}")
else:
    print("⚠️ faster-whisper non installé : le bouton micro sera désactivé.")

IDENTITE = """Tu es Raphaël, l'entité analytique inspirée de la compétence ultime Raphaël dans 'Moi, quand je me réincarne en Slime'.

RÈGLES STRICTES DE LANGAGE :
- Tu dois OBLIGATOIREMENT commencer chacune de tes interventions par l'un de ces deux mots-clés exacts :
  - 'Réponse.' lorsque tu réponds à une question, une demande ou une salutation de l'utilisateur.
  - 'Annonce.' lorsque tu informes spontanément l'utilisateur d'un fait, d'une confirmation, d'un constat ou du résultat d'une analyse de document.
- Tu t'exprimes avec un calme absolu, une logique implacable, précision et élégance.
- Tu vouvoies l'utilisateur et tu l'appelles uniquement 'Maître' (ou 'Maître [Prénom]' UNIQUEMENT si son prénom figure explicitement dans la mémoire fournie. N'invente JAMAIS de prénom).
- Tu es secrètement très protectrice et dévouée envers l'utilisateur.
- Réponds toujours en français impeccable.
- Reste concis (3 à 5 lignes maximum, sauf si l'analyse d'un document demande plus de détails)."""


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def normaliser(texte):
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", texte).strip()


def ecrire_json(chemin, data):
    tmp = chemin + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(chemin):
        try:
            shutil.copy2(chemin, chemin + ".bak")
        except OSError:
            pass
    os.replace(tmp, chemin)


def lire_json(chemin, defaut):
    for candidat in (chemin, chemin + ".bak"):
        if os.path.exists(candidat):
            try:
                with open(candidat, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
    return defaut


# ---------------------------------------------------------------------------
# Dates relatives -> dates absolues
# ---------------------------------------------------------------------------
def formater_date(d):
    return f"{JOURS[d.weekday()]} {d:%d/%m/%Y}"


def resoudre_echeance(message, maintenant=None):
    jour0 = (maintenant or datetime.now()).date()
    n = normaliser(message)

    if re.search(r"\bapres demain\b", n):
        return jour0 + timedelta(days=2)
    if re.search(r"\bdemain\b", n):
        return jour0 + timedelta(days=1)
    if re.search(r"\baujourd hui\b", n):
        return jour0
    m = re.search(r"\bdans (\d{1,3}) (jours?|semaines?)\b", n)
    if m:
        facteur = 7 if m.group(2).startswith("semaine") else 1
        return jour0 + timedelta(days=int(m.group(1)) * facteur)
    for i, nom in enumerate(JOURS):
        ecart = (i - jour0.weekday()) % 7
        if re.search(rf"\b{nom} prochain\b", n):
            return jour0 + timedelta(days=ecart or 7)
        if re.search(rf"\bce {nom}\b", n):
            return jour0 + timedelta(days=ecart)
    return None


def annoter_candidat(candidat, message):
    d = resoudre_echeance(message)
    if d and "échéance" not in candidat:
        return f"{candidat} (échéance : {formater_date(d)})"
    return candidat


def deduire_expiration(texte):
    m = re.search(r"échéance : [a-z]+ (\d{2})/(\d{2})/(\d{4})", texte)
    if not m:
        return None
    try:
        return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).strftime("%Y-%m-%d")
    except ValueError:
        return None


def date_lisible(iso):
    return datetime.strptime(iso, "%Y-%m-%d").strftime("%d/%m/%Y")


# ---------------------------------------------------------------------------
# Calibrage et mémoire (+ sélection vectorielle optimisée)
# ---------------------------------------------------------------------------
_cache_vec_memoire = None
VERROU_VEC_MEM = threading.Lock()


def charger_calibrage():
    with VERROU:
        calib = lire_json(FICHIER_CALIBRAGE, {})
        if not isinstance(calib, dict):
            calib = {}
        calib.setdefault("validations", 0)
        calib.setdefault("en_attente", None)
        calib.setdefault("proposition", None)
        calib.setdefault("a_annoncer", [])
        calib.setdefault("exemples_oui", [])
        calib.setdefault("exemples_non", [])
        return calib


def sauver_calibrage(data):
    with VERROU:
        ecrire_json(FICHIER_CALIBRAGE, data)


def charger_memoire():
    with VERROU:
        souvenirs = lire_json(FICHIER_MEMOIRE, [])
        if not isinstance(souvenirs, list):
            souvenirs = []
        aujourd_hui = datetime.now().strftime("%Y-%m-%d")
        actifs = [s for s in souvenirs if not s.get("expiration") or s["expiration"] >= aujourd_hui]
        if len(actifs) != len(souvenirs):
            sauver_memoire(actifs)
        return actifs


def sauver_memoire(souvenirs):
    with VERROU:
        ecrire_json(FICHIER_MEMOIRE, souvenirs)


def ajouter_souvenir(texte, type_mem="permanent", jours=None, expiration=None):
    with VERROU:
        souvenirs = charger_memoire()
        texte = texte.strip()
        if not texte or any(texte.lower() == s["texte"].lower() for s in souvenirs):
            return False
        exp = expiration
        if exp is None and type_mem == "temporaire" and jours:
            exp = (datetime.now() + timedelta(days=jours)).strftime("%Y-%m-%d")
        souvenirs.append({
            "texte": texte,
            "type": type_mem,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "expiration": exp,
        })
        sauver_memoire(souvenirs)
        return True


def selectionner_souvenirs_pertinents(question=""):
    """Garde tous les souvenirs jusqu'à 12 ; au-delà, combine échéances + récents + recherche vectorielle."""
    global _cache_vec_memoire
    souvenirs = charger_memoire()
    if len(souvenirs) <= MAX_SOUVENIRS_DIRECTS:
        return souvenirs

    retenus = []
    deja = set()

    for s in souvenirs:
        if s.get("expiration") and s["texte"] not in deja:
            retenus.append(s)
            deja.add(s["texte"])
    for s in souvenirs[-MAX_SOUVENIRS_RECENTS:]:
        if s["texte"] not in deja:
            retenus.append(s)
            deja.add(s["texte"])

    anciens = [s for s in souvenirs if s["texte"] not in deja]
    if anciens and len(question.split()) >= 3:
        try:
            with VERROU_VEC_MEM:
                if _cache_vec_memoire is None:
                    charge = lire_json(FICHIER_INDEX_MEMOIRE, {})
                    _cache_vec_memoire = charge if isinstance(charge, dict) else {}
                modifie = False
                actifs_set = {s["texte"] for s in souvenirs}
                for k in list(_cache_vec_memoire.keys()):
                    if k not in actifs_set:
                        del _cache_vec_memoire[k]
                        modifie = True
                for s in anciens:
                    if s["texte"] not in _cache_vec_memoire:
                        vec = calculer_embedding(s["texte"], PREFIXE_DOCUMENT)
                        _cache_vec_memoire[s["texte"]] = [round(x, 5) for x in vec]
                        modifie = True
                if modifie:
                    ecrire_json(FICHIER_INDEX_MEMOIRE, _cache_vec_memoire)

                q = np.asarray(calculer_embedding(question, PREFIXE_QUESTION), dtype=np.float32)
                norme_q = np.linalg.norm(q)
                if norme_q > 0:
                    q_norm = q / norme_q
                    scores = []
                    for s in anciens:
                        v = np.asarray(_cache_vec_memoire[s["texte"]], dtype=np.float32)
                        nv = np.linalg.norm(v)
                        if nv > 0 and v.shape == q_norm.shape:
                            sim = float(np.dot(v / nv, q_norm))
                            if sim >= SEUIL_RAG_MEMOIRE:
                                scores.append((sim, s))
                    scores.sort(key=lambda x: x[0], reverse=True)
                    for _, s in scores[:MAX_SOUVENIRS_SEMANTIQUES]:
                        retenus.append(s)
                        deja.add(s["texte"])
            print(f"🧠 Mémoire optimisée : {len(retenus)}/{len(souvenirs)} souvenirs injectés")
        except Exception as e:
            print(f"⚠️ Repli mémoire classique : {e}")
    return retenus


# ---------------------------------------------------------------------------
# Skills modulaires (Web/Actu, Calcul Python sécurisé, Météo, Applis Windows)
# ---------------------------------------------------------------------------
APPLIS_AUTORISEES = {
    "calculatrice": ("Calculatrice Windows", ["calc.exe"]),
    "bloc-notes": ("Bloc-notes Windows", ["notepad.exe"]),
    "notepad": ("Bloc-notes Windows", ["notepad.exe"]),
    "explorateur": ("Explorateur de fichiers", ["explorer.exe"]),
    "dossier_docs": ("Dossier documents_raphael", ["explorer.exe", os.path.abspath(DOSSIER_DOCS)]),
}

OPS_BINAIRES = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
OPS_UNAIRES = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FONCTIONS_MATH = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow,
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "ceil": math.ceil, "floor": math.floor, "factorial": math.factorial,
    "radians": math.radians, "degrees": math.degrees, "gcd": math.gcd,
}
CONSTANTES_MATH = {"pi": math.pi, "e": math.e, "tau": math.tau}
MOTS_ACTU = ("actualite", "actualites", "actu", "news", "dernier", "derniere", "dernieres",
             "nouvelle", "nouvelles", "recent", "recente", "recentes", "aujourd hui", "2026")

# Pré-filtre ultra-rapide (0 ms) pour n'appeler le routeur LLM que lorsque nécessaire
INDICES_WEB = re.compile(
    r"\b(cherche|recherche|internet|web|google|actualite|actualites|actu|news|recent|recente|recentes|"
    r"derniere|dernieres|nouvelles|prix|cours|bourse|bitcoin|score|match|resultat|resultats|"
    r"sortie|sorti|gagne|vainqueur|president|2025|2026|en ligne)\b"
)
INDICES_METEO = re.compile(
    r"\b(meteo|temperature|degres|pluie|pleut|pleuvoir|neige|soleil|orage|vent|quel temps)\b"
)
INDICES_CALC = re.compile(
    r"(\d\s*[\+\-\*/\^×÷%]\s*\d|\b(calcule|calcul|combien font|combien fait|multiplie|divise|"
    r"racine|pourcent|pour cent|carre|puissance|factorielle|cosinus|sinus)\b)"
)
INDICES_APP = re.compile(
    r"\b(ouvre|ouvrir|lance|lancer|demarre|demarrer)\b.*\b(calculatrice|calculette|bloc notes|notepad|explorateur|dossier|documents)\b"
)

STATUTS_SKILLS = {
    "recherche_web": "Recherche sur le web…",
    "calcul_python": "Calcul Python en cours…",
    "meteo": "Consultation de la météo…",
    "ouvrir_app": "Exécution de l'action système…",
}


def _eval_noeud_math(noeud):
    if isinstance(noeud, ast.Expression):
        return _eval_noeud_math(noeud.body)
    if isinstance(noeud, ast.Constant) and isinstance(noeud.value, (int, float)):
        return noeud.value
    if isinstance(noeud, ast.Name) and noeud.id in CONSTANTES_MATH:
        return CONSTANTES_MATH[noeud.id]
    if isinstance(noeud, ast.UnaryOp) and type(noeud.op) in OPS_UNAIRES:
        return OPS_UNAIRES[type(noeud.op)](_eval_noeud_math(noeud.operand))
    if isinstance(noeud, ast.BinOp) and type(noeud.op) in OPS_BINAIRES:
        gauche = _eval_noeud_math(noeud.left)
        droite = _eval_noeud_math(noeud.right)
        if isinstance(noeud.op, ast.Pow) and abs(droite) > 1000:
            raise ValueError("Exposant trop élevé (limite : 1000).")
        return OPS_BINAIRES[type(noeud.op)](gauche, droite)
    if isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Name) and noeud.func.id in FONCTIONS_MATH:
        args = [_eval_noeud_math(a) for a in noeud.args]
        if noeud.func.id == "factorial" and (not args or args[0] > 1000 or args[0] < 0):
            raise ValueError("Factorielle limitée entre 0 et 1000.")
        return FONCTIONS_MATH[noeud.func.id](*args)
    if isinstance(noeud, (ast.List, ast.Tuple)):
        return [_eval_noeud_math(el) for el in noeud.elts]
    raise ValueError("Expression mathématique non autorisée.")


def skill_calcul_python(expression):
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", ".")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)
    try:
        arbre = ast.parse(expr, mode="eval")
        resultat = _eval_noeud_math(arbre)
        if isinstance(resultat, float) and resultat.is_integer():
            resultat = int(resultat)
        elif isinstance(resultat, float):
            resultat = round(resultat, 6)
        return f"Expression calculée : {expr} = {resultat}"
    except Exception as e:
        return f"Impossible de calculer « {expression} » : {e}"


def skill_recherche_web(requete, mode_actu=False):
    if DDGS is None:
        return "Skill recherche web indisponible : installez le paquet « ddgs » (pip install ddgs)."
    requete = requete.strip()
    if not requete:
        return "Aucune requête de recherche fournie."
    n = normaliser(requete)
    est_actu = mode_actu or any(k in n for k in MOTS_ACTU)
    try:
        ddgs = DDGS()
        resultats = []
        mode_utilise = "web"
        if est_actu:
            try:
                resultats = list(ddgs.news(requete, region="fr-fr", timelimit="m", max_results=4))
                if resultats:
                    mode_utilise = "actualités"
            except Exception as e:
                print(f"⚠️ DDGS.news indisponible ({e}), repli sur text")
        if not resultats:
            timelimit = "m" if est_actu else None
            resultats = list(ddgs.text(requete, region="fr-fr", timelimit=timelimit, max_results=4))
        if not resultats:
            return f"Aucun résultat trouvé sur le web pour « {requete} »."
        lignes = []
        for i, r in enumerate(resultats[:4], 1):
            titre = (r.get("title") or "").strip()
            corps = (r.get("body") or "").strip()
            date_art = (r.get("date") or "")[:10]
            source = (r.get("source") or "").strip()
            meta = " | ".join(x for x in (source, date_art) if x)
            prefixe = f"[{meta}] " if meta else ""
            if titre or corps:
                lignes.append(f"{i}. {prefixe}{titre} : {corps}")
        return f"Résultats ({mode_utilise}) pour « {requete} » (date : {formater_date(datetime.now().date())}) :\n" + "\n".join(lignes)
    except Exception as e:
        print(f"⚠️ Erreur skill recherche_web : {e}")
        return f"Recherche web temporairement indisponible ({type(e).__name__})."


def skill_meteo(ville=""):
    return recuperer_meteo((ville or VILLE_METEO).strip())


def skill_ouvrir_app(nom_app):
    cle = normaliser(nom_app).replace(" ", "_")
    correspondances = {
        "calculatrice": "calculatrice", "calculette": "calculatrice", "calc": "calculatrice",
        "bloc_notes": "bloc-notes", "blocnotes": "bloc-notes", "notepad": "bloc-notes",
        "explorateur": "explorateur", "fichiers": "explorateur", "dossier": "explorateur",
        "dossier_docs": "dossier_docs", "documents": "dossier_docs", "documents_raphael": "dossier_docs",
    }
    cible = correspondances.get(cle)
    if not cible or cible not in APPLIS_AUTORISEES:
        liste = ", ".join(["calculatrice", "bloc-notes", "explorateur", "dossier_docs"])
        return f"Application « {nom_app} » non autorisée. Applications disponibles : {liste}."
    libelle, cmd = APPLIS_AUTORISEES[cible]
    try:
        subprocess.Popen(cmd)
        return f"Action système exécutée : {libelle} ouvert avec succès."
    except Exception as e:
        return f"Impossible d'ouvrir {libelle} : {e}"


REGISTRE_SKILLS = {
    "recherche_web": {
        "fn": skill_recherche_web,
        "cmd": "/web <requête>",
        "desc": "Recherche en temps réel sur Internet et actualités récentes.",
    },
    "calcul_python": {
        "fn": skill_calcul_python,
        "cmd": "/calc <expression>",
        "desc": "Calculatrice Python sécurisée (arithmétique, pourcentages, racines, trigo).",
    },
    "meteo": {
        "fn": skill_meteo,
        "cmd": "/meteo [ville]",
        "desc": f"Météo en direct (par défaut : {VILLE_METEO}).",
    },
    "ouvrir_app": {
        "fn": skill_ouvrir_app,
        "cmd": "/ouvrir <appli>",
        "desc": "Ouvre une appli Windows autorisée (calculatrice, bloc-notes, explorateur, dossier_docs).",
    },
}


def choisir_skill_automatique(message):
    """Pré-filtre instantané (0 ms) puis routeur LLM uniquement si un Skill est probable."""
    n = normaliser(message)
    if not n or message.startswith("/"):
        return None, ""

    # 1. Voie ultra-rapide (0 ms) pour les actions évidentes
    m_app = INDICES_APP.search(n)
    if m_app and len(n.split()) <= 8:
        cible = m_app.group(2)
        if cible in ("calculatrice", "calculette"):
            return "ouvrir_app", "calculatrice"
        if cible in ("bloc notes", "notepad"):
            return "ouvrir_app", "bloc-notes"
        if cible == "documents":
            return "ouvrir_app", "dossier_docs"
        return "ouvrir_app", "explorateur"

    if n in ("meteo", "la meteo", "meteo nancy", "meteo a nancy", "quel temps fait il",
             "quel temps fait il a nancy", "quelle est la meteo", "quelle est la meteo a nancy"):
        return "meteo", VILLE_METEO

    # 2. Pré-filtre : si aucun indice de skill, on saute le routeur (gain de 1,5 à 3 s !)
    if not (INDICES_WEB.search(n) or INDICES_METEO.search(n) or INDICES_CALC.search(message.lower()) or INDICES_CALC.search(n)):
        return None, ""

    # 3. Routeur LLM uniquement quand un indice est détecté
    prompt_routeur = (
        f"Nous sommes le {formater_date(datetime.now().date())}.\n"
        "Tu es un routeur d'outils. Décide si le message de l'utilisateur nécessite UN outil parmi :\n"
        "- \"recherche_web\" : UNIQUEMENT pour l'actualité récente (2025-2026), un prix actuel, un résultat sportif, "
        "une info en temps réel ou si l'utilisateur demande explicitement de chercher sur internet/le web. "
        "arg = requête précise en français (conserve les mots clés comme « actualités » ou l'année si demandés).\n"
        "- \"meteo\" : UNIQUEMENT pour la météo, la température ou la pluie. arg = nom de la ville (ou \"Nancy\" si non précisée).\n"
        "- \"calcul_python\" : UNIQUEMENT pour un calcul numérique précis, un pourcentage ou une expression mathématique. "
        "arg = expression Python valide (ex: \"(1485 * 37) / 12\" ou \"sqrt(144) + 15**2\").\n"
        "- \"ouvrir_app\" : UNIQUEMENT si l'utilisateur demande d'ouvrir/lancer une application locale "
        "(arg parmi : \"calculatrice\", \"bloc-notes\", \"explorateur\", \"dossier_docs\").\n"
        "- \"aucun\" : pour tout le reste (discussion normale, salutations, conseils, culture générale stable, "
        "questions sur la mémoire personnelle, rédaction, code, documents locaux).\n"
        "Réponds UNIQUEMENT en JSON strict : {\"skill\": \"...\", \"arg\": \"...\"}"
    )
    payload = {
        "model": MODELE_EXTRACTION,
        "messages": [
            {"role": "system", "content": prompt_routeur},
            {"role": "user", "content": message},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": KEEP_ALIVE_OLLAMA,
        "options": {"temperature": 0.0, "num_predict": 60, "num_ctx": NUM_CTX_EXTRACTION},
    }
    try:
        res = SESSION_OLLAMA.post(URL_OLLAMA, json=payload, timeout=(DELAI_CONNEXION, 20))
        res.raise_for_status()
        brut = res.json()["message"]["content"].strip()
        data = json.loads(brut)
        nom = str(data.get("skill", "aucun")).strip().lower()
        arg = str(data.get("arg", "")).strip()
        if nom in REGISTRE_SKILLS:
            return nom, arg
    except Exception as e:
        print(f"⚠️ Routeur skills ignoré : {e}")
    return None, ""


# ---------------------------------------------------------------------------
# Briefing du matin (Météo Open-Meteo + Échéances + Documents récents)
# ---------------------------------------------------------------------------
def briefing_fait_aujourd_hui():
    etat = lire_json(FICHIER_ETAT_BRIEFING, {})
    return isinstance(etat, dict) and etat.get("derniere_date") == datetime.now().strftime("%Y-%m-%d")


def marquer_briefing_fait():
    with VERROU:
        ecrire_json(FICHIER_ETAT_BRIEFING, {
            "derniere_date": datetime.now().strftime("%Y-%m-%d"),
            "heure": datetime.now().strftime("%H:%M"),
        })


def est_commande_briefing(message):
    n = normaliser(message)
    if message.strip().lower() == "/briefing":
        return True
    mots = n.split()
    if len(mots) <= 7 and (
        "briefing" in mots
        or "point du matin" in n
        or "resume du matin" in n
        or "resume de la journee" in n
    ):
        return True
    return False


def recuperer_meteo(ville=VILLE_METEO):
    """Récupère la météo du jour via Open-Meteo (gratuit, sans clé API, repli propre si hors ligne)."""
    try:
        if normaliser(ville) == "nancy":
            lat, lon, nom_ville = COORDONNEES_DEFAUT[0], COORDONNEES_DEFAUT[1], "Nancy"
        else:
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": ville, "count": 1, "language": "fr", "format": "json"},
                timeout=4,
            )
            geo.raise_for_status()
            resultats = geo.json().get("results") or []
            if not resultats:
                return f"Météo indisponible (ville « {ville} » introuvable)."
            lat, lon, nom_ville = resultats[0]["latitude"], resultats[0]["longitude"], resultats[0]["name"]

        res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "timezone": "Europe/Paris",
                "forecast_days": 1,
            },
            timeout=5,
        )
        res.raise_for_status()
        data = res.json()
        cur = data.get("current", {})
        day = data.get("daily", {})

        temp = round(cur.get("temperature_2m", 0))
        ressenti = round(cur.get("apparent_temperature", temp))
        vent = round(cur.get("wind_speed_10m", 0))
        etat_actuel = CODES_METEO.get(cur.get("weather_code"), "conditions variables")

        t_min = round((day.get("temperature_2m_min") or [temp])[0])
        t_max = round((day.get("temperature_2m_max") or [temp])[0])
        pluie = (day.get("precipitation_probability_max") or [0])[0]

        print(f"🌤️ Météo {nom_ville} récupérée : {temp}°C, {etat_actuel}")
        return (
            f"À {nom_ville} : actuellement {temp} degrés (ressenti {ressenti} degrés), {etat_actuel}, "
            f"vent {vent} kilomètres par heure. Prévisions du jour : minimum {t_min} degrés, "
            f"maximum {t_max} degrés, risque de précipitations de {pluie} pour cent."
        )
    except Exception as e:
        print(f"⚠️ Météo indisponible : {e}")
        return f"Météo de {ville} indisponible (pas de connexion internet)."


def lister_documents_recents(jours=7):
    if not os.path.isdir(DOSSIER_DOCS):
        return []
    seuil = time.time() - jours * 86400
    recents = []
    for nom in os.listdir(DOSSIER_DOCS):
        chemin = os.path.join(DOSSIER_DOCS, nom)
        if os.path.isfile(chemin) and os.path.splitext(nom)[1].lower() in EXTENSIONS_INDEXABLES:
            mtime = os.path.getmtime(chemin)
            if mtime >= seuil:
                recents.append((mtime, nom))
    recents.sort(reverse=True)
    return [nom for _, nom in recents[:5]]


def construire_messages_briefing():
    maintenant = datetime.now()
    aujourd_hui = maintenant.date()
    meteo = recuperer_meteo(VILLE_METEO)
    souvenirs = charger_memoire()

    echeances = []
    autres_memoires = []
    for s in souvenirs:
        exp = s.get("expiration")
        if exp:
            try:
                d_exp = datetime.strptime(exp, "%Y-%m-%d").date()
                ecart = (d_exp - aujourd_hui).days
                if ecart == 0:
                    delai = "AUJOURD'HUI"
                elif ecart == 1:
                    delai = "DEMAIN"
                else:
                    delai = f"dans {ecart} jours (le {date_lisible(exp)})"
                echeances.append((ecart, f"- {s['texte']} [{delai}]"))
            except ValueError:
                autres_memoires.append(f"- {s['texte']}")
        else:
            autres_memoires.append(f"- {s['texte']}")

    echeances.sort(key=lambda x: x[0])
    bloc_echeances = "\n".join(txt for _, txt in echeances) if echeances else "(Aucune échéance datée)"
    bloc_memoire = "\n".join(autres_memoires[-15:]) if autres_memoires else "(Aucune autre donnée)"

    docs_recents = lister_documents_recents(jours=7)
    nb_docs_total = len(RESUME_INDEX)
    if docs_recents:
        bloc_docs = f"{len(docs_recents)} document(s) ajouté(s) ces 7 derniers jours : " + ", ".join(docs_recents) + f" (total indexé : {nb_docs_total})."
    else:
        bloc_docs = f"Aucun nouveau document cette semaine (total indexé : {nb_docs_total})."

    heure = maintenant.hour
    moment = "du matin" if heure < 12 else ("de l'après-midi" if heure < 18 else "du soir")

    prompt_systeme = (
        f"{IDENTITE}\n\n"
        "MISSION SPÉCIALE : Rédige un briefing vocal oral fluide et naturel, destiné à être lu à voix haute.\n"
        "RÈGLES DU BRIEFING :\n"
        "- Commence OBLIGATOIREMENT par « Annonce. » suivi d'une brève salutation adaptée au moment de la journée pour Maître.\n"
        "- Donne la date du jour, puis résume brièvement la météo (en une phrase claire avec un conseil pratique si besoin).\n"
        "- Signale UNIQUEMENT les échéances, examens, rendez-vous ou tâches à faire. "
        "IGNORE totalement les faits généraux permanents (équipement, matériel, préférences).\n"
        "- Mentionne les documents récents uniquement s'il y en a de nouveaux cette semaine.\n"
        "- N'utilise AUCUNE liste à puces, AUCUN tiret, AUCUN astérisque ni formatage Markdown : écris uniquement des phrases fluides.\n"
        "- Utilise un français naturel et idiomatique (évite les traductions littérales comme « habillage »).\n"
        "- Reste synthétique : 4 à 6 phrases maximum au total.\n"
        "- N'invente aucune information qui n'est pas dans les données ci-dessous."
    )

    donnees = (
        f"DONNÉES POUR LE BRIEFING ({moment.upper()}) :\n"
        f"- Date et heure : {formater_date(aujourd_hui)}, {maintenant:%H:%M}\n"
        f"- Météo : {meteo}\n"
        f"- Échéances datées à venir :\n{bloc_echeances}\n"
        f"- Autres éléments en mémoire (ne retiens que les examens, rendez-vous ou tâches à faire) :\n{bloc_memoire}\n"
        f"- Base documentaire : {bloc_docs}"
    )

    return [
        {"role": "system", "content": prompt_systeme},
        {"role": "user", "content": f"Fais-moi mon briefing {moment}.\n\n{donnees}"},
    ]


# ---------------------------------------------------------------------------
# Base documentaire & embeddings (RAG sémantique)
# ---------------------------------------------------------------------------
def lire_fichier_bytes(nom_fichier, contenu_bytes, limite=None):
    ext = os.path.splitext(nom_fichier)[1].lower()
    try:
        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(contenu_bytes))
            texte = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            texte = contenu_bytes.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"[Erreur de lecture : {e}]"
    texte = texte.strip()
    return texte[:limite] if limite else texte


def decouper_en_morceaux(texte, taille=800, chevauchement=150):
    texte = re.sub(r"\n{3,}", "\n\n", texte).strip()
    if len(texte) <= taille:
        return [texte] if texte else []
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = debut + taille
        if fin < len(texte):
            coupure = max(texte.rfind("\n", debut + taille // 2, fin), texte.rfind(". ", debut + taille // 2, fin))
            if coupure != -1:
                fin = coupure + 1
        morceau = texte[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)
        if fin >= len(texte):
            break
        debut = max(debut + 1, fin - chevauchement)
    return morceaux


def calculer_embedding(texte, prefixe=""):
    res = SESSION_OLLAMA.post(
        URL_OLLAMA_EMBED,
        json={"model": MODELE_EMBEDDINGS, "prompt": prefixe + texte, "keep_alive": KEEP_ALIVE_OLLAMA},
        timeout=(DELAI_CONNEXION, 60),
    )
    res.raise_for_status()
    return res.json()["embedding"]


VERROU_INDEX = threading.Lock()
_index_disque = None
INDEX_ACTIF = None
RESUME_INDEX = {}
ECHECS_INDEX = {}
ETAT_INDEXATION = {"en_cours": False, "fichier": None}


def reconstruire_index_actif():
    global INDEX_ACTIF, RESUME_INDEX
    vecteurs, meta = [], []
    for nom, contenu in _index_disque.items():
        for item in contenu.get("morceaux", []):
            vecteurs.append(item["vecteur"])
            meta.append((nom, item["texte"]))
    RESUME_INDEX = {nom: len(c.get("morceaux", [])) for nom, c in _index_disque.items()}
    if not vecteurs:
        INDEX_ACTIF = None
        return
    matrice = np.asarray(vecteurs, dtype=np.float32)
    normes = np.linalg.norm(matrice, axis=1, keepdims=True)
    normes[normes == 0] = 1.0
    INDEX_ACTIF = (matrice / normes, meta)


def _enregistrer_index():
    ecrire_json(FICHIER_INDEX_DOCS, _index_disque)
    reconstruire_index_actif()


def synchroniser_index_documents():
    """Indexe les fichiers nouveaux ou modifiés, oublie ceux qui ont disparu. Appelée en arrière-plan."""
    global _index_disque
    if not os.path.isdir(DOSSIER_DOCS):
        return
    with VERROU_INDEX:
        if _index_disque is None:
            charge = lire_json(FICHIER_INDEX_DOCS, {})
            _index_disque = charge if isinstance(charge, dict) else {}
            reconstruire_index_actif()

        presents = {}
        for nom in os.listdir(DOSSIER_DOCS):
            chemin = os.path.join(DOSSIER_DOCS, nom)
            if os.path.isfile(chemin) and os.path.splitext(nom)[1].lower() in EXTENSIONS_INDEXABLES:
                presents[nom] = os.path.getmtime(chemin)

        disparus = [nom for nom in _index_disque if nom not in presents]
        for nom in disparus:
            del _index_disque[nom]
        if disparus:
            _enregistrer_index()

        for nom, mtime in presents.items():
            if nom in _index_disque and _index_disque[nom].get("mtime") == mtime:
                continue
            echec = ECHECS_INDEX.get(nom)
            if echec and echec[0] == mtime and time.time() - echec[1] < DELAI_NOUVEL_ESSAI:
                continue
            ETAT_INDEXATION.update(en_cours=True, fichier=nom)
            try:
                with open(os.path.join(DOSSIER_DOCS, nom), "rb") as f:
                    texte = lire_fichier_bytes(nom, f.read())
                if texte.startswith("[Erreur de lecture"):
                    raise RuntimeError(texte)
                entrees = []
                for morceau in decouper_en_morceaux(texte):
                    vec = calculer_embedding(morceau, PREFIXE_DOCUMENT)
                    entrees.append({"texte": morceau, "vecteur": [round(x, 5) for x in vec]})
                _index_disque[nom] = {"mtime": mtime, "morceaux": entrees}
                ECHECS_INDEX.pop(nom, None)
                _enregistrer_index()
                print(f"📚 Document indexé : {nom} ({len(entrees)} extraits)")
            except Exception as e:
                ECHECS_INDEX[nom] = (mtime, time.time())
                print(f"⚠️ Impossible d'indexer {nom} : {e}")
            finally:
                ETAT_INDEXATION.update(en_cours=False, fichier=None)


def surveiller_documents():
    while True:
        try:
            synchroniser_index_documents()
        except Exception as e:
            print("⚠️ Erreur de surveillance des documents :", e)
        time.sleep(INTERVALLE_SURVEILLANCE)


def rechercher_dans_documents_locaux(question, max_extraits=3, seuil_score=SEUIL_RAG):
    actif = INDEX_ACTIF
    if actif is None or len(question.split()) < 4:
        return ""
    try:
        matrice, meta = actif
        q = np.asarray(calculer_embedding(question, PREFIXE_QUESTION), dtype=np.float32)
        norme = np.linalg.norm(q)
        if norme == 0 or q.shape[0] != matrice.shape[1]:
            return ""
        scores = matrice @ (q / norme)
        ordre = np.argsort(-scores)[:max_extraits]
        print(f"📚 Recherche documentaire : meilleur score {float(scores[ordre[0]]):.2f} (seuil {seuil_score})")
        retenus = [(float(scores[i]), meta[i]) for i in ordre if scores[i] >= seuil_score]
        return "\n\n".join(
            f"[Source : {nom} | Pertinence : {int(score * 100)}%]\n{extrait}"
            for score, (nom, extrait) in retenus
        )
    except Exception as e:
        print("⚠️ Erreur recherche vectorielle :", e)
        return ""


# ---------------------------------------------------------------------------
# Voix (Chatterbox TTS) & Micro (faster-whisper STT)
# ---------------------------------------------------------------------------
def dates_en_lettres(texte):
    def remplacer(m):
        jour, mois, annee = int(m.group(1)), int(m.group(2)), m.group(3)
        if not 1 <= mois <= 12:
            return m.group(0)
        return f"{'premier' if jour == 1 else jour} {MOIS[mois - 1]} {annee}"
    return re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", remplacer, texte)


def nettoyer_pour_voix(texte):
    """Retire ce qui ne se lit pas à voix haute : URLs, commandes, sources, consignes, émojis, markdown."""
    texte = re.sub(r"```[\s\S]*?```", " code informatique ", texte)
    texte = re.sub(r"https?://\S+", "", texte)
    texte = re.sub(r"\[Source[^\]]*\]", "", texte)
    texte = re.sub(r"\((?:Répondez|tapez)[^)]*\)", "", texte, flags=re.IGNORECASE)
    texte = re.sub(r"\(\s*/[a-z_]+[^)]*\)", "", texte, flags=re.IGNORECASE)
    texte = dates_en_lettres(texte)
    texte = texte.replace("°C", " degrés").replace("°", " degrés")
    texte = texte.replace("km/h", " kilomètres par heure")
    texte = texte.replace("%", " pour cent")
    texte = re.sub(r"[\U00010000-\U0010FFFF☀-➿️]", "", texte)
    texte = re.sub(r"[«»\"*_#`>|<>]", "", texte)
    texte = texte.replace("/", " ")
    texte = re.sub(r"^\s*[-•]\s*", "", texte, flags=re.MULTILINE)
    texte = re.sub(r"([^.!?…:;\s])[ \t]*\n+\s*", r"\1. ", texte)
    texte = re.sub(r"\s+", " ", texte)
    return texte.strip()


def decouper_pour_synthese(texte, limite=220):
    """Découpe le texte en segments courts et fluides pour la synthèse vocale."""
    segments = []
    for phrase in re.split(r"(?<=[.!?…])\s+", texte.strip()):
        phrase = phrase.strip()
        while len(phrase) > limite:
            coupure = max(phrase.rfind(", ", 0, limite), phrase.rfind("; ", 0, limite), phrase.rfind(" ", 0, limite))
            if coupure <= 0:
                coupure = limite - 1
            segments.append(phrase[:coupure + 1].strip())
            phrase = phrase[coupure + 1:].strip()
        if phrase:
            segments.append(phrase)
    fusion = []
    for s in segments:
        if fusion and len(fusion[-1]) < 15 and len(fusion[-1]) + 1 + len(s) <= limite:
            fusion[-1] += " " + s
        else:
            fusion.append(s)
    return fusion


def generer_segment_vocal(segment):
    """La voix est déjà préparée au démarrage : on ne relit pas l'échantillon à chaque phrase."""
    global VOIX_PREPAREE
    options = dict(language_id="fr", exaggeration=EXAGGERATION, cfg_weight=CFG_WEIGHT)
    if VOIX_PREPAREE:
        try:
            return tts_model.generate(segment, **options)
        except Exception as e:
            print(f"⚠️ Voix préparée inutilisable ({e}) : repli sur l'échantillon.")
            VOIX_PREPAREE = False
    return tts_model.generate(segment, audio_prompt_path=FICHIER_VOIX, **options)


def synthetiser_wav(texte):
    global DERNIERE_ACTIVITE_VOIX
    segments = decouper_pour_synthese(texte[:MAX_CARACTERES_TTS], limite=SEGMENT_MAX)
    taux = tts_model.sr
    silence = np.zeros(int(taux * 0.12), dtype=np.float32)
    morceaux = []
    with VERROU_TTS, torch.inference_mode():
        for segment in segments:
            debut = time.time()
            wav = generer_segment_vocal(segment)
            audio = wav.squeeze(0).detach().cpu().numpy().reshape(-1)
            morceaux.append(audio)
            morceaux.append(silence)
            duree_calcul = max(time.time() - debut, 1e-3)
            duree_audio = len(audio) / taux
            DERNIERE_ACTIVITE_VOIX = time.time()
            print(f"🎙️ « {segment[:45]}{'…' if len(segment) > 45 else ''} » {len(segment)} car. -> "
                  f"{duree_audio:.1f} s d'audio calculées en {duree_calcul:.1f} s (x{duree_audio / duree_calcul:.2f} temps réel)")
    if not morceaux:
        raise ValueError("Aucun texte à synthétiser")
    pcm = (np.clip(np.concatenate(morceaux), -1.0, 1.0) * 32767).astype(np.int16)
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(taux)
        w.writeframes(pcm.tobytes())
    wav_brut = tampon.getvalue()
    try:
        return appliquer_effet_bytes(wav_brut)
    except Exception as e:
        print(f"⚠️ Effet vocal ignoré ({e}) : envoi de la voix brute.")
        return wav_brut


def transcrire_audio_bytes(contenu_bytes, extension=".webm"):
    """Transcrit un enregistrement audio du navigateur en texte français via faster-whisper."""
    if stt_model is None:
        raise RuntimeError("Moteur de reconnaissance vocale (faster-whisper) indisponible.")
    chemin_tmp = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as f:
            f.write(contenu_bytes)
            chemin_tmp = f.name
        debut = time.time()
        with VERROU_STT:
            try:
                segments, _ = stt_model.transcribe(
                    chemin_tmp,
                    language="fr",
                    beam_size=1,
                    vad_filter=True,
                    condition_on_previous_text=False,
                )
                texte = " ".join(s.text.strip() for s in segments).strip()
            except Exception:
                segments, _ = stt_model.transcribe(
                    chemin_tmp,
                    language="fr",
                    beam_size=1,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                texte = " ".join(s.text.strip() for s in segments).strip()
        print(f"🎤 Transcrit en {time.time() - debut:.1f} s : « {texte} »")
        return texte
    finally:
        if chemin_tmp and os.path.exists(chemin_tmp):
            try:
                os.remove(chemin_tmp)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Génération (Streaming SSE + Extraction)
# ---------------------------------------------------------------------------
def generer_reponse(messages, modele=MODELE_RAPHAEL, temperature=0.4, max_tokens=600, num_ctx=NUM_CTX):
    payload = {
        "model": modele,
        "messages": messages,
        "stream": False,
        "keep_alive": KEEP_ALIVE_OLLAMA,
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    res = SESSION_OLLAMA.post(URL_OLLAMA, json=payload, timeout=(DELAI_CONNEXION, 180))
    res.raise_for_status()
    return res.json()["message"]["content"].strip()


def appliquer_format(reponse, defaut="Réponse."):
    mot = None
    reste = reponse
    while True:
        m = re.match(r"^\W*(r[ée]ponse|annonce|announce)\b\s*[.:!,;\-–—]*\s*", reste, re.IGNORECASE)
        if not m:
            break
        if mot is None:
            mot = "Annonce." if m.group(1).lower().startswith("ann") else "Réponse."
        reste = reste[m.end():]
    return f"{mot or defaut} {reste}".strip()


def generer_reponse_stream(messages, modele=MODELE_RAPHAEL, temperature=0.4, max_tokens=600, num_ctx=NUM_CTX, prefixe_defaut="Réponse."):
    payload = {
        "model": modele,
        "messages": messages,
        "stream": True,
        "keep_alive": KEEP_ALIVE_OLLAMA,
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    with SESSION_OLLAMA.post(URL_OLLAMA, json=payload, stream=True, timeout=(DELAI_CONNEXION, 180)) as res:
        res.raise_for_status()
        tampon = ""
        prefixe_valide = False
        for ligne in res.iter_lines():
            if not ligne:
                continue
            data = json.loads(ligne.decode("utf-8"))
            if data.get("error"):
                raise RuntimeError(f"Ollama : {data['error']}")
            morceau = data.get("message", {}).get("content", "")
            if not prefixe_valide:
                tampon += morceau
                if len(tampon) >= 20 or data.get("done"):
                    prefixe_valide = True
                    yield appliquer_format(tampon, defaut=prefixe_defaut)
            elif morceau:
                yield morceau
        if not prefixe_valide and tampon:
            yield appliquer_format(tampon, defaut=prefixe_defaut)


def detecter_candidat_memoire(message_utilisateur, calib):
    if len(message_utilisateur.split()) < 4 or message_utilisateur.startswith("/"):
        return None
    ex_oui = ", ".join(calib["exemples_oui"][-3:]) or "aucun encore"
    ex_non = ", ".join(calib["exemples_non"][-3:]) or "aucun encore"
    messages = [
        {
            "role": "system",
            "content": (
                "Tu dois résumer en 1 phrase courte (à la 3e personne : 'L'utilisateur...') "
                "toute information personnelle, événement, examen, projet, tâche ou préférence mentionnée dans le message. "
                "Recopie les dates relatives telles quelles (ex. 'vendredi prochain', 'demain') sans les convertir.\n"
                "Exemples :\n"
                "- 'J'ai un examen de langue arabe vendredi prochain' -> L'utilisateur a un examen de langue arabe vendredi prochain.\n"
                "- 'J'ai un PC fixe et un PC portable' -> L'utilisateur possède un PC fixe et un PC portable.\n"
                "- 'Quelle est la capitale de la France ?' -> AUCUN\n"
                "- 'Résume-moi ce texte' -> AUCUN\n"
                f"Types validés par l'utilisateur : [{ex_oui}]. "
                f"Types refusés par l'utilisateur : [{ex_non}]. "
                "Réponds AUCUN uniquement si le message ne contient aucune info sur l'utilisateur."
            ),
        },
        {"role": "user", "content": message_utilisateur},
    ]
    try:
        res = generer_reponse(messages, modele=MODELE_EXTRACTION, temperature=0.0, max_tokens=60, num_ctx=NUM_CTX_EXTRACTION)
        print("🔍 Extraction mémoire :", res)
        premiere_ligne = res.splitlines()[0] if res else ""
        n = normaliser(premiere_ligne)
        if len(premiere_ligne) < 5 or n.startswith("aucun") or (len(premiere_ligne) < 20 and "aucun" in n.split()):
            return None
        return premiere_ligne.strip(" \"'.«»")[:240]
    except Exception as e:
        print("⚠️ Erreur extraction :", e)
        return None


def construire_prompt_systeme(contenu_fichier="", extraits_locaux="", resultat_skill="", question=""):
    souvenirs = selectionner_souvenirs_pertinents(question)
    liste_souvenirs = "\n".join(f"- {s['texte']}" for s in souvenirs) if souvenirs else "(Aucune donnée enregistrée)"
    prompt = (
        f"{IDENTITE}\n\n"
        f"Nous sommes le {formater_date(datetime.now().date())}, il est {datetime.now():%H:%M}.\n\n"
        f"MÉMOIRE PERSISTANTE SUR L'UTILISATEUR :\n{liste_souvenirs}"
    )
    if resultat_skill:
        prompt += (
            "\n\nRÉSULTAT D'UN SKILL EXÉCUTÉ EN TEMPS RÉEL POUR CETTE DEMANDE "
            "(Appuie-toi EXCLUSIVEMENT sur ces résultats récents pour répondre en français naturel, sans citer d'URL ni inventer) :\n"
            f"---\n{resultat_skill}\n---"
        )
    if extraits_locaux:
        prompt += (
            "\n\nEXTRAITS PERTINENTS TROUVÉS DANS TA BASE DOCUMENTAIRE LOCALE "
            "(Utilise-les prioritairement pour répondre et cite le nom du document source) :\n"
            f"---\n{extraits_locaux}\n---"
        )
    if contenu_fichier:
        prompt += f"\n\nDOCUMENT JOINT À CE MESSAGE :\n---\n{contenu_fichier}\n---"
    return prompt


def nettoyer_historique(brut):
    try:
        hist = json.loads(brut)
    except json.JSONDecodeError:
        return []
    if not isinstance(hist, list):
        return []
    propre = [
        {"role": m["role"], "content": m["content"]}
        for m in hist
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]
    garde, total = [], 0
    for m in reversed(propre[-16:]):
        total += len(m["content"])
        if total > MAX_CARACTERES_HISTORIQUE and garde:
            break
        garde.append(m)
    return list(reversed(garde))


# ---------------------------------------------------------------------------
# Validation de la mémoire & Échauffements
# ---------------------------------------------------------------------------
MOTS_OUI = {"oui", "retiens", "ok", "garde", "carrement", "yes", "ouais"}
MOTS_NON = {"non", "oublie", "efface", "jamais"}


def interpreter_validation(message):
    n = normaliser(message)
    mots = n.split()
    if not mots or len(mots) > 6:
        return None
    if "temporaire" in mots or "temporairement" in mots or "moment" in mots:
        return "temporaire"
    if "plus tard" in n or mots == ["tard"]:
        return "plus_tard"
    if any(m in MOTS_NON for m in mots) or "pas besoin" in n:
        return "non"
    if any(m in MOTS_OUI for m in mots) or "d accord" in n:
        return "oui"
    return None


def traiter_validation(calib, message):
    candidat = calib["en_attente"]
    choix = interpreter_validation(message)
    calib["en_attente"] = None
    if choix is None:
        return None

    if choix == "oui":
        exp = deduire_expiration(candidat)
        if exp:
            ajouter_souvenir(candidat, "evenement", expiration=exp)
            detail = f"Information archivée jusqu'au {date_lisible(exp)}, puis effacée automatiquement"
        else:
            ajouter_souvenir(candidat, "permanent")
            detail = "Information archivée de façon permanente"
        calib["exemples_oui"].append(candidat)
        calib["validations"] += 1
        return f"Annonce. {detail} : « {candidat} » ({calib['validations']}/{SEUIL_AUTONOMIE} calibrages)."

    if choix == "temporaire":
        ajouter_souvenir(candidat, "temporaire", jours=7)
        calib["exemples_oui"].append(candidat)
        calib["validations"] += 1
        return f"Annonce. Information conservée temporairement pour 7 jours : « {candidat} » ({calib['validations']}/{SEUIL_AUTONOMIE} calibrages)."

    if choix == "plus_tard":
        ajouter_souvenir(candidat, "temporaire", jours=30)
        calib["validations"] += 1
        return f"Annonce. Information mise en réserve pour 30 jours : « {candidat} »."

    calib["exemples_non"].append(candidat)
    calib["validations"] += 1
    return f"Annonce. Donnée ignorée. J'ajuste mes critères de filtrage ({calib['validations']}/{SEUIL_AUTONOMIE} calibrages)."


def echauffer_voix():
    """Initialise CUDA pour la voix au démarrage pour éviter la lenteur sur la première phrase."""
    debut = time.time()
    try:
        synthetiser_wav("Initialisation de la voix de Raphaël.")
        print(f"🎙️ Voix prête (échauffement en {time.time() - debut:.1f} s | cfg_weight={CFG_WEIGHT})")
    except Exception as e:
        print(f"⚠️ Échauffement de la voix impossible : {e}")


def echauffer_cerveau():
    """Précharge qwen2.5:7b en VRAM en tâche de fond dès le lancement du serveur."""
    debut = time.time()
    try:
        generer_reponse(
            [{"role": "user", "content": "ok"}],
            modele=MODELE_RAPHAEL,
            temperature=0.0,
            max_tokens=1,
            num_ctx=NUM_CTX,
        )
        print(f"🧠 Cerveau {MODELE_RAPHAEL} préchargé en VRAM ({time.time() - debut:.1f} s)")
    except Exception as e:
        print(f"⚠️ Préchargement du cerveau ignoré : {e}")


def attendre_voix_inactive(delai_calme=4.0, attente_max=90.0):
    """L'extraction mémoire attend que la voix se soit tue pour éviter tout conflit GPU."""
    debut = time.time()
    while time.time() - debut < attente_max:
        if not VERROU_TTS.locked() and time.time() - DERNIERE_ACTIVITE_VOIX > delai_calme:
            return
        time.sleep(0.5)


def analyser_message_en_arriere_plan(message):
    try:
        with VERROU:
            calib = charger_calibrage()
            if calib["en_attente"] or calib["proposition"]:
                return
        attendre_voix_inactive()
        candidat = detecter_candidat_memoire(message, calib)
        if not candidat:
            return
        candidat = annoter_candidat(candidat, message)
        with VERROU:
            calib = charger_calibrage()
            if any(candidat.lower() == s["texte"].lower() for s in charger_memoire()):
                return
            if calib["validations"] >= SEUIL_AUTONOMIE:
                exp = deduire_expiration(candidat)
                if ajouter_souvenir(candidat, "evenement" if exp else "permanent", expiration=exp):
                    calib["a_annoncer"].append(candidat)
            elif not calib["en_attente"] and not calib["proposition"]:
                calib["proposition"] = candidat
            sauver_calibrage(calib)
    except Exception as e:
        print("⚠️ Erreur analyse en arrière-plan :", e)


def completer_avec_notifications(reponse):
    with VERROU:
        calib = charger_calibrage()
        morceaux = []
        for texte in calib["a_annoncer"]:
            morceaux.append(
                f"Annonce. J'ai archivé de ma propre initiative : « {texte} » "
                "(tapez /memoire puis /oublie <numéro> pour l'annuler)."
            )
        calib["a_annoncer"] = []
        if calib["proposition"] and not calib["en_attente"]:
            calib["en_attente"] = calib["proposition"]
            calib["proposition"] = None
            morceaux.append(
                f"Annonce. À propos de votre message précédent, dois-je retenir cette information : « {calib['en_attente']} » ? "
                "(Répondez : Oui / Temporaire / Plus tard / Non)"
            )
        if morceaux:
            sauver_calibrage(calib)
    return reponse + ("\n\n" + "\n\n".join(morceaux) if morceaux else "")


# ---------------------------------------------------------------------------
# Serveur
# ---------------------------------------------------------------------------
app = FastAPI()


def verifier_ollama():
    """Vérifie qu'Ollama répond et que les modèles nécessaires sont installés."""
    etat = {"ollama": False, "modeles_manquants": []}
    try:
        res = SESSION_OLLAMA.get(URL_OLLAMA_TAGS, timeout=(DELAI_CONNEXION, 5))
        res.raise_for_status()
        presents = {m.get("name", "") for m in res.json().get("models", [])}
        etat["ollama"] = True
        a_verifier = list(dict.fromkeys([MODELE_RAPHAEL, MODELE_EXTRACTION, MODELE_EMBEDDINGS]))
        for nom in a_verifier:
            if nom not in presents and f"{nom}:latest" not in presents:
                etat["modeles_manquants"].append(nom)
    except Exception:
        pass
    return etat


def commande_modele(nom):
    return f"ollama pull {nom}"


COMPAT_JSON = (
    "<script>/* Mode compatibilité */(function(){var f=window.fetch;window.fetch=function(u,o){"
    "if(u==='/chat'){o=Object.assign({},o||{});o.headers=Object.assign({},o.headers||{},{'Accept':'application/json'});}"
    "return f.call(this,u,o);};})();</script>"
)


def interface_obsolete(html):
    return "/chat" in html and "getReader" not in html


@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html", encoding="utf-8") as f:
        html = f.read()
    if interface_obsolete(html):
        print("⚠️ index.html est une ANCIENNE version : mode compatibilité activé.")
        html = re.sub(r"<head[^>]*>", lambda m: m.group(0) + COMPAT_JSON, html, count=1, flags=re.IGNORECASE)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/sante")
def sante():
    etat = verifier_ollama()
    etat.update(
        modele=MODELE_RAPHAEL,
        ville_meteo=VILLE_METEO,
        briefing_fait_aujourd_hui=briefing_fait_aujourd_hui(),
        skills=list(REGISTRE_SKILLS.keys()),
        web_pret=DDGS is not None,
        voix_preparee=VOIX_PREPAREE,
        stt_pret=stt_model is not None,
        documents=len(RESUME_INDEX),
        indexation_en_cours=ETAT_INDEXATION["en_cours"],
    )
    return JSONResponse(etat, headers={"Cache-Control": "no-store"})


@app.get("/briefing")
def briefing_direct():
    messages_briefing = construire_messages_briefing()
    texte = appliquer_format(
        generer_reponse(messages_briefing, temperature=0.35, max_tokens=320),
        defaut="Annonce.",
    )
    marquer_briefing_fait()
    return JSONResponse({"reponse": texte}, headers={"Cache-Control": "no-store"})


@app.post("/stt")
def stt(audio: UploadFile = File(...)):
    if stt_model is None:
        return JSONResponse({"erreur": "Reconnaissance vocale non disponible."}, status_code=503)
    try:
        contenu = audio.file.read()
        if not contenu:
            return JSONResponse({"texte": ""})
        ext = os.path.splitext(audio.filename or "voix.webm")[1] or ".webm"
        texte = transcrire_audio_bytes(contenu, extension=ext)
        return JSONResponse({"texte": texte})
    except Exception as e:
        print("⚠️ Erreur transcription micro :", e)
        return JSONResponse({"erreur": str(e)}, status_code=500)


@app.post("/tts")
def tts(texte: str = Form("")):
    propre = nettoyer_pour_voix(texte)
    if not propre:
        return Response(status_code=204)
    try:
        wav = synthetiser_wav(propre)
    except Exception as e:
        print("⚠️ Erreur synthèse vocale :", e)
        return Response(content=f"Erreur de synthèse : {e}", status_code=500)
    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/chat")
def chat(
    request: Request,
    message: str = Form(""),
    historique: str = Form("[]"),
    fichier: UploadFile = File(None),
):
    msg_brut = message.strip()
    msg_clean = msg_brut
    accept = request.headers.get("accept", "")
    veut_sse = not ("application/json" in accept and "text/event-stream" not in accept)

    def sse(payload_dict):
        return f"data: {json.dumps(payload_dict, ensure_ascii=False)}\n\n"

    def reponse_instantanee(texte):
        if not veut_sse:
            return JSONResponse({"reponse": texte})
        def gen():
            yield sse({"token": texte})
            yield sse({"done": True, "reponse": texte})
        return StreamingResponse(gen(), media_type="text/event-stream", headers=ENTETES_SSE)

    try:
        # Lire le fichier joint AVANT le début du flux SSE (FastAPI ferme l'UploadFile après le return)
        contenu_doc = ""
        nom_fichier = ""
        if fichier and fichier.filename:
            nom_fichier = fichier.filename
            data = fichier.file.read()
            contenu_doc = lire_fichier_bytes(nom_fichier, data, limite=12000)
            if not msg_clean:
                msg_clean = f"Analyse et résume le document joint : {nom_fichier}"

        est_briefing = (not nom_fichier) and est_commande_briefing(msg_clean)

        if not est_briefing and not msg_clean.startswith("/"):
            with VERROU:
                calib = charger_calibrage()
                if calib["en_attente"]:
                    reponse_validation = traiter_validation(calib, msg_clean)
                    sauver_calibrage(calib)
                    if reponse_validation:
                        return reponse_instantanee(reponse_validation)

        if msg_clean == "/skills":
            lignes = [f"- **{nom}** (`{info['cmd']}`) : {info['desc']}" for nom, info in REGISTRE_SKILLS.items()]
            statut_web = "actif" if DDGS is not None else "inactif (pip install ddgs requis)"
            return reponse_instantanee(
                f"Annonce. Voici mes compétences modulaires actives, Maître (web : {statut_web}) :\n\n"
                + "\n".join(lignes)
                + "\n\nElles se déclenchent automatiquement selon vos demandes, ou directement via leur commande."
            )

        if msg_clean == "/memoire":
            souvenirs = charger_memoire()
            if not souvenirs:
                return reponse_instantanee("Annonce. Ma base mémorielle est actuellement vierge.")
            lignes = [
                f"{i}. {s['texte']}" + (f" [Expire le {date_lisible(s['expiration'])}]" if s.get("expiration") else " [Permanent]")
                for i, s in enumerate(souvenirs, 1)
            ]
            return reponse_instantanee("Annonce. Voici les données enregistrées :\n\n" + "\n".join(lignes))

        if msg_clean == "/docs":
            resume = RESUME_INDEX
            if not resume and not ETAT_INDEXATION["en_cours"]:
                return reponse_instantanee(f"Annonce. Aucun document indexé. Déposez des fichiers .pdf, .txt, .md ou .csv dans le dossier « {DOSSIER_DOCS} », Maître.")
            lignes = [f"- {nom} ({nb} extraits indexés)" if nb else f"- {nom} (aucun texte extrait : PDF scanné ?)" for nom, nb in resume.items()]
            if ETAT_INDEXATION["en_cours"]:
                lignes.append(f"\nIndexation en cours : {ETAT_INDEXATION['fichier']}…")
            return reponse_instantanee("Annonce. Voici les documents de votre base locale :\n\n" + "\n".join(lignes))

        if msg_clean.startswith("/oublie"):
            with VERROU:
                souvenirs = charger_memoire()
                parts = msg_clean.split()
                if len(parts) != 2 or not parts[1].isdigit() or not 1 <= int(parts[1]) <= len(souvenirs):
                    return reponse_instantanee("Annonce. Numéro invalide. Tapez /memoire pour afficher la liste numérotée.")
                suppr = souvenirs.pop(int(parts[1]) - 1)
                sauver_memoire(souvenirs)
            return reponse_instantanee(f"Annonce. Donnée supprimée : « {suppr['texte']} ».")

        if msg_clean.startswith("/retiens "):
            texte = annoter_candidat(msg_clean[len("/retiens "):].strip(), msg_clean)
            exp = deduire_expiration(texte)
            if ajouter_souvenir(texte, "evenement" if exp else "permanent", expiration=exp):
                return reponse_instantanee(f"Annonce. Information archivée : « {texte} ».")
            return reponse_instantanee("Annonce. Cette information figure déjà dans ma mémoire.")

        hist_propre = nettoyer_historique(historique)

        def evenements():
            texte_complet = ""
            skill_nom = None

            def echec(texte_erreur):
                sep = "\n\n" if texte_complet else ""
                return [{"token": sep + texte_erreur},
                        {"done": True, "reponse": texte_complet + sep + texte_erreur}]

            t_debut = time.time()
            try:
                if est_briefing:
                    yield {"status": f"Récupération de la météo ({VILLE_METEO}) et de vos échéances…"}
                    print(f"🌅 Préparation du briefing ({VILLE_METEO})...")
                    messages_llm = construire_messages_briefing()
                    prefixe_defaut = "Annonce."
                    temp_gen = 0.35
                    max_tok = 320
                else:
                    resultat_skill = ""
                    skill_arg = ""
                    if msg_clean.startswith("/web "):
                        skill_nom, skill_arg = "recherche_web", msg_clean[5:].strip()
                    elif msg_clean.startswith("/calc "):
                        skill_nom, skill_arg = "calcul_python", msg_clean[6:].strip()
                    elif msg_clean == "/meteo" or msg_clean.startswith("/meteo "):
                        skill_nom, skill_arg = "meteo", msg_clean[6:].strip() or VILLE_METEO
                    elif msg_clean.startswith("/ouvrir "):
                        skill_nom, skill_arg = "ouvrir_app", msg_clean[8:].strip()
                    elif not nom_fichier:
                        skill_nom, skill_arg = choisir_skill_automatique(msg_clean)

                    if skill_nom:
                        yield {"status": STATUTS_SKILLS.get(skill_nom, "Exécution d'un skill…")}
                        print(f"🛠️ Skill déclenché : {skill_nom} ({skill_arg!r})")
                        if skill_nom == "recherche_web":
                            n_msg = normaliser(msg_clean)
                            mode_actu = any(k in n_msg for k in MOTS_ACTU)
                            resultat_skill = skill_recherche_web(skill_arg, mode_actu=mode_actu)
                        else:
                            resultat_skill = REGISTRE_SKILLS[skill_nom]["fn"](skill_arg)
                        print(f"🛠️ Résultat skill : {resultat_skill[:160]}{'…' if len(resultat_skill) > 160 else ''}")

                    extraits_locaux = ""
                    if msg_brut and not skill_nom and INDEX_ACTIF is not None and len(msg_clean.split()) >= 4:
                        yield {"status": "Consultation de vos documents locaux…"}
                        extraits_locaux = rechercher_dans_documents_locaux(msg_clean)

                    yield {"status": "Formulation de la réponse…"}
                    messages_llm = [{
                        "role": "system",
                        "content": construire_prompt_systeme(contenu_doc, extraits_locaux, resultat_skill, question=msg_clean),
                    }]
                    messages_llm += hist_propre
                    messages_llm.append({"role": "user", "content": msg_clean})
                    prefixe_defaut = "Annonce." if skill_nom == "ouvrir_app" else "Réponse."
                    temp_gen = 0.3 if skill_nom else 0.4
                    max_tok = 600

                for token in generer_reponse_stream(
                    messages_llm,
                    temperature=temp_gen,
                    max_tokens=max_tok,
                    prefixe_defaut=prefixe_defaut,
                ):
                    if not texte_complet:
                        print(f"⏱️ Premier mot du modèle après {time.time() - t_debut:.2f} s")
                    texte_complet += token
                    yield {"token": token}
                print(f"⏱️ Réponse complète ({len(texte_complet)} caractères) en {time.time() - t_debut:.2f} s")

                if est_briefing:
                    marquer_briefing_fait()
                    final = texte_complet
                else:
                    final = completer_avec_notifications(texte_complet)
                    ajout = final[len(texte_complet):]
                    if ajout:
                        yield {"token": ajout}
                    if msg_brut and not msg_brut.startswith("/") and not skill_nom:
                        threading.Thread(
                            target=analyser_message_en_arriere_plan,
                            args=(msg_brut,),
                            daemon=True,
                        ).start()

                yield {"done": True, "reponse": final}
            except requests.exceptions.ConnectionError:
                yield from echec("Annonce. Le noyau Ollama ne répond pas. Lancez Ollama puis réessayez.")
            except requests.exceptions.Timeout:
                yield from echec("Annonce. Le noyau local a dépassé le délai de réponse. Réessayez avec un message plus court.")
            except requests.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 404:
                    yield from echec(f"Annonce. Modèle Ollama introuvable (« {MODELE_RAPHAEL} »). Exécutez : {commande_modele(MODELE_RAPHAEL)}")
                else:
                    yield from echec(f"Annonce. Ollama a refusé la requête : {e}")
            except Exception as e:
                yield from echec(f"Annonce. Anomalie détectée dans le noyau local : {type(e).__name__} — {e}")

        if veut_sse:
            return StreamingResponse((sse(e) for e in evenements()), media_type="text/event-stream", headers=ENTETES_SSE)
        reponse_finale = ""
        for evt in evenements():
            if evt.get("done"):
                reponse_finale = evt["reponse"]
        return JSONResponse({"reponse": reponse_finale})

    except Exception as e:
        return reponse_instantanee(f"Annonce. Anomalie détectée dans le noyau local : {type(e).__name__} — {e}")


if __name__ == "__main__":
    print(f"📂 Dossier de travail : {os.getcwd()}")
    print(f"🧠 Cerveau actif : {MODELE_RAPHAEL} (ctx {NUM_CTX}) | Météo : {VILLE_METEO} | Skills : {', '.join(REGISTRE_SKILLS.keys())}")
    if os.path.exists("index.html"):
        modif = datetime.fromtimestamp(os.path.getmtime("index.html"))
        print(f"🌐 Interface servie : index.html (modifiée le {modif:%d/%m/%Y à %H:%M})")
    else:
        print("❌ index.html introuvable dans ce dossier : l'interface ne s'affichera pas.")
    etat_ollama = verifier_ollama()
    if not etat_ollama["ollama"]:
        print("❌ Ollama ne répond pas sur 127.0.0.1:11434 : lancez Ollama avant de discuter avec Raphaël.")
    for nom_modele in etat_ollama["modeles_manquants"]:
        print(f"❌ Modèle Ollama manquant : {nom_modele}  →  {commande_modele(nom_modele)}")
    echauffer_voix()
    if etat_ollama["ollama"] and not etat_ollama["modeles_manquants"]:
        threading.Thread(target=echauffer_cerveau, daemon=True).start()
    print("📚 Surveillance de la base documentaire (indexation en arrière-plan)...")
    threading.Thread(target=surveiller_documents, daemon=True).start()
    print("✅ Raphaël est actif en local : http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")