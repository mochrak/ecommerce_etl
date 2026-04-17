# llm_engine.py
"""
Moteur LLM — Connexion à Llama 3 via Groq API
Gestion des prompts, du parsing JSON et du logging pour reproductibilité.
"""
import os
import json
import time
import hashlib
from datetime import datetime
from typing import Optional
from groq import Groq
from dotenv import load_dotenv
from prompts import PROMPT_A_ANALYSE_METIER, PROMPT_B_EXPLICATION_CAUSALE, PROMPT_C_AUTO_AMELIORATION

load_dotenv()


class LLMEngine:
    """
    Wrapper autour de l'API Groq/Llama 3 avec logging complet pour la reproductibilité.
    """

    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = os.getenv("MODEL_NAME", "llama3-70b-8192")
        self.temperature = float(os.getenv("LLM_TEMPERATURE", 0.2))
        self.call_log = []  # Niveau 1 : Reproductibilité

    def _call_llm(self, system_prompt: str, user_message: str, max_tokens: int = 2048) -> dict:
        """
        Appel LLM avec logging complet (prompt, température, durée, hash).
        Retourne: {"content": str, "meta": dict}
        """
        start_time = time.time()
        prompt_hash = hashlib.md5(system_prompt.encode() + user_message.encode()).hexdigest()[:8]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=self.temperature,
                max_tokens=max_tokens
            )
            duration = time.time() - start_time
            content = response.choices[0].message.content

            meta = {
                "timestamp": datetime.now().isoformat(),
                "model": self.model,
                "temperature": self.temperature,
                "prompt_hash": prompt_hash,
                "duration_s": round(duration, 3),
                "tokens_used": response.usage.total_tokens,
                "success": True
            }
            self.call_log.append({
                "system_prompt": system_prompt,
                "user_message": user_message,
                "meta": meta
            })
            return {"content": content, "meta": meta}

        except Exception as e:
            duration = time.time() - start_time
            meta = {
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "duration_s": round(duration, 3),
                "success": False
            }
            self.call_log.append({"error": str(e), "meta": meta})
            raise RuntimeError(f"Erreur LLM : {e}")

    def _parse_json_response(self, content: str) -> dict:
        """
        Parse robuste — extrait le JSON même si le LLM ajoute du texte autour.
        """
        content = content.strip()
        # Cherche le premier { et le dernier }
        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1:
            try:
                return json.loads(content[start:end+1])
            except json.JSONDecodeError:
                pass
        # Fallback : retourner un dict d'erreur
        return {"error": "Parse JSON echoue", "raw_content": content}

    def analyse_metier(self, profile_str: str, sample_str: str, columns: list) -> dict:
        """
        Prompt A : Analyse métier d'un CSV E-commerce.
        """
        system_prompt = PROMPT_A_ANALYSE_METIER.format(
            profile=profile_str,
            sample=sample_str,
            columns=str(columns)
        )
        user_msg = "Analyse ce dataset E-commerce et genere ta strategie."
        result = self._call_llm(system_prompt, user_msg)
        parsed = self._parse_json_response(result["content"])
        parsed["_meta"] = result["meta"]
        return parsed

    def explication_causale(self, baseline_summary: dict, llm_summary: dict,
                             dataset_type: str, metrics: dict) -> dict:
        """
        Prompt B : Niveau 3 — Explication causale des erreurs.
        """
        system_prompt = PROMPT_B_EXPLICATION_CAUSALE.format(
            baseline_summary=json.dumps(baseline_summary, ensure_ascii=False),
            llm_summary=json.dumps(llm_summary, ensure_ascii=False),
            dataset_type=dataset_type,
            metrics=json.dumps(metrics, ensure_ascii=False)
        )
        user_msg = "Analyse causale des differences de performance."
        result = self._call_llm(system_prompt, user_msg)
        parsed = self._parse_json_response(result["content"])
        parsed["_meta"] = result["meta"]
        return parsed

    def auto_amelioration(self, datasets_summary: list, performance: dict,
                           residual_errors: list, patterns: list) -> dict:
        """
        Prompt C : Niveau 5 — Auto-amélioration.
        """
        system_prompt = PROMPT_C_AUTO_AMELIORATION.format(
            datasets_summary=json.dumps(datasets_summary, ensure_ascii=False),
            performance=json.dumps(performance, ensure_ascii=False),
            residual_errors=json.dumps(residual_errors, ensure_ascii=False),
            patterns=json.dumps(patterns, ensure_ascii=False)
        )
        user_msg = "Genere les recommandations d'auto-amelioration."
        result = self._call_llm(system_prompt, user_msg)
        parsed = self._parse_json_response(result["content"])
        parsed["_meta"] = result["meta"]
        return parsed

    def get_call_log(self) -> list:
        """Retourne le log complet pour le Niveau 1 (Reproductibilité)."""
        return self.call_log