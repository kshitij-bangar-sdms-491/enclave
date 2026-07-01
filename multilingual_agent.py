"""
Multilingual Agent for Enclave
Supports Hindi, Marathi, English, and 100+ languages
"""

import logging
import re
from typing import List, Dict, Optional
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

# Set seed for consistent results
DetectorFactory.seed = 0

logger = logging.getLogger(__name__)

class MultilingualAgent:
    def __init__(self):
        self.supported_languages = {
            'en': 'English',
            'hi': 'Hindi',
            'mr': 'Marathi',
            'es': 'Spanish',
            'fr': 'French',
            'de': 'German',
            'zh': 'Chinese',
            'ja': 'Japanese',
            'ta': 'Tamil',
            'te': 'Telugu',
            'bn': 'Bengali',
            'gu': 'Gujarati',
            'kn': 'Kannada',
            'ml': 'Malayalam'
        }
        self.language_names = {
            'hi': 'हिन्दी',
            'mr': 'मराठी',
            'en': 'English',
            'es': 'Español',
            'fr': 'Français',
            'de': 'Deutsch',
            'zh': '中文',
            'ja': '日本語'
        }
    
    def detect_language(self, text: str) -> str:
        """Detect language of input text"""
        try:
            if not text or len(text.strip()) < 3:
                return 'en'
            lang = detect(text)
            return lang if lang in self.supported_languages else 'en'
        except LangDetectException:
            return 'en'
        except Exception as e:
            logger.error(f"Language detection error: {e}")
            return 'en'
    
    def detect_document_languages(self, chunks: List[Dict]) -> Dict[str, int]:
        """Detect languages present in document chunks"""
        lang_counts = {}
        for chunk in chunks[:50]:
            text = chunk.get("text", "")
            if text:
                lang = self.detect_language(text[:200])
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
        return lang_counts
    
    def get_dominant_language(self, chunks: List[Dict]) -> str:
        """Get the dominant language in documents"""
        lang_counts = self.detect_document_languages(chunks)
        if not lang_counts:
            return 'en'
        return max(lang_counts, key=lang_counts.get)
    
    def create_multilingual_prompt(self, question: str, context: str, 
                                   question_lang: str, doc_lang: str) -> str:
        """Create prompt with multilingual context"""
        
        lang_instructions = {
            'hi': "हिंदी में उत्तर दें।",
            'mr': "मराठीत उत्तर द्या।",
            'en': "Answer in English.",
            'es': "Responder en español.",
            'fr': "Répondre en français.",
            'de': "Antworten Sie auf Deutsch.",
            'zh': "用中文回答。",
            'ja': "日本語で答えてください。"
        }
        
        instruction = lang_instructions.get(question_lang, "Answer in the same language as the question.")
        
        prompt = f"""You are a multilingual assistant. The documents are in {doc_lang.upper()} language.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. {instruction}
2. Answer based ONLY on the context provided
3. If the answer is not in the context, say "I couldn't find this information"
4. Use the language of the question for your response

ANSWER:"""
        
        return prompt

# Initialize the multilingual agent
multilingual_agent = MultilingualAgent()
