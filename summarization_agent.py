"""
SLM-Enabled Summarization Agent with Ollama
"""

import logging
import requests
import json
import re
from typing import List, Dict

logger = logging.getLogger(__name__)

class SLMSummarizationAgent:
    def __init__(self):
        self.model_loaded = False
        self.use_slm = False
        self.model_name = "phi3:mini"
        self.ollama_url = "http://host.docker.internal:11434/api/generate"
        self.available_models = []
        
        # Try to connect to Ollama
        self.check_ollama()
    
    def check_ollama(self):
        """Check if Ollama is running"""
        try:
            response = requests.get("http://host.docker.internal:11434/api/tags", timeout=3)
            if response.status_code == 200:
                data = response.json()
                self.available_models = [m["name"] for m in data.get("models", [])]
                
                if self.available_models:
                    preferred_models = ["phi3:mini", "llama3.2:3b", "llama3.2", "mistral", "gemma:2b"]
                    for model in preferred_models:
                        if model in self.available_models:
                            self.model_name = model
                            self.use_slm = True
                            self.model_loaded = True
                            logger.info(f"✅ SLM loaded: {model}")
                            return
                    
                    self.model_name = self.available_models[0]
                    self.use_slm = True
                    self.model_loaded = True
                    logger.info(f"✅ SLM loaded: {self.model_name}")
                else:
                    logger.warning("⚠️ No models found. Using fallback.")
                    self.use_slm = False
            else:
                logger.warning("⚠️ Ollama not running. Using fallback.")
                self.use_slm = False
        except Exception as e:
            logger.warning(f"⚠️ Ollama not available: {str(e)}. Using fallback.")
            self.use_slm = False
    
    def summarize_with_slm(self, messages: List[Dict]) -> str:
        """Generate summary using Ollama SLM"""
        if not messages:
            return "No messages to summarize."
        
        conversation = self._format_conversation(messages)
        
        prompt = f"""Summarize this conversation concisely:

{conversation}

SUMMARY:"""
        
        try:
            response = requests.post(
                self.ollama_url,
                               self.ollama_url,
                json={
                    " json={
                    "model": self.model_name,
                    "model": self.model_name,
prompt": prompt                    "prompt": prompt,
                    "stream": False,
                   ,
                    "stream": False,
                    "temperature":  "temperature": 0.3,
0.3,
                    "max_t                    "max_tokens":okens": 300
                },
                timeout=30
 300
                },
                timeout=30
            )
            )
            
                       
            if response.status_code if response.status_code == 200 == 200:
:
                result = response                result = response.json()
.json()
                return                return result.get("response result.get("response", "").strip", "").strip()
            else:
                return None
()
            else:
                return None
                
        except Exception                
        except Exception as e:
            as e:
            logger logger.error(f"SLM error:.error(f"SLM error: {str(e)} {str(e)}")
            return None")
            return None
    
   
    
    def summarize_fallback(self, def summarize_fallback(self, messages: List messages: List[Dict]) -> str:
        """Fall[Dict]) -> str:
        """Fallback summarization"""
back summarization"""
        if not messages:
            return "        if not messages:
            return "No messages to summarize."
        
        questions = [m for m in messages if m["role"] == "user"]
        answers = [m forNo messages to summarize."
        
        questions = [m for m in messages if m["role"] == "user"]
        answers = [m for m in messages if m["role"] m in messages if m["role"] == "assistant"]
        
        if not questions:
            return "No questions asked in this chat."
        
        summary_parts = []
        summary_parts.append(f"This chat has {len(questions)} questions and {len(answers)} responses.")
        
        topics = self._extract_topics(messages)
        if topics:
            summary_parts.append(f"Topics: {', '.join(topics[:5])}")
        
        if len( == "assistant"]
        
        if not questions:
            return "No questions asked in this chat."
        
        summary_parts = []
        summary_parts.append(f"This chat has {len(questions)} questions and {len(answers)} responses.")
        
        topics = self._extract_topics(messages)
        if topics:
            summary_parts.append(f"Topics: {', '.join(topics[:5])}")
        
        if len(questions) <= 3:
            for i, q inquestions) <= 3:
            for i, q in enumerate(questions, 1):
                enumerate(questions, 1):
                q_text = q q_text = q['content'][:['content'][:100] + "..." if len(q100] + "..." if len(q['content']) >['content']) > 100 else q 100 else q['content']
               ['content']
                summary_parts.append summary_parts.append(f(f"Q{i}: {q_text"Q{i}: {q_text}")
        else:
}")
        else:
            summary_parts.append(f"Questions            summary_parts.append(f"Questions include: {', include: {', '.join([q '.join([q['content'][:50] + '['content'][:50] + '...' for q...' for q in questions[:3]])}")
        
 in questions[:3]])}")
        
               return "\n". return "\n".join(summary_pjoin(summary_parts)
    
    def summarizearts)
    
    def summarize_chat(self, messages:_chat(self, messages: List[Dict]) -> Dict:
        List[Dict]) -> Dict:
        """Main summarization """Main summarization method"""
        if method"""
        if not messages not messages:
            return:
            return {
                " {
                "summary": "Nosummary": "No messages to summarize.",
 messages to summarize.",
                "key_top                "key_topics": [],
                "stats": {"ics": [],
                "stats": {"total_messages":total_messages": 0, " 0, "questions": 0questions": 0, "answers":, "answers": 0}
            }
        
        stats 0}
            }
        
        stats = self._calculate = self._calculate_stats(messages)
_stats(messages)
        key_topics        key_topics = self._extract_topics(m = self._extract_topics(messages)
        
        summary = Noneessages)
        
        summary = None
        model_used
        model_used = "fallback = "fallback"
        
        if self.use_slm"
        
        if self.use_slm:
            summary =:
            summary = self.summarize_with_s self.summarize_with_slm(mlm(messages)
            ifessages)
            if summary:
                model_used = self summary:
                model.model_name
        
       _used = self.model_name
        
        if not summary:
 if not summary:
            summary = self            summary = self.summarize_f.summarize_fallback(messages)
allback(messages)
            model_used            model_used = "fallback = "fallback"
"
        
        return        
        return {
            "summary {
            "summary": summary,
            "key_topics": summary,
            "key_topics": key_top": key_topicsics,
            "stats,
            "stats": stats,
           ": stats,
            "model_used "model_used": model_used": model_used,
            "sl,
            "slm_available":m_available": self.use_slm
        }
    
 self.use_slm
        }
    
    def _format_conversation(self, messages: List[Dict]) -> str:
        formatted = []
        for m in messages:
            role = "    def _format_conversation(self, messages: List[Dict]) -> str:
        formatted = []
        for m in messages:
            role = "User" if m["role"] == "user" else "Assistant"
            formatted.append(f"{role}: {m['content']}")
        return "\n".join(formatted)
    
    def _extract_topics(self, messages: List[Dict]) -> List[str]:
        topics = []
        topic_keywords = {
            "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning"],
            "Security": ["security", "secure", "privacy", "data", "protection"],
            "Deployment": ["deploy", "container", "docker", "kubernetes"],
            "Architecture": ["architecture", "design", "system", "structure"],
           User" if m["role"] == "user" else "Assistant"
            formatted.append(f"{role}: {m['content']}")
        return "\n".join(formatted)
    
    def _extract_topics(self, messages: List[Dict]) -> List[str]:
        topics = []
        topic_keywords = {
            "AI/ML": ["ai", "artificial", "intelligence", "machine", "learning"],
            "Security": ["security", "secure", "privacy", "data", "protection"],
            "Deployment": ["deploy", "container", "docker", "kubernetes"],
            "Architecture": ["architecture", "design", "system", "structure"],
            "Language": ["language", "translation", "translate", "multi"],
            "Performance": ["speed", "fast", "performance", "efficient "Language": ["language", "translation", "translate", "multi"],
            "Performance": ["speed", "fast", "performance", "efficient", "optimize"]
        }
        
", "optimize"]
        }
        
        all_text = " ".join        all_text = " ".join([m["content"].([m["content"].lower() for mlower() for m in messages])
        in messages])
        for topic, keywords for topic, keywords in topic_keywords in topic_keywords.items():
            if any(k in all.items():
            if any(k in all_text for k in_text for k in keywords):
                topics.append(topic)
 keywords):
                topics.append(topic)
        
        return topics        
        return topics[:5] if topics else ["General[:5] if topics else ["General Discussion"]
    
    Discussion"]
    
    def _calculate_stats def _calculate_stats(self, messages(self, messages: List[Dict: List[Dict]) -> Dict:
]) -> Dict:
        user_messages = [m for        user_messages = [m for m in messages if m in messages if m["role"] m["role"] == "user"]
 == "user"]
        assistant_m        assistant_messages = [m foressages = [m for m in messages if m in messages if m["role"] == "assistant m["role"] == "assistant"]
        
        user"]
        
        user_words = sum(len(m["content"]._words = sum(len(m["split()) for mcontent"].split()) for m in user_messages in user_messages)
        assistant_words)
        assistant_words = sum(len = sum(len(m(m["content"].split["content"].split()) for m in assistant_messages)
        
        return {
            "total_m()) for m in assistant_messages)
        
        return {
            "total_messages": len(messages": len(messages),
            "questions": len(useressages),
            "questions": len(user_messages),
           _messages),
            "answers": len "answers": len(assistant_m(assistant_messages),
            "essages),
            "avg_question_lengthavg_question_length": round(user_words": round(user_words / / max(len max(len(user_messages),(user_messages), 1),  1), 1),
            "1),
            "avg_answer_length":avg_answer_length": round(assistant round(assistant_words / max(len(ass_words / max(lenistant_messages), 1(assistant_messages), 1), 1)
), 1)
        }
    
    def is_model_        }
    
    def is_model_loaded(self) -> bool:
        return self.use_slm

# Initialize the agent
summarloaded(self) -> bool:
        return self.use_slm

# Initialize the agent
summarization_agent = SLMSummarizationAgent()
EOFization_agent = SLMSummarizationAgent()
