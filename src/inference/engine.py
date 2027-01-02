"""Hybrid Vedic Astronomy inference engine with automatic deterministic tool routing."""

from __future__ import annotations

import json
import re
from typing import Any

from src.astronomy.tools import execute_tool
from src.data.formatter import DEFAULT_SYSTEM_PROMPT
from src.retrieval.rag import BM25Retriever
from src.sanskrit.glossary import lookup_term
from src.sanskrit.transliteration import devanagari_to_iast, iast_to_devanagari

_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DEVA_RE = re.compile(r"[\u0900-\u097F]+")


class HybridVedicAstronomyEngine:
    """Combines deterministic astronomy tools, citation RAG, and optional LFM2.5-230M."""

    def __init__(
        self,
        model_path: str | None = None,
        retriever: BM25Retriever | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.retriever = retriever or BM25Retriever.from_default_knowledge()
        self.model: Any = None
        self.tokenizer: Any = None
        if model_path:
            self._try_load_llm(model_path)

    def _try_load_llm(self, model_path: str) -> None:
        from src.training.model_loader import load_lfm2_model_and_tokenizer

        self.model, self.tokenizer = load_lfm2_model_and_tokenizer(model_id=model_path)
        self.model.eval()

    def route_tools(self, query: str) -> list[dict[str, Any]]:
        """Detect deterministic tool calls needed to ground numerical & Sanskrit queries."""
        low = query.lower()
        outputs: list[dict[str, Any]] = []
        date_match = _DATE_RE.search(query)

        if date_match:
            y, m, d = int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3))
            if "compare" in low or ("surya" in low and "modern" in low) or "aryabhat" in low:
                outputs.append(execute_tool("compare_astronomical_models", {"year": y, "month": m, "day": d}))
            elif "eclipse" in low or "grahaṇa" in low or "grahana" in low:
                outputs.append(execute_tool("check_eclipse_condition", {"year": y, "month": m, "day": d}))
            elif any(p in low for p in ("mars", "mercury", "jupiter", "venus", "saturn", "sphuta", "sphuṭa", "sighra", "śīghra")):
                model_name = "aryabhatiya" if "aryabhat" in low else "surya_siddhanta"
                outputs.append(execute_tool("calculate_siddhanta_planets", {"year": y, "month": m, "day": d, "model": model_name}))
            elif "ahargana" in low or "ahargaṇa" in low or "julian" in low or "saka" in low or "vikrama" in low:
                outputs.append(execute_tool("convert_calendar_date", {"year": y, "month": m, "day": d}))
            else:
                if "aryabhat" in low:
                    method = "aryabhatiya"
                elif "surya siddhanta" in low or "surya_siddhanta" in low or "sūrya siddhānta" in low:
                    method = "surya_siddhanta"
                else:
                    method = "modern_analytical"
                outputs.append(execute_tool("calculate_panchanga", {"year": y, "month": m, "day": d, "method": method}))
        else:
            if any(k in low for k in ("mahayuga", "mahāyuga", "1577917828", "1577917500", "sidereal year", "revolutions")):
                if "aryabhat" in low:
                    outputs.append(execute_tool("get_siddhanta_identities", {"model": "aryabhatiya"}))
                else:
                    outputs.append(execute_tool("get_siddhanta_identities", {"model": "surya_siddhanta"}))
                    if "compare" in low or "differ" in low:
                        outputs.append(execute_tool("get_siddhanta_identities", {"model": "aryabhatiya"}))

        deva_spans = _DEVA_RE.findall(query)
        if deva_spans and ("transliterat" in low or "iast" in low or "explain" in low or "meaning" in low):
            joined = " ".join(deva_spans)
            outputs.append(
                {
                    "tool": "transliterate_devanagari_to_iast",
                    "ok": True,
                    "result": {"devanagari": joined, "iast": devanagari_to_iast(joined)},
                }
            )
        elif "devanagari" in low and ("iast" in low or "convert" in low or "write" in low):
            term = lookup_term(query.replace("devanagari", "").replace("convert", ""))
            if term:
                outputs.append(
                    {
                        "tool": "lookup_sanskrit_term",
                        "ok": True,
                        "result": term,
                    }
                )
            else:
                outputs.append(
                    {
                        "tool": "iast_to_devanagari_note",
                        "ok": True,
                        "result": {"hint": iast_to_devanagari("nakṣatra")},
                    }
                )
        return outputs

    def answer(self, query: str, top_k_rag: int = 3) -> dict[str, Any]:
        """Run full hybrid pipeline: Tool Routing -> RAG Retrieval -> LLM Synthesis (or grounded fallback)."""
        tool_results = self.route_tools(query)
        citations = self.retriever.retrieve(query, top_k=top_k_rag)

        context_blocks: list[str] = []
        if tool_results:
            context_blocks.append("VERIFIED TOOL OUTPUTS:\n" + json.dumps(tool_results, ensure_ascii=False, indent=2))
        if citations:
            cite_lines = [
                f"[{i+1}] {c['title']} — Source: {c['source']} ({c['chapter']}): {c['text']}"
                for i, c in enumerate(citations)
            ]
            context_blocks.append("RETRIEVED REFERENCES:\n" + "\n".join(cite_lines))

        context_text = "\n\n".join(context_blocks)

        if self.model is not None and self.tokenizer is not None:
            response_text = self._generate_with_llm(query, context_text)
            mode = "hybrid_llm_tools_rag"
        else:
            response_text = self._deterministic_synthesis(query, tool_results, citations)
            mode = "deterministic_tools_and_rag_only"

        return {
            "query": query,
            "mode": mode,
            "answer": response_text,
            "tool_outputs": tool_results,
            "citations": citations,
        }

    def _generate_with_llm(self, query: str, context_text: str) -> str:
        import torch

        user_content = f"{context_text}\n\nUSER QUESTION: {query}" if context_text else query
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        model_device = next(self.model.parameters()).device
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True
        ).to(model_device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                do_sample=False,
                repetition_penalty=1.05,
                max_new_tokens=384,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

    @staticmethod
    def _deterministic_synthesis(
        query: str,
        tool_results: list[dict[str, Any]],
        citations: list[dict[str, Any]],
    ) -> str:
        parts = [
            "*[Deterministic Engine + Citation RAG Mode — Load fine-tuned LFM2.5-230M for fluent synthesis]*",
        ]
        if tool_results:
            parts.append("\n### Verified Computation")
            for tr in tool_results:
                res = tr.get("result", tr)
                parts.append(f"- **{tr.get('tool', 'tool')}**: `{json.dumps(res, ensure_ascii=False)}`")
        if citations:
            parts.append("\n### Grounded References")
            for i, c in enumerate(citations, 1):
                parts.append(f"{i}. **{c['title']}** (*{c['source']}*, {c['chapter']}): {c['text']}")
        if not tool_results and not citations:
            parts.append(
                "\nNo exact reference or calculation matched this query in the local glossary/tool router. "
                "Please specify a date (`YYYY-MM-DD`), a classical text (*Sūrya Siddhānta*, *Āryabhaṭīya*, "
                "*Vedāṅga Jyotiṣa*), or a Sanskrit astronomical term."
            )
        return "\n".join(parts)
