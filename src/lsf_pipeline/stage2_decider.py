"""Stage 2: 10-Card Decision Model API client, payload builder, and post-decision NMS."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

OPENROUTER_DECISIONS_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
SUBQ_SYSTEMONE_ENDPOINT = "https://api.subq.ai/v1/systemone"
FALLBACK_MODEL = "subq-snap-latest"

SUPPORTED_MODELS: Tuple[str, ...] = (
    "perplexity/pplx-decider-v1.3:free",
    "antdigital/lingdt-decision-fast-1.0:free",
    "typesafe/jev-latest",
    "subq-snap-latest",
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
IMMEDIATE_FALLBACK_STATUS_CODES = {402, 403}

DEFAULT_CARDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "lsf_category_cards.json"

NON_LSF_O_CARD: Dict[str, Any] = {
    "name": "Non-LSF (O)",
    "definition": (
        "Any candidate span that is NOT a valid, standalone, complete human Lifestyle Factor (LSF) "
        "mention in the context of the abstract — either because it falls outside the 9 LSF categories, "
        "is an excluded clinical/biological/demographic/generic/role term, lacks human lifestyle context, "
        "or is a malformed boundary fragment."
    ),
    "what_is_non_lsf": [
        (
            "Clinical, medical, and biological entities: diseases/disorders (e.g., 'substance abuse disorder'), "
            "Rx drugs/medical or surgical treatments (except psychotherapy/CBT and cosmetic/orthodontic care), "
            "endogenous biomarkers/metabolites and clinical serum/plasma/blood nutrient levels or deficiency "
            "states (e.g., 'fasting glucose', 'HDL-cholesterol', 'serum folate', 'vitamin D levels', "
            "'vitamin D deficiency'), involuntary biological stages ('pregnancy', 'menopause', 'puberty'), "
            "and animal/non-human tissue ('chicken embryo')."
        ),
        (
            "Demographics, participant labels, and personnel: age/gender/race/nationality ('age group', "
            "'gender', 'French'), participant/user/role labels ('smokers', 'drinkers', 'non-smokers', "
            "'patients', 'workers', 'students'), and healthcare personnel titles ('therapist', 'dietitian', "
            "'physician')."
        ),
        (
            "Generic, administrative, macro-economic, and study-metadata terms: bare generic nouns or verbs "
            "('environment', 'eat', 'work' as a verb, bare 'beliefs' without 'religious', generic 'carcinogen', "
            "'relationship' in analytical comparisons), macro-economic/geographical descriptors "
            "('gross domestic product', 'coastal areas'), industries/institutions ('tobacco industry', 'FDA'), "
            "questionnaires/surveys ('dietary questionnaire'), and bare scalar adjectives or unanchored metrics "
            "('poor', 'low quality', 'insufficient duration')."
        ),
        (
            "Standalone adjectives, Linnean species names, and unhyphenated substrings: standalone adjectives "
            "without an LSF noun head ('nutritional', 'occupational', 'educational'; note 'socioeconomic' "
            "denoting SES conditions/outcomes IS valid Socioeconomic_factors), Latin species names "
            "('Citrus sinensis'), and unhyphenated substrings inside non-LSF words ('asthma' in 'asthmatic')."
        ),
        (
            "Out-of-context or non-lifestyle usage: mentions lacking active/implied human behavior or human "
            "exposure (e.g., 'internet', 'computer', or 'Twitter' cited merely as a data source; bare unexposed "
            "chemicals; clinical protocol instructions like 'instructed not to eat'; 'therapy' referring to "
            "medical/drug therapy rather than psychotherapy)."
        ),
    ],
    "boundary_rules": [
        (
            "Clipped sub-spans: a shorter fragment nested inside a longer genuine LSF phrase in the same "
            "sentence (e.g., 'psychotherapy' inside 'group psychotherapy', 'apple' inside 'organic apple "
            "consumption', 'smoking' inside 'smoking cessation')."
        ),
        (
            "Overextended wrappers and non-LSF composites: outer phrases that merely attach unlexicalized "
            "qualitative/severity adjectives, leading verbs, or generic wrappers onto an already-complete "
            "atomic LSF (e.g., 'poor sleep quality', 'attended school', 'sleep durations'), or composites "
            "headed by a non-LSF noun (disease, industry, questionnaire, animal tissue)."
        ),
        (
            "Multi-entity coordinations: super-spans merging separate LSF entities joined by 'and', 'or', "
            "'with', or commas without a shared governing head (e.g., 'smoking and physical inactivity', "
            "'coffee, tea, and milk')."
        ),
    ],
    "not_O_when": (
        "Do NOT choose O if the span is a complete, valid LSF mention belonging to one of the 9 cards "
        "(including valid hyphenated compounds like 'sleep' in 'sleep-related', standardized LSF scores/indices "
        "like 'dietary diversity score', or single-head modifier coordinations like 'fruit and vegetable "
        "consumption')."
    ),
}


def load_cards_bundle(path: Path = DEFAULT_CARDS_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_env(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load `.env` key-value pairs without exposing or printing secrets."""
    candidates = [env_path] if env_path is not None else [
        Path(__file__).resolve().parents[2] / ".env",
        Path(__file__).resolve().parents[3] / ".env",
    ]
    env: Dict[str, str] = {}
    for p in candidates:
        if p is not None and p.exists():
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


def is_subq_model(model: str) -> bool:
    return model.startswith("subq-")


def resolve_endpoint_and_key(
    model: str,
    env: Dict[str, str],
    endpoint_override: Optional[str] = None,
    key_env_override: Optional[str] = None,
) -> Tuple[str, str]:
    if is_subq_model(model):
        endpoint = endpoint_override or env.get("SUBQ_ENDPOINT") or os.getenv("SUBQ_ENDPOINT") or SUBQ_SYSTEMONE_ENDPOINT
        if key_env_override:
            key = env.get(key_env_override) or os.getenv(key_env_override, "")
        else:
            key = (
                env.get("SUBQ_API_KEY")
                or os.getenv("SUBQ_API_KEY")
                or env.get("JEV_API_KEY")
                or os.getenv("JEV_API_KEY")
                or env.get("TYPESAFE_API_KEY")
                or os.getenv("TYPESAFE_API_KEY", "")
            )
        return endpoint, key

    endpoint = endpoint_override or OPENROUTER_DECISIONS_ENDPOINT
    if key_env_override:
        key = env.get(key_env_override) or os.getenv(key_env_override, "")
    else:
        key = (
            env.get("OPENROUTER_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or env.get("OPENROUTER_FREE_API_KEY")
            or os.getenv("OPENROUTER_FREE_API_KEY", "")
        )
    return endpoint, key


def _extract_error_reason(status_code: Optional[int], body: Any) -> Optional[str]:
    if isinstance(body, dict):
        if "error" in body and body["error"] is not None:
            err = body["error"]
            msg = err.get("message") or err.get("code") or str(err) if isinstance(err, dict) else str(err)
            prefix = f"HTTP {status_code}: " if status_code is not None else ""
            return f"{prefix}{msg[:250]}"
        if status_code == 200 and "answers" not in body:
            return "HTTP 200 missing 'answers' field"
    if status_code is not None and status_code != 200:
        return f"HTTP {status_code}: {str(body)[:250] if body is not None else ''}"
    if not isinstance(body, dict):
        return f"HTTP {status_code} non-dict response: {str(body)[:250] if body is not None else 'None'}"
    return None


def _default_post(endpoint: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Tuple[int, Any]:
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    try:
        body = resp.json()
    except Exception:
        body = resp.text
    return resp.status_code, body


class DecisionModelClient:
    """Client for OpenRouter Decisions API & SubQ System One (zero caching)."""

    def __init__(
        self,
        requested_model: str = "perplexity/pplx-decider-v1.3:free",
        env: Optional[Dict[str, str]] = None,
        timeout: int = 90,
        max_retries: int = 2,
        retry_base_delay_s: float = 1.0,
        enable_fallback: bool = False,
        endpoint_override: Optional[str] = None,
        key_env_override: Optional[str] = None,
        post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], int], Tuple[int, Any]]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.requested_model = requested_model
        self.env = env if env is not None else load_env()
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_base_delay_s = retry_base_delay_s
        self.enable_fallback = enable_fallback
        self.endpoint_override = endpoint_override
        self.key_env_override = key_env_override
        self.post_fn = post_fn or _default_post
        self.sleep_fn = sleep_fn or time.sleep

    def _call_single_target(self, payload: Dict[str, Any], model: str, endpoint: str, api_key: str) -> Dict[str, Any]:
        if not api_key:
            return {
                "ok": False,
                "status_code": None,
                "elapsed_s": 0.0,
                "body": {"error": f"Missing API key for model {model}"},
                "error_reason": f"Missing API key for model {model}",
            }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        req_payload = {"model": model, **payload}
        t0 = time.perf_counter()
        last_status = None
        last_body: Any = None
        last_err = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                status_code, body = self.post_fn(endpoint, req_payload, headers, self.timeout)
                last_status, last_body = status_code, body
                if status_code in IMMEDIATE_FALLBACK_STATUS_CODES:
                    last_err = _extract_error_reason(status_code, body) or f"HTTP {status_code}"
                    break
                if status_code in RETRYABLE_STATUS_CODES:
                    last_err = _extract_error_reason(status_code, body) or f"HTTP {status_code}"
                    if attempt < self.max_retries:
                        self.sleep_fn(self.retry_base_delay_s * attempt)
                        continue
                    break
                err_reason = _extract_error_reason(status_code, body)
                if err_reason is None:
                    return {
                        "ok": True,
                        "status_code": status_code,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "body": body,
                        "error_reason": None,
                    }
                last_err = err_reason
                break
            except Exception as exc:
                last_status = None
                last_body = {"error": str(exc)}
                last_err = f"Network/request error: {str(exc)[:250]}"
                if attempt < self.max_retries:
                    self.sleep_fn(self.retry_base_delay_s * attempt)
                    continue
                break

        return {
            "ok": False,
            "status_code": last_status,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "body": last_body if last_body is not None else {"error": last_err or "API call failed"},
            "error_reason": last_err or "API call failed",
        }

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        primary_endpoint, primary_key = resolve_endpoint_and_key(
            self.requested_model,
            self.env,
            endpoint_override=self.endpoint_override,
            key_env_override=self.key_env_override,
        )
        res = self._call_single_target(payload, self.requested_model, primary_endpoint, primary_key)
        if res["ok"] or not self.enable_fallback or is_subq_model(self.requested_model):
            return {
                **res,
                "requested_model": self.requested_model,
                "effective_model": self.requested_model,
                "fallback_triggered": False,
                "fallback_reason": None,
            }
        fb_endpoint, fb_key = resolve_endpoint_and_key(FALLBACK_MODEL, self.env)
        fb_res = self._call_single_target(payload, FALLBACK_MODEL, fb_endpoint, fb_key)
        return {
            **fb_res,
            "requested_model": self.requested_model,
            "effective_model": FALLBACK_MODEL,
            "fallback_triggered": True,
            "fallback_reason": res.get("error_reason"),
        }


def _static_card_dict(card: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": card["name"],
        "definition": card["definition"],
        "includes": card["includes"],
        "excludes": card["excludes"],
        "tree": card.get("tree", []),
    }


def _mark_spans_in_abstract(abstract: str, span_requests: Sequence[Dict[str, Any]]) -> str:
    valid_spans: List[Tuple[int, int, str]] = []
    n = len(abstract)
    for i, req in enumerate(span_requests, 1):
        start, end = req.get("start"), req.get("end")
        sid = str(req.get("id") or f"S{i}")
        if start is None or end is None:
            continue
        s, e = int(start), int(end)
        if 0 <= s < e <= n:
            valid_spans.append((s, e, sid))
    if not valid_spans:
        return abstract

    opens_at: Dict[int, List[Tuple[int, str]]] = {}
    closes_at: Dict[int, List[Tuple[int, int, str]]] = {}
    for s, e, sid in valid_spans:
        span_len = e - s
        opens_at.setdefault(s, []).append((span_len, sid))
        closes_at.setdefault(e, []).append((s, span_len, sid))

    positions = sorted(set(opens_at.keys()) | set(closes_at.keys()))
    parts: List[str] = []
    cur = 0
    for pos in positions:
        if pos > cur:
            parts.append(abstract[cur:pos])
            cur = pos
        if pos in closes_at:
            for _, _, sid in sorted(closes_at[pos], key=lambda x: (-x[0], x[1], x[2])):
                parts.append(f"[/{sid}]")
        if pos in opens_at:
            for _, sid in sorted(opens_at[pos], key=lambda x: (-x[0], x[1])):
                parts.append(f"[{sid}]")
    if cur < n:
        parts.append(abstract[cur:])
    return "".join(parts)


def build_target_sentence_marked(abstract: str, start: int, end: int, max_chars: int = 520) -> str:
    n = len(abstract)
    s = max(0, min(int(start), n))
    e = max(s, min(int(end), n))
    left_dot = abstract.rfind(". ", 0, s)
    left_nl = abstract.rfind("\n", 0, s)
    sent_start = max(left_dot + 2 if left_dot != -1 else 0, left_nl + 1 if left_nl != -1 else 0)
    right_dot = abstract.find(". ", e)
    right_nl = abstract.find("\n", e)
    candidates = [n]
    if right_dot != -1:
        candidates.append(right_dot + 1)
    if right_nl != -1:
        candidates.append(right_nl)
    sent_end = min(candidates)

    if sent_end - sent_start > max_chars:
        half = max(80, (max_chars - (e - s)) // 2)
        win_start = max(sent_start, s - half)
        win_end = min(sent_end, e + half)
    else:
        win_start, win_end = sent_start, sent_end

    prefix = "..." if win_start > sent_start else ""
    suffix = "..." if win_end < sent_end else ""
    return f"{prefix}{abstract[win_start:s]}[TARGET]{abstract[s:e]}[/TARGET]{abstract[e:win_end]}{suffix}".strip()


def build_doc_payload_10cat(
    abstract: str,
    doc_candidates: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    cards = bundle["cards"]
    all_cats = list(cards.keys())
    chunk_reqs = []
    spans_map: Dict[str, Dict[str, Any]] = {}
    questions: Dict[str, Any] = {}
    meta_by_qid: Dict[str, Dict[str, Any]] = {}

    for idx, r in enumerate(doc_candidates, 1):
        qid = f"S{idx}"
        sc, ec = int(r["start_char"]), int(r["end_char"])
        span = str(r["span_text"])
        chunk_reqs.append({"id": qid, "start": sc, "end": ec, "span": span})
        spans_map[qid] = {
            "text": span,
            "target_sentence": build_target_sentence_marked(abstract, sc, ec) or span,
        }
        meta_by_qid[qid] = r

    marked_abstract = _mark_spans_in_abstract(abstract, chunk_reqs)
    state_cards: Dict[str, Any] = {cat_id: _static_card_dict(cards[cat_id]) for cat_id in all_cats}
    state_cards["O"] = NON_LSF_O_CARD
    state = {"abstract": marked_abstract, "cards": state_cards, "spans": spans_map}

    cat_criteria: Dict[str, str] = {
        cat_id: f"Belongs to state.cards.{cat_id} ({cards[cat_id]['name']})." for cat_id in all_cats
    }
    cat_criteria["O"] = (
        "Belongs to state.cards.O (Non-LSF): not a valid complete human lifestyle factor in this abstract, "
        "matches a Non-LSF exclusion/boundary rule, or a card's excludes applies."
    )
    for qid, r in meta_by_qid.items():
        questions[f"{qid}__cat"] = {
            "type": "choice",
            "instructions": (
                f'Which option fits state.spans.{qid} ("{r["span_text"]}") best in state.abstract? '
                "Use state.cards."
            ),
            "criteria": cat_criteria,
        }
    return {"state": state, "questions": questions}, meta_by_qid


def build_doc_payload_plain_O(
    abstract: str,
    doc_candidates: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """9 LSFO cards only (no `state.cards['O']`), option `O` = 'None of the above (not a valid lifestyle factor).'"""
    cards = bundle["cards"]
    all_cats = list(cards.keys())
    chunk_reqs = []
    spans_map: Dict[str, Dict[str, Any]] = {}
    questions: Dict[str, Any] = {}
    meta_by_qid: Dict[str, Dict[str, Any]] = {}

    for idx, r in enumerate(doc_candidates, 1):
        qid = f"S{idx}"
        sc, ec = int(r["start_char"]), int(r["end_char"])
        span = str(r["span_text"])
        chunk_reqs.append({"id": qid, "start": sc, "end": ec, "span": span})
        spans_map[qid] = {
            "text": span,
            "target_sentence": build_target_sentence_marked(abstract, sc, ec) or span,
        }
        meta_by_qid[qid] = r

    marked_abstract = _mark_spans_in_abstract(abstract, chunk_reqs)
    state_cards: Dict[str, Any] = {cat_id: _static_card_dict(cards[cat_id]) for cat_id in all_cats}
    state = {"abstract": marked_abstract, "cards": state_cards, "spans": spans_map}

    cat_criteria: Dict[str, str] = {
        cat_id: f"Belongs to state.cards.{cat_id} ({cards[cat_id]['name']})." for cat_id in all_cats
    }
    cat_criteria["O"] = "None of the above (not a valid lifestyle factor)."
    for qid, r in meta_by_qid.items():
        questions[f"{qid}__cat"] = {
            "type": "choice",
            "instructions": (
                f'Which option fits state.spans.{qid} ("{r["span_text"]}") best in state.abstract? '
                "Use state.cards."
            ),
            "criteria": cat_criteria,
        }
    return {"state": state, "questions": questions}, meta_by_qid


def extract_choice_probs(ans: Dict[str, Any], valid_keys: Sequence[str]) -> Tuple[Optional[str], Dict[str, float]]:
    if not isinstance(ans, dict) or not ans:
        return None, {k: 0.0 for k in valid_keys}
    choice = ans.get("choice")
    raw_probs = ans.get("probabilities")
    probs: Dict[str, float] = {}
    if isinstance(raw_probs, dict) and raw_probs:
        for k, v in raw_probs.items():
            if v is not None:
                probs[str(k)] = float(v)
    elif choice is not None:
        probs[str(choice)] = 1.0
    for k in valid_keys:
        probs.setdefault(k, 0.0)
    return (str(choice) if choice is not None else None), probs


def _post_decision_nms(items: List[Tuple[int, int, str, float]]) -> List[Tuple[int, int, str]]:
    """Disjoint NMS over Stage-2 non-O survivors (handles multi-candidate clusters such as topk_margin)."""
    ordered = sorted(items, key=lambda x: (-x[3], -(x[1] - x[0]), x[0]))
    kept: List[Tuple[int, int, str, float]] = []
    for s, e, l, sc in ordered:
        if any(s < ke and ks < e for ks, ke, _, _ in kept):
            continue
        kept.append((s, e, l, sc))
    kept.sort(key=lambda x: (x[0], x[1]))
    return [(s, e, l) for s, e, l, _ in kept]


class Stage2Decider:
    """10-Card Decision Model runner (1 live HTTP request per active abstract)."""

    def __init__(
        self,
        model_name: str = "perplexity/pplx-decider-v1.3:free",
        cards_path: Path = DEFAULT_CARDS_PATH,
        prompt_mode: str = "10card",
        max_workers: int = 4,
        max_retries: int = 2,
        retry_base_delay_s: float = 1.0,
        enable_fallback: bool = False,
    ) -> None:
        if prompt_mode not in ("10card", "plain_O"):
            raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}; expected '10card' or 'plain_O'")
        self.model_name = model_name
        self.prompt_mode = prompt_mode
        self.bundle = load_cards_bundle(cards_path)
        self.all_cats = list(self.bundle["cards"].keys())
        self.options = self.all_cats + ["O"]
        self.max_workers = max_workers
        self.client = DecisionModelClient(
            requested_model=model_name,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            enable_fallback=enable_fallback,
        )

    def decide_documents(
        self,
        text_by_doc: Dict[str, str],
        candidates_by_doc: Dict[str, List[Dict[str, Any]]],
    ) -> Tuple[Dict[str, List[Tuple[int, int, str]]], Dict[str, Dict[str, Any]]]:
        """Run Stage-2 adjudication over all active documents."""
        active_docs = [did for did, cands in candidates_by_doc.items() if cands]
        preds_by_doc: Dict[str, List[Tuple[int, int, str]]] = {did: [] for did in text_by_doc}
        details_by_doc: Dict[str, Dict[str, Any]] = {}
        payload_fn = build_doc_payload_10cat if self.prompt_mode == "10card" else build_doc_payload_plain_O

        def _run_one(did: str) -> Tuple[str, Dict[str, Any], Dict[str, Dict[str, Any]]]:
            payload, meta_by_qid = payload_fn(text_by_doc[did], candidates_by_doc[did], self.bundle)
            res = self.client.call(payload)
            return did, res, meta_by_qid

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_run_one, did) for did in active_docs]
            for fut in as_completed(futs):
                did, res, meta_by_qid = fut.result()
                answers = res["body"].get("answers", {}) if res.get("ok") and isinstance(res.get("body"), dict) else {}
                non_o_items: List[Tuple[int, int, str, float]] = []
                span_decisions: List[Dict[str, Any]] = []
                for qid, cand in meta_by_qid.items():
                    choice, probs = extract_choice_probs(answers.get(f"{qid}__cat", {}), self.options)
                    final_lbl = choice if choice in self.options else "O"
                    p_non_o = 1.0 - float(probs.get("O", 0.0))
                    span_decisions.append({
                        "start": int(cand["start"]),
                        "end": int(cand["end"]),
                        "span_text": cand["span_text"],
                        "stage1_label": cand["predicted_label"],
                        "stage2_label": final_lbl,
                        "stage2_p_non_o": round(p_non_o, 6),
                    })
                    if final_lbl != "O":
                        non_o_items.append((int(cand["start"]), int(cand["end"]), final_lbl, p_non_o))
                preds_by_doc[did] = _post_decision_nms(non_o_items)
                details_by_doc[did] = {
                    "ok": bool(res.get("ok")),
                    "elapsed_s": res.get("elapsed_s"),
                    "effective_model": res.get("effective_model"),
                    "error_reason": res.get("error_reason"),
                    "decisions": span_decisions,
                }
        return preds_by_doc, details_by_doc
