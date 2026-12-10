"""Question understanding: intent, keyword form and *controlled* query expansion.

Expansion only ever helps *retrieval* (extra BM25/dense queries, rerank terms). The question the
LLM sees, and the evidence checks, always use the user's original wording, so expansion cannot
change what is being asked. Synonyms come from a small curated list (no model, no network);
a term is only expanded if it appears in the question, and the number of added terms is capped.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

from .tokenize import STOPWORDS, stem, tokenize

# Words that frame a question but carry no content for retrieval.
FRAME = frozenset("""what whats which who whom whose when where why how many much long often tell explain describe
list give show state mention say according document pdf file text mentioned stated does did is are was were
can could should would will may might please find there any some""".split())

# Groups of interchangeable terms/phrases (general business, legal, finance, HR, tech, academic).
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = tuple(tuple(g.split(",")) for g in (
    "cost,price,fee,charge,amount,rate,payment,expense",
    "refund,reimbursement,money back,repayment,return",
    "purchase,buy,buying,bought,order,acquire,acquisition",
    "full,complete,entire,whole",
    "return,send back,give back,exchange",
    "deadline,due date,due,cutoff,cut-off,expiry,expiration",
    "start,begin,commence,effective,launch",
    "end,finish,terminate,termination,expire,conclude,cease",
    "employee,staff,worker,personnel,team member",
    "employer,company,organization,organisation,firm,business",
    "manager,supervisor,head,lead,director",
    "salary,pay,wage,wages,compensation,remuneration,earnings",
    "leave,vacation,holiday,time off,absence",
    "contract,agreement,deal,terms",
    "policy,rule,regulation,guideline,procedure",
    "required,require,must,mandatory,obligatory,need,needed",
    "allowed,permitted,permit,allow,may,entitled,eligible",
    "prohibited,forbidden,banned,not allowed,restricted",
    "benefit,advantage,perk,allowance",
    "risk,hazard,danger,threat",
    "goal,objective,aim,purpose,target",
    "result,outcome,finding,conclusion",
    "increase,rise,growth,grow,gain,improve",
    "decrease,drop,decline,reduction,reduce,fall,lower",
    "total,sum,overall,aggregate",
    "location,address,located,situated,office,headquarters,based",
    "contact,phone,telephone,email,reach",
    "author,writer,written,wrote,created by",
    "founder,founded,established,started,created",
    "warranty,guarantee,guaranteed,coverage,covered",
    "delivery,shipping,shipment,dispatch,transport",
    "support,help,assistance,service",
    "problem,issue,error,fault,defect,bug,failure",
    "method,approach,technique,process,procedure,way",
    "duration,period,length,term,time frame,timeframe",
    "limit,maximum,max,cap,ceiling,upper bound",
    "minimum,min,least,lower bound,floor",
    "date,day,when,deadline",
    "annual,yearly,per year,every year",
    "monthly,per month,every month",
    "weekly,per week,every week",
    "daily,per day,every day,each day",
    "percentage,percent,rate,ratio,share",
    "revenue,income,sales,turnover",
    "profit,earnings,net income,margin",
    "customer,client,buyer,purchaser,user",
    "supplier,vendor,provider,seller",
    "invoice,bill,statement",
    "approve,approval,authorize,authorise,sign off,permission",
    "cancel,cancellation,terminate,withdraw",
    "confidential,private,secret,sensitive",
    "responsible,responsibility,liable,liability,accountable",
    "definition,meaning,means,defined,refers to",
    "requirement,prerequisite,condition,criteria,criterion",
    "summary,overview,abstract,synopsis",
    "advantages,pros,strengths,benefits",
    "disadvantages,cons,weaknesses,drawbacks",
))

_INTENT_RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("date", re.compile(r"\b(when|what (date|day|year|month)|which (date|day|year|month)|deadline|due date)\b")),
    ("number", re.compile(r"\b(how (much|many|long|often|big|large|old|far|high)|what (is|was|are) the (total|amount|number|"
                          r"percentage|rate|cost|price|fee|limit|average|count)|percent|percentage)\b")),
    ("person", re.compile(r"\b(who|whom|whose|which (person|employee|manager|author|company|party))\b")),
    ("place", re.compile(r"\b(where|which (city|country|location|office|address))\b")),
    ("reason", re.compile(r"\b(why|reason|cause|because)\b")),
    ("method", re.compile(r"\b(how (do|does|can|to|should|is|are)|steps?|procedure|process)\b")),
    ("list", re.compile(r"\b(list|which|what are the|enumerate|name (all|the)|types of|kinds of|examples?)\b")),
    ("definition", re.compile(r"\b(what is|what are|what does .* mean|define|definition|meaning of)\b")),
    ("yesno", re.compile(r"^\s*(is|are|was|were|do|does|did|can|could|will|would|should|has|have|had|may)\b")),
)

_MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\b", re.I)
_YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
_DATE_LIKE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
_DIGITS = re.compile(r"\d")
_CAPITAL = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}")


def _index_groups() -> dict[str, list[int]]:
    idx: dict[str, list[int]] = {}
    for gi, group in enumerate(SYNONYM_GROUPS):
        for phrase in group:
            toks = tokenize(phrase)
            if len(toks) == 1:
                idx.setdefault(toks[0], []).append(gi)
    return idx


_GROUP_INDEX = _index_groups()


def synonyms_of(term: str) -> list[str]:
    """Other members of every curated group containing `term` (stemmed lookup), nearest groups first."""
    out: list[str] = []
    for gi in _GROUP_INDEX.get(stem(term.lower()), []):
        for phrase in SYNONYM_GROUPS[gi]:
            if stem(phrase.lower()) != stem(term.lower()) and phrase not in out:
                out.append(phrase)
    return out


def equivalent_terms(term: str) -> set[str]:
    """Stemmed single-word forms equivalent to `term` (itself plus curated synonyms)."""
    out = {stem(term.lower())}
    for phrase in synonyms_of(term):
        out.update(tokenize(phrase))
    return out


@dataclass(frozen=True)
class QueryPlan:
    original: str
    keywords: str                      # question frame stripped: "refund window"
    expanded: str                      # keywords + curated synonyms
    intent: str                        # date | number | person | place | reason | method | list | definition | yesno | general
    added: tuple[str, ...] = ()        # the synonym terms that were added

    def variants(self) -> list[tuple[str, float]]:
        """(query text, weight). The original question always comes first with the highest weight."""
        out = [(self.original, 1.0)]
        if self.keywords and self.keywords.lower() != self.original.lower():
            out.append((self.keywords, 0.8))
        if self.added:
            out.append((self.expanded, 0.6))
        return out


def detect_intent(question: str) -> str:
    q = question.lower().strip()
    for name, pat in _INTENT_RULES:
        if pat.search(q):
            return name
    return "general"


def keyword_form(question: str) -> str:
    words = re.findall(r"[\w][\w.,'\-]*", question)
    kept = [w for w in words if w.lower().strip(".,'-") not in FRAME and w.lower() not in STOPWORDS]
    return " ".join(kept) or question.strip()


def analyze_query(question: str, deep: bool = False) -> QueryPlan:
    """Plan for one question. `deep` (fallback retry) allows more synonyms per term."""
    q = question.strip()
    keywords = keyword_form(q)
    per_term, cap = (4, 14) if deep else (2, 8)
    seen = {stem(t) for t in tokenize(keywords)}
    added: list[str] = []
    for term in dict.fromkeys(tokenize(keywords)):
        n = 0
        for syn in synonyms_of(term):
            if n >= per_term or len(added) >= cap:
                break
            if {stem(t) for t in tokenize(syn)} <= seen:
                continue
            added.append(syn)
            seen.update(stem(t) for t in tokenize(syn))
            n += 1
    expanded = (keywords + " " + " ".join(added)).strip()
    return QueryPlan(q, keywords, expanded, detect_intent(q), tuple(added))


def intent_bonus(intent: str, text: str) -> float:
    """Small rerank bonus (<= 0.08) when a chunk contains the kind of thing the question asks for."""
    if intent == "date":
        return 0.08 if (_YEAR.search(text) or _MONTH.search(text) or _DATE_LIKE.search(text)) else 0.0
    if intent == "number":
        return 0.08 if _DIGITS.search(text) else 0.0
    if intent in ("person", "place"):
        return 0.05 if _CAPITAL.search(text) else 0.0
    return 0.0
