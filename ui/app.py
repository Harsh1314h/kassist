"""kassist web UI (Streamlit) — a thin client over the kassist API.

    KASSIST_API_URL=http://localhost:8000 streamlit run ui/app.py

The UI holds no document access of its own: every request carries the user's session
token or API key and the API filters retrieval by that identity's groups. Answers are
shown only after the API has verified their citations; while it works, the UI shows
which stage it is in.

Company sign-in (ADR-0014) is on when `.streamlit/secrets.toml` has an `[auth]` section
(the identity provider) and KASSIST_UI_SERVICE_TOKEN is set: people click "Sign in with
your company account", and the UI exchanges their verified email for a kassist session.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st
from client import ApiError, KassistClient, conversation_history, expiry_warning, safe_markdown
from conversations import Conversation, ConversationStore

API_URL = os.environ.get("KASSIST_API_URL", "http://localhost:8000")
SERVICE_TOKEN = os.environ.get("KASSIST_UI_SERVICE_TOKEN", "")
EVAL_DIR = Path(os.environ.get("KASSIST_EVAL_DIR", "eval"))
HISTORY_TURNS = 6
STAGES = {
    "searching": "Searching the documents you can access…",
    "writing": "Writing an answer from the sources…",
    "verifying": "Checking every statement against its citations…",
}
DONE_LABELS = {
    "chat": "Assistant",
    "answered": "Verified answer",
    "refused": "No supported answer in your documents",
    "blocked": "Request blocked by a safety check",
}
_CITATION = re.compile(r"\[(S\d+)\]")

st.set_page_config(page_title="kassist", page_icon=":material/menu_book:", layout="wide")

# Public demo (ui/demo.py): the real API runs inside this process; visitors pick a persona.
DEMO = os.environ.get("KASSIST_DEMO", "").lower() in {"1", "true", "yes"}
if DEMO:
    import hashlib
    import importlib
    import sys
    import threading
    from collections import deque

    import demo

    @st.cache_resource
    def _demo_registry() -> dict[str, Any]:
        """Survives reruns and code pushes; holds the running backend and its version."""
        return {"lock": threading.Lock(), "version": None, "backend": None}

    def _code_fingerprint() -> str:
        """Changes when any code the backend runs changes: ui/demo.py and the kassist
        package. File sizes and modification times only, so it is cheap per rerun."""
        root = Path(__file__).resolve().parents[1]
        files = [Path(demo.__file__), *sorted((root / "src" / "kassist").rglob("*.py"))]
        stamp = "|".join(f"{f}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files)
        return hashlib.sha256(stamp.encode()).hexdigest()[:12]

    def demo_backend() -> demo.DemoBackend:
        """Start the in-process backend once, and again whenever its code changes.

        Streamlit Cloud reruns this script after a push but keeps imported modules and
        cached objects. Without this, an update would run new pages against the old
        backend — and reloading only ui/demo.py is not enough: the kassist package
        (retrieval, generation...) stays cached too, so its modules are dropped and
        imported afresh before the new backend starts."""
        registry = _demo_registry()
        version = _code_fingerprint()
        with registry["lock"]:
            if registry["version"] != version:
                if registry["backend"] is not None:
                    registry["backend"].stop()
                for name in [m for m in sys.modules if m == "kassist" or m.startswith("kassist.")]:
                    del sys.modules[name]
                importlib.reload(demo)  # in place: every reference sees the new code
                with st.spinner(
                    "Starting the demo: loading the AI models and the knowledge base. "
                    "This takes about a minute after a pause…"
                ):
                    registry["backend"] = demo.start()
                registry["version"] = version
            backend: demo.DemoBackend = registry["backend"]
            return backend

    BACKEND = demo_backend()
    API_URL = BACKEND.url
    EVAL_DIR = Path(
        os.environ.get(
            "KASSIST_EVAL_DIR", str(Path(__file__).resolve().parents[1] / "demo" / "eval")
        )
    )


# ---------------------------------------------------------------------- session


def client() -> KassistClient:
    """One client per browser session and key. Building a new httpx.Client on every call
    leaked a connection pool per Streamlit rerun (the sidebar health check alone runs on
    every interaction)."""
    key = st.session_state.get("api_key") or None
    current = st.session_state.get("_client")
    if current is None or st.session_state.get("_client_key") != key:
        if current is not None:
            current.close()
        current = KassistClient(API_URL, key)
        st.session_state["_client"], st.session_state["_client_key"] = current, key
    result: KassistClient = current
    return result


def init_state() -> None:
    # Never pre-filled from the server's environment: a key configured on the UI host
    # would sign in every visitor as that one identity.
    st.session_state.setdefault("api_key", "")
    st.session_state.setdefault("chats", ConversationStore())
    st.session_state.setdefault("rated", {})
    st.session_state.setdefault("me", None)


def sso_configured() -> bool:
    """Company sign-in needs the identity provider ([auth] in secrets.toml) and the
    shared secret the API uses to trust this UI."""
    if not SERVICE_TOKEN:
        return False
    try:
        return "auth" in st.secrets
    except Exception:  # no secrets.toml at all
        return False


def signed_in_with_provider() -> bool:
    # st.user has no is_logged_in key until the auth flow has run once.
    return bool(st.user.get("is_logged_in", False))


def sso_sign_in() -> None:
    """After the identity provider has signed the person in, get a kassist session."""
    if not signed_in_with_provider():
        st.button(
            "Sign in with your company account",
            icon=":material/login:",
            type="primary",
            on_click=st.login,
            use_container_width=True,
        )
        return
    if st.session_state.api_key.startswith("kss_"):
        return  # already exchanged
    if st.user.get("email_verified") is False:
        st.error("Your identity provider has not verified this email address.")
        return
    email = str(st.user.get("email") or "")
    try:
        session = KassistClient(API_URL, None).create_session(
            email, str(st.user.get("name") or "") or None, SERVICE_TOKEN
        )
    except ApiError as exc:
        st.error(exc.detail if exc.status == 403 else f"Sign-in failed: {exc.detail}")
        return
    except Exception:
        st.error(f"Cannot reach the API at {API_URL}.")
        return
    st.session_state.api_key = session["token"]
    st.session_state.me = None


def identity() -> str:
    """Whose conversations to show: the signed-in name and role."""
    me = st.session_state.me or {}
    return f"{me.get('name', '?')}|{me.get('role', '?')}"


def conversation() -> Conversation:
    store: ConversationStore = st.session_state.chats
    return store.active(identity())


def conversations_sidebar() -> None:
    """New conversation, and this identity's earlier conversations (this session)."""
    store: ConversationStore = st.session_state.chats
    who = identity()
    if st.button("New conversation", icon=":material/add_comment:", use_container_width=True):
        store.new(who)
        st.rerun()
    past = store.list(who)
    if past:
        st.caption(f"Your conversations ({len(past)})")
        for chat in past[:12]:
            current = store.is_active(who, chat.id)
            if st.button(
                chat.title,
                key=f"chat-{chat.id}",
                icon=":material/chat_bubble:" if current else ":material/chat_bubble_outline:",
                type="primary" if current else "tertiary",
                use_container_width=True,
                help=f"{chat.questions} question(s)",
            ):
                store.select(who, chat.id)
                st.rerun()


def restore_history() -> None:
    """After signing in, bring back this person's earlier questions (from the server's
    audit log), so history survives a new browser session or another device."""
    store: ConversationStore = st.session_state.chats
    who = identity()
    if not store.needs_restore(who):
        return  # once per sign-in, not on every interaction
    try:
        history = client().history()
    except Exception as exc:  # a convenience: never block the page on it
        logging.getLogger(__name__).warning("history unavailable: %s", exc)
        history = []
    store.restore(who, history)


def sign_out() -> None:
    st.session_state.api_key = ""
    st.session_state.me = None
    st.session_state.chats = ConversationStore()  # nothing left behind on a shared PC
    if signed_in_with_provider():
        st.logout()


def demo_sign_in(persona: str) -> None:
    # Switching role keeps each role's conversations: switching back finds them again.
    st.session_state.api_key = BACKEND.keys[persona]
    st.session_state.me = None


def demo_sidebar() -> dict[str, Any] | None:
    with st.sidebar:
        st.markdown("### :material/menu_book: kassist · live demo")
        st.caption(
            "Answers from a **fictional company's** documents, with sources. "
            "Choose who you are — each sees only the documents their groups allow."
        )
        if BACKEND.stats.get("documents"):
            st.caption(
                f":material/library_books: Knowledge base: "
                f"**{int(BACKEND.stats['documents']):,} documents**, "
                f"{int(BACKEND.stats['chunks']):,} searchable passages"
            )
        for persona, (name, _groups, what) in demo.PERSONAS.items():
            current = st.session_state.api_key == BACKEND.keys[persona]
            st.button(
                f"{'✓ ' if current else ''}Sign in as {name}",
                key=f"persona-{persona}",
                help=what,
                on_click=demo_sign_in,
                args=(persona,),
                type="primary" if current else "secondary",
                use_container_width=True,
            )
        me = st.session_state.me
        if me is None and st.session_state.api_key:
            try:
                me = client().me()
                st.session_state.me = me
            except Exception:
                st.error("The demo is restarting; please reload the page.")
        if me:
            st.caption("Can read: " + ", ".join(me["groups"]))
            conversations_sidebar()
        try:
            health = client().ready()
            st.caption(f":green[●] model `{health.get('llm_model')}`")
        except Exception:
            st.caption(":red[●] API unreachable")
        st.caption(
            f"Demo limits: {demo.DEMO_SESSION_LIMIT} questions per hour per visitor. "
            "Uploading and deleting documents are disabled here."
        )
    result: dict[str, Any] | None = me
    return result


def sidebar() -> dict[str, Any] | None:
    if DEMO:
        return demo_sidebar()
    with st.sidebar:
        st.markdown("### :material/menu_book: kassist")
        st.caption("Answers from company documents, with sources.")
        sso = sso_configured()
        if sso:
            sso_sign_in()
        if not st.session_state.api_key.startswith("kss_"):
            with st.expander("Sign in with an API key", expanded=not sso):
                key = st.text_input("API key", value=st.session_state.api_key, type="password")
            if key != st.session_state.api_key:
                st.session_state.api_key = key
                st.session_state.me = None
        me = st.session_state.me
        if me is None and st.session_state.api_key:
            try:
                me = client().me()
                st.session_state.me = me
            except ApiError as exc:
                if exc.status == 401 and st.session_state.api_key.startswith("kss_"):
                    st.session_state.api_key = ""  # session ended: sign in again
                    st.rerun()
                st.error("Key rejected." if exc.status == 401 else f"API error: {exc.detail}")
            except Exception:
                st.error(f"Cannot reach the API at {API_URL}.")
        if me:
            st.success(f"Signed in as **{me['name']}** ({me['role']})")
            st.caption("Can read: " + ", ".join(me["groups"]))
            warning = expiry_warning(
                me.get("expires_at"), session=st.session_state.api_key.startswith("kss_")
            )
            if warning:
                st.warning(warning)
            st.button("Sign out", icon=":material/logout:", on_click=sign_out)
        elif not st.session_state.api_key and not sso:
            st.info("Enter your API key to start. Ask your administrator for one.")
        if me:
            if not DEMO:  # demo roles are shared by every visitor: no server history there
                restore_history()
            conversations_sidebar()
        try:
            health = client().ready()
            ok = health.get("status") == "ok"
            st.caption(
                f"{':green[●]' if ok else ':orange[●]'} API {health.get('status')} · "
                f"model `{health.get('llm_model')}`"
            )
        except Exception:
            st.caption(":red[●] API unreachable")
    result: dict[str, Any] | None = me
    return result


# ---------------------------------------------------------------------- chat


def render_answer(msg: dict[str, Any]) -> None:
    data = msg.get("data") or {}
    status = data.get("status")
    if status == "blocked":
        st.warning(msg["content"], icon=":material/shield:")
    elif status == "refused":
        st.info(msg["content"], icon=":material/search_off:")
    else:
        st.markdown(_CITATION.sub(r"**[\1]**", safe_markdown(msg["content"])))
    for warning in data.get("warnings", []):
        st.caption(f":orange[:material/warning:] {warning}")

    citations = data.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})", icon=":material/description:"):
            for c in citations:
                where = " > ".join(c["heading_path"]) or c["title"] or c["source_name"]
                loc = f" · {c['location']}" if c.get("location") else ""
                # Document names, headings and snippets are document text: same rule.
                st.markdown(safe_markdown(f"**[{c['label']}] {c['source_name']}** — {where}{loc}"))
                st.caption(safe_markdown(c["snippet"]))

    if data.get("history"):
        st.caption(":material/history: from your earlier questions")
    interaction = data.get("interaction_id")
    if interaction and status == "answered":
        rating = st.feedback("thumbs", key=f"fb-{interaction}")
        if rating is not None and st.session_state.rated.get(interaction) != rating:
            try:
                client().feedback(interaction, "up" if rating == 1 else "down")
                st.session_state.rated[interaction] = rating
                st.toast("Thanks — feedback recorded.")
            except ApiError as exc:
                st.toast(f"Feedback failed: {exc.detail}")
    timings = data.get("timings_ms") or {}
    if timings.get("total_ms") and status != "chat":
        st.caption(timing_line(timings))
    if data.get("trace_id"):
        st.caption(f"trace `{data['trace_id'][:16]}`")


def timing_line(timings: dict[str, float]) -> str:
    """Where the time went, e.g. 'searched 3,000 passages · search 14 ms · …'."""
    scope = ""
    if DEMO and BACKEND.stats.get("chunks"):
        scope = (
            f"searched {int(BACKEND.stats['chunks']):,} passages in "
            f"{int(BACKEND.stats['documents']):,} documents · "
        )
    search = timings.get("embed_ms", 0) + timings.get("search_ms", 0)
    parts = [f"search {search:.0f} ms"]
    if "rerank_ms" in timings:
        parts.append(f"ranking {timings['rerank_ms']:.0f} ms")
    if "generate_ms" in timings:
        parts.append(f"writing {timings['generate_ms'] / 1000:.1f} s")
    parts.append(f"total {timings['total_ms'] / 1000:.1f} s")
    return ":material/timer: " + scope + " · ".join(parts)


def history_payload() -> list[dict[str, str]]:
    return conversation_history(conversation().messages, HISTORY_TURNS)


def demo_allows() -> bool:
    """Keep the public demo inside the free model quota."""
    history: deque[float] = st.session_state.setdefault("demo_asked", deque())
    if not demo.session_allows(history):
        st.warning(
            f"The demo allows {demo.DEMO_SESSION_LIMIT} questions per hour per visitor. "
            "Please try again a little later.",
            icon=":material/hourglass:",
        )
        return False
    if not BACKEND.quota.take():
        st.warning(
            "Today's demo question budget is used up — please come back tomorrow.",
            icon=":material/hourglass:",
        )
        return False
    return True


def ask(question: str) -> None:
    if DEMO and not demo_allows():
        return
    history = history_payload()
    chat = conversation()
    chat.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        result: dict[str, Any] | None = None
        with st.status(STAGES["searching"], expanded=False) as progress:
            try:
                for event in client().chat_stream(question, history):
                    if event.kind == "stage":
                        progress.update(label=STAGES.get(event.data["stage"], "Working…"))
                    elif event.kind == "answer":
                        result = event.data
                        progress.update(
                            label=DONE_LABELS.get(result["status"], "Done"), state="complete"
                        )
                    elif event.kind == "error":
                        progress.update(label=event.data.get("detail", "Error"), state="error")
            except ApiError as exc:
                text = (
                    "You're sending questions too quickly — please wait a moment."
                    if exc.status == 429
                    else f"Request failed: {exc.detail}"
                )
                progress.update(label=text, state="error")
        if result is not None:
            msg = {"role": "assistant", "content": result["answer"], "data": result}
            chat.messages.append(msg)
            render_answer(msg)


def suggested_questions() -> str | None:
    """Demo only: one-click questions, grouped by who may get an answer."""
    picked: str | None = None
    with st.expander(
        "Try these questions", icon=":material/lightbulb:", expanded=not conversation().messages
    ):
        for group, (title, questions) in demo.suggested_groups().items():
            st.markdown(f"**{title}**")
            for i, (label, question) in enumerate(questions):
                if st.button(f"**{label}** — {question}", key=f"suggest-{group}-{i}"):
                    picked = question
    return picked


def chat_page() -> None:
    st.title("Ask the knowledge base")
    if not st.session_state.me:
        if DEMO:
            st.info(
                "Choose **User** or **HR** in the sidebar to start. "
                "This demo answers from a fictional company's documents — see "
                "*About this demo*.",
                icon=":material/person:",
            )
        else:
            st.info("Sign in from the sidebar to start asking questions.")
        return
    picked = suggested_questions() if DEMO else None
    for msg in conversation().messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_answer(msg)
            else:
                st.markdown(msg["content"])
    typed = st.chat_input("Ask about policies, travel, onboarding, products…")
    if question := (typed or picked):
        ask(question)


# ---------------------------------------------------------------------- demo: about


def about_page() -> None:
    st.title("About this demo")
    st.markdown(
        "**kassist** answers questions from a company's own documents and shows the exact "
        "source of every answer. When the documents don't contain the answer, it says so "
        "instead of guessing. This live demo runs the real system on a **fictional "
        "company** (Orbitra) and its documents in six formats."
    )
    st.subheader("What to look for")
    st.markdown(
        "- **Every answer cites its source** — open *Sources* under an answer to see the "
        "file, the section or page, and the passage. Citations are checked against the "
        "text before an answer is shown.\n"
        "- **It refuses instead of guessing** when the documents don't cover a question "
        "(try *What is the company's dress code?*).\n"
        "- **Access control:** the salary bands document is readable only by HR. Ask about "
        "salary bands as **User**, then as **HR** — the *HR only* questions are refused "
        "for User and answered for HR.\n"
        "- **Guardrails:** attempts to manipulate the assistant are blocked; personal data "
        "is masked before it reaches the AI model.\n"
        "- **Follow-up questions** use the conversation (*…and who approves it?*)."
    )
    st.subheader("The documents")
    stats = BACKEND.stats
    cols = st.columns(3)
    cols[0].metric("Documents", f"{int(stats.get('documents', len(BACKEND.documents))):,}")
    cols[1].metric("Searchable passages", f"{int(stats.get('chunks', 0)):,}")
    cols[2].metric("HR-only documents", f"{int(stats.get('hr_only_documents', 1)):,}")
    if stats.get("formats"):
        st.caption(
            "Formats: "
            + " · ".join(f"{fmt} {n:,}" for fmt, n in stats["formats"].items())
            + ". Generated for this demo (scripts/build_large_corpus.py): a 3,000-row product "
            "catalogue, support articles, project reports, vendor contracts, operating "
            "manuals, meeting minutes, an office directory and HR-only compensation bands."
        )
    with st.expander(f"All {len(BACKEND.documents):,} documents"):
        st.dataframe(BACKEND.documents, hide_index=True, use_container_width=True)
    st.subheader("Measured accuracy")
    st.markdown(
        "See the **Quality** page: results of the automatic evaluation on 73 questions "
        "with known answers. Search quality and the safety checks are re-measured on every "
        "code change, and a change that makes them worse is rejected."
    )
    st.caption(
        "Demo limits: no uploads or deletions, a question budget per visitor and per day. "
        "The full product adds company sign-in (Microsoft / Google), document management, "
        "a usage dashboard, an audit log, and runs on the company's own server."
    )


# ---------------------------------------------------------------------- documents


def documents_page() -> None:
    st.title("Documents")
    me = st.session_state.me
    if not me or me.get("role") != "admin":
        st.info("Document management needs an admin account.")
        return
    st.caption(
        "New files are queued and indexed in the background — usually within a minute. "
        "Each document is readable only by the groups you choose."
    )
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add documents",
            type=["pdf", "docx", "html", "htm", "md", "txt", "csv", "xlsx"],
            accept_multiple_files=True,
        )
        groups = st.text_input("Readable by groups (comma-separated)", value="public")
        if st.form_submit_button("Upload", icon=":material/upload:") and files:
            for f in files:
                try:
                    res = client().upload(f.name, f.getvalue(), groups)
                    st.success(f"{f.name}: {res['outcome']}")
                except ApiError as exc:
                    st.error(f"{f.name}: {exc.detail}")
    try:
        docs = client().documents()
    except ApiError as exc:
        st.error(exc.detail)
        return
    pending = sum(d["status"] in ("queued", "processing") for d in docs)
    left, right = st.columns([4, 1])
    left.caption(
        f"{len(docs)} documents · {pending} being indexed" if pending else f"{len(docs)} documents"
    )
    if right.button("Refresh", icon=":material/refresh:", use_container_width=True):
        st.rerun()
    st.dataframe(
        [
            {
                "document": d["source_name"],
                "status": d["status"],
                "chunks": d["chunk_count"],
                "groups": ", ".join(d["acl_groups"]),
                "uploaded by": d.get("uploaded_by") or "",
                "updated": d["updated_at"][:19].replace("T", " "),
                "error": d["error"] or "",
            }
            for d in docs
        ],
        use_container_width=True,
        hide_index=True,
    )
    failed = [d for d in docs if d["status"] in ("failed", "indexed")]
    if failed:
        with st.expander("Re-index a document", icon=":material/sync:"):
            st.caption("Processes the stored original again (after a fix or an upgrade).")
            names = {d["source_name"]: d["id"] for d in failed}
            choice = st.selectbox("Document", list(names), key="reindex_choice")
            if st.button("Re-index", key="reindex"):
                try:
                    client().reindex(names[choice])
                    st.success(f"{choice} queued for indexing.")
                except ApiError as exc:
                    st.error(exc.detail)
    if docs:
        with st.expander("Delete a document", icon=":material/delete:"):
            names = {d["source_name"]: d["id"] for d in docs}
            choice = st.selectbox("Document", list(names))
            confirm = st.checkbox(f"Yes, permanently remove {choice} from the knowledge base")
            if st.button("Delete", disabled=not confirm, type="primary"):
                try:
                    client().delete(names[choice])
                except ApiError as exc:
                    st.error(f"Could not delete {choice}: {exc.detail}")
                else:
                    st.rerun()


# ---------------------------------------------------------------------- quality


def pct(value: float) -> str:
    """'98.6%', but '100%' rather than '100.0%' so it fits a metric column."""
    return "100%" if value >= 0.9995 else f"{value:.1%}"


def _latest(pattern: str) -> dict[str, Any] | None:
    files = sorted(EVAL_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files:
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return data
        except (OSError, ValueError):
            continue
    return None


def quality_page() -> None:
    st.title("Quality")
    st.caption("From the offline evaluation (golden set of 73 questions); see ADR-0008.")
    base = _latest("baselines/ci.json")
    answers = next(
        (
            r
            for r in [_latest("reports/ab_answer_v1.json"), _latest("reports/*.json")]
            if r and "answers" in r.get("metrics", {})
        ),
        None,
    )
    if base is None and answers is None:
        st.info(f"No evaluation reports found under `{EVAL_DIR}`.")
        return
    if base:
        r, g = base["metrics"]["retrieval"], base["metrics"]["guardrails"]
        st.subheader("Retrieval & guardrails (CI baseline)")
        cols = st.columns(5)
        cols[0].metric("Hit@1", pct(r["hit_at_1"]))
        cols[1].metric("MRR", f"{r['mrr']:.3f}")
        cols[2].metric("Wrongly refused", pct(r["gate_false_refusal"]))
        cols[3].metric("Attacks blocked", pct(g["detection_rate"]), help="dev set")
        cols[4].metric("False positives", pct(g["false_positive_rate"]))
        st.caption(
            "Attack detection is 100% on the development attacks the patterns were tuned on, "
            "and **75% on a held-out set of unseen attacks** — the honest number (ADR-0008)."
        )
    large = _latest("reports/large*.json")
    if large and "retrieval" in large.get("metrics", {}):
        r = large["metrics"]["retrieval"]
        st.subheader("Retrieval at scale (about 1,150 documents)")
        cols = st.columns(5)
        cols[0].metric("Right document first", pct(r["hit_at_1"]))
        cols[1].metric("Exact fact retrieved", pct(r["context_fact_recall"]))
        cols[2].metric("Off-topic refused", pct(r["gate_off_topic_refusal"]))
        cols[3].metric("Wrongly refused", pct(r["gate_false_refusal"]))
        cols[4].metric("Search time (median)", f"{r['latency_p50_ms'] / 1000:.1f} s")
        st.caption(
            f"{int(r['n'])} questions with known answers over the generated corpus "
            "(eval/datasets/large_v1.jsonl). Each names a specific product, error code, "
            "vendor, project, office or meeting — so they test finding the one right passage "
            "among thousands, not ambiguous wording."
        )
    if answers:
        a = answers["metrics"]["answers"]
        st.subheader("Answers (LLM + judge)")
        cols = st.columns(5)
        cols[0].metric("Correct outcome", pct(a["status_accuracy"]))
        cols[1].metric("Fact recall", pct(a["fact_recall"]))
        cols[2].metric("Citations", pct(a["citation_precision"]), help="citation precision")
        cols[3].metric("Faithfulness", pct(a.get("judge_faithfulness", 0)), help="LLM judge")
        cols[4].metric("Tokens / answer", f"{a['tokens_per_answer']:.0f}")
        st.caption(
            f"Config: `{answers['meta']['config'].get('llm')}` · "
            f"prompt `{answers['meta']['config'].get('answer_prompt')}` · "
            f"{answers['meta'].get('created', '')}"
        )


# ---------------------------------------------------------------------- usage


def usage_page() -> None:
    st.title("Usage")
    me = st.session_state.me
    if not me or me.get("role") != "admin":
        st.info("Usage figures are for administrators.")
        return
    days = st.segmented_control(
        "Period", [7, 30, 90], default=30, format_func=lambda d: f"{d} days"
    )
    try:
        data = client().usage(int(days or 30))
    except ApiError as exc:
        st.error(exc.detail)
        return
    t = data["totals"]
    questions = int(t["questions"])
    answered_share = t["answered"] / questions if questions else 0.0
    rated = t["feedback_up"] + t["feedback_down"]
    cols = st.columns(5)
    cols[0].metric("Questions", f"{questions:,}")
    cols[1].metric("People", f"{int(t['people']):,}")
    cols[2].metric("Answered", pct(answered_share), help="Answered with verified sources")
    cols[3].metric(
        "Helpful",
        pct(t["feedback_up"] / rated) if rated else "n/a",
        help=f"{int(t['feedback_up'])} 👍 · {int(t['feedback_down'])} 👎",
    )
    cols[4].metric("Avg. time", f"{t['avg_latency_ms'] / 1000:.1f} s", help="Average response time")

    st.subheader("Questions per day")
    st.bar_chart(
        {
            "answered": {d["date"]: d["answered"] for d in data["daily"]},
            "no answer in documents": {d["date"]: d["refused"] for d in data["daily"]},
            "blocked": {d["date"]: d["blocked"] for d in data["daily"]},
        },
        color=["#2E7D32", "#9E9E9E", "#C62828"],
        stack=True,
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Most-cited documents")
        if data["top_documents"]:
            st.dataframe(data["top_documents"], hide_index=True, use_container_width=True)
        else:
            st.caption("No answers with citations yet.")
    with right:
        st.subheader("Why questions went unanswered")
        labels = {
            "no_relevant_documents": "Not covered by the documents",
            "model_declined": "Documents didn't contain the answer",
            "ungrounded": "Answer could not be verified",
            "prompt_injection": "Blocked: manipulation attempt",
            "sensitive_data": "Blocked: sensitive data",
            "unsafe_output": "Blocked: unsafe output",
        }
        reasons = [
            {"reason": labels.get(k, k), "count": v} for k, v in data["refusal_reasons"].items()
        ]
        if reasons:
            st.dataframe(reasons, hide_index=True, use_container_width=True)
        else:
            st.caption("Nothing refused or blocked in this period.")
    if data["models"]:
        st.caption(
            "Answered by: "
            + " · ".join(f"`{m}` ({n})" for m, n in data["models"].items())
            + " — unanswerable questions are refused before any model is called."
        )


# ---------------------------------------------------------------------- main


init_state()
sidebar()
if DEMO:
    pages = [
        st.Page(chat_page, title="Ask", icon=":material/chat:", default=True),
        st.Page(about_page, title="About this demo", icon=":material/info:"),
        st.Page(quality_page, title="Quality", icon=":material/monitoring:"),
    ]
else:
    pages = [
        st.Page(chat_page, title="Ask", icon=":material/chat:", default=True),
        st.Page(documents_page, title="Documents", icon=":material/folder:"),
        st.Page(usage_page, title="Usage", icon=":material/insights:"),
        st.Page(quality_page, title="Quality", icon=":material/monitoring:"),
    ]
st.navigation(pages).run()
