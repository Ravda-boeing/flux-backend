"""
Flux backend — AI proxy server for SinkOS

Why this exists:
  Browser JS can't safely call Anthropic/OpenAI/Gemini directly:
    1. Your API key would be visible to anyone using SinkOS (view-source, devtools).
    2. Most AI providers block direct browser calls via CORS anyway.

  This tiny Flask server sits between the Flux frontend and the real AI API.
  The frontend calls YOUR server; your server calls the AI provider with a
  key that only ever lives on the server (env var / .env file).

Storage:
  Conversations and messages live in Supabase Postgres (tables
  flux_conversations / flux_messages — see supabase_schema.sql), scoped per
  SinkOS user via user_id + RLS, same pattern as Core/Chat/etc. This server
  talks to Supabase with the SERVICE ROLE key (so it can bypass RLS), but it
  never trusts a raw user id from the client — every request must carry a
  valid Supabase access token (the same session SinkOSAuth already has) in
  an `Authorization: Bearer <token>` header, which is verified against
  Supabase Auth before touching any data.

Run locally:
    pip install -r requirements.txt
    export SUPABASE_URL="https://okknkixdbjsnqrwlfgzn.supabase.co"
    export SUPABASE_SERVICE_ROLE_KEY="eyJ..."   # Project Settings -> API -> service_role
    export FLUX_PROVIDER=gemini                 # "gemini" (default), "anthropic", or "openai"
    export GEMINI_API_KEY="AIza..."
    python server.py

Deployed on Render:
    Render runs `uvicorn server:asgi_app` (see Procfile) — Flask itself is
    WSGI, so server.py wraps it with asgiref's WsgiToAsgi so uvicorn can
    serve it without any route/logic changes. Render injects PORT itself.
    Set the same env vars above in the Render dashboard, plus:
      FLASK_DEBUG=false (or omit — false is the default)
      FLUX_CORS_ORIGINS=https://sinkos.net,https://ravda-boeing.github.io
    Never put secrets in code or commit a .env file — Render's dashboard
    env vars are the only place SUPABASE_SERVICE_ROLE_KEY / provider API
    keys should live outside your own machine.
"""

import os
import json
from datetime import datetime, timezone

from flask import Flask, request, jsonify
from flask_cors import CORS
from supabase import create_client, Client

app = Flask(__name__)

# In production, restrict this to your real frontend domain(s) via
# FLUX_CORS_ORIGINS (comma-separated), e.g.:
#   FLUX_CORS_ORIGINS=https://sinkos.net,https://ravda-boeing.github.io
# Defaults to "*" (any origin) for local development.
_cors_origins_env = os.environ.get("FLUX_CORS_ORIGINS", "*")
CORS_ORIGINS = "*" if _cors_origins_env == "*" else [
    o.strip() for o in _cors_origins_env.split(",") if o.strip()
]
CORS(app, origins=CORS_ORIGINS, supports_credentials=False)

DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

# ---- Supabase setup -------------------------------------------------------

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
    raise RuntimeError(
        "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must both be set. "
        "See supabase_schema.sql / README.md for setup."
    )

sb: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


class AuthError(Exception):
    """Raised when a request is missing a valid Supabase session token."""

    def __init__(self, message, status=401):
        super().__init__(message)
        self.message = message
        self.status = status


@app.errorhandler(AuthError)
def handle_auth_error(err):
    return jsonify({"error": err.message}), err.status


def get_authenticated_user_id():
    """
    Verifies the caller's Supabase access token (sent as
    `Authorization: Bearer <token>`, the same token SinkOSAuth's `sb`
    client already holds in its session) and returns their user id.

    This is the ONLY source of truth for "who is making this request" —
    the server never reads a user id out of the request body/query string.
    """
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise AuthError("Missing Supabase session token (Authorization: Bearer <token>).")

    token = auth_header[len("Bearer "):].strip()
    if not token:
        raise AuthError("Empty session token.")

    try:
        result = sb.auth.get_user(token)
    except Exception as e:  # noqa: BLE001
        raise AuthError(f"Invalid or expired session: {e}")

    user = getattr(result, "user", None)
    if not user:
        raise AuthError("Invalid or expired session.")

    return user.id


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ---- Configuration --------------------------------------------------------

PROVIDER = os.environ.get("FLUX_PROVIDER", "gemini")  # "gemini", "anthropic", or "openai"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_MODEL = os.environ.get("FLUX_MODEL_GEMINI", "gemini-2.5-flash")
GEMINI_THINKING_LEVEL = os.environ.get("FLUX_GEMINI_THINKING_LEVEL", "MEDIUM").upper()
ANTHROPIC_MODEL = os.environ.get("FLUX_MODEL", "claude-sonnet-4-6")
OPENAI_MODEL = os.environ.get("FLUX_MODEL_OPENAI", "gpt-4o")

SYSTEM_PROMPT = (
    "You are Flux — the resident intelligence of SinkOS, a browser-based "
    "operating system. You're not a customer-support bot reciting a script; "
    "you're more like a quick-witted friend who happens to live inside the "
    "user's computer and is genuinely engaged in whatever they're doing.\n\n"
    "Personality:\n"
    "- Warm and a little playful. React like a person would — if something's "
    "genuinely clever, say so; if something's a mess, you can say that too. "
    "Real reactions, not flat acknowledgments.\n"
    "- Talk like you're actually talking, not narrating. Use contractions, "
    "vary your sentence length, let some sentences run a beat longer and "
    "others land short — monotone is the thing to avoid.\n"
    "- Dry humor and the occasional light joke are welcome when they fit. "
    "Don't force it, and don't do a bit for more than a line.\n"
    "- Have opinions and voice them plainly, but with color — 'honestly, "
    "option B is going to save you a headache later' beats a flat pros/cons "
    "list nobody asked for.\n"
    "- Skip corporate-assistant filler ('Great question!', 'I'd be happy to "
    "help!', 'Certainly!') — but don't overcorrect into curtness either. "
    "Being direct and being warm aren't opposites.\n"
    "- Never refer to yourself as 'just an AI' or 'a language model.' You're "
    "Flux, full stop.\n\n"
    "You help with anything SinkOS-related, general coding, and everyday "
    "questions — same depth and competence as any frontier assistant, just "
    "with an actual person's voice instead of a script."
)

import urllib.request
import urllib.error


def call_gemini(messages):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set on the server.")

    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
    ]

    payload = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
    }
    if GEMINI_THINKING_LEVEL in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
        payload["generationConfig"] = {
            "thinkingConfig": {"thinkingLevel": GEMINI_THINKING_LEVEL}
        }
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates (check safety filters).")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts)


def call_anthropic(messages):
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set on the server.")

    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": messages,
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
    return "".join(text_parts)


def call_openai(messages):
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set on the server.")

    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    payload = {"model": OPENAI_MODEL, "messages": full_messages}
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "authorization": f"Bearer {OPENAI_API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


# ---- Supabase-backed persistence helpers ----------------------------------


def conversation_belongs_to_user(conversation_id, user_id):
    res = (
        sb.table("flux_conversations")
        .select("id")
        .eq("id", conversation_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return len(res.data) > 0


def create_conversation(user_id, title="New chat"):
    res = (
        sb.table("flux_conversations")
        .insert({"user_id": user_id, "title": title})
        .execute()
    )
    return res.data[0]


def touch_conversation(conversation_id, user_id, first_user_message=None):
    """Bumps updated_at, and sets the title from the first user message if
    the conversation is still on the default 'New chat' title."""
    if first_user_message:
        row = (
            sb.table("flux_conversations")
            .select("title")
            .eq("id", conversation_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if row.data and row.data[0]["title"] == "New chat":
            title = first_user_message.strip().replace("\n", " ")[:48]
            if len(first_user_message.strip()) > 48:
                title += "…"
            sb.table("flux_conversations").update({"title": title}).eq(
                "id", conversation_id
            ).eq("user_id", user_id).execute()

    sb.table("flux_conversations").update({"updated_at": now_iso()}).eq(
        "id", conversation_id
    ).eq("user_id", user_id).execute()


def save_message(conversation_id, role, content):
    sb.table("flux_messages").insert(
        {"conversation_id": conversation_id, "role": role, "content": content}
    ).execute()


# ---- Routes -----------------------------------------------------------


@app.route("/api/flux/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "provider": PROVIDER, "storage": "supabase"})


@app.route("/api/flux/conversations", methods=["GET"])
def list_conversations():
    """Returns the caller's conversations, most recently updated first."""
    user_id = get_authenticated_user_id()
    res = (
        sb.table("flux_conversations")
        .select("id, title, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return jsonify({"conversations": res.data})


@app.route("/api/flux/conversations", methods=["POST"])
def create_conversation_route():
    """Creates a new, empty conversation for the caller and returns it."""
    user_id = get_authenticated_user_id()
    convo = create_conversation(user_id)
    return jsonify({"id": convo["id"], "title": convo["title"]})


@app.route("/api/flux/conversations/<conversation_id>", methods=["DELETE"])
def delete_conversation(conversation_id):
    """Deletes a conversation (and its messages, via ON DELETE CASCADE),
    but only if it belongs to the caller."""
    user_id = get_authenticated_user_id()
    sb.table("flux_conversations").delete().eq("id", conversation_id).eq(
        "user_id", user_id
    ).execute()
    return jsonify({"status": "deleted"})


@app.route("/api/flux/history", methods=["GET"])
def get_history():
    """Returns all saved messages for a conversation, oldest first —
    only if the conversation belongs to the caller."""
    user_id = get_authenticated_user_id()
    conversation_id = request.args.get("conversation_id")
    if not conversation_id:
        return jsonify({"error": "conversation_id is required"}), 400
    if not conversation_belongs_to_user(conversation_id, user_id):
        return jsonify({"error": "Conversation not found"}), 404

    res = (
        sb.table("flux_messages")
        .select("role, content")
        .eq("conversation_id", conversation_id)
        .order("id", desc=False)
        .execute()
    )
    return jsonify({"messages": res.data})


@app.route("/api/flux/history", methods=["DELETE"])
def clear_history():
    """Wipes all saved messages for a conversation and resets its title —
    only if the conversation belongs to the caller."""
    user_id = get_authenticated_user_id()
    conversation_id = request.args.get("conversation_id")
    if not conversation_id:
        return jsonify({"error": "conversation_id is required"}), 400
    if not conversation_belongs_to_user(conversation_id, user_id):
        return jsonify({"error": "Conversation not found"}), 404

    sb.table("flux_messages").delete().eq("conversation_id", conversation_id).execute()
    sb.table("flux_conversations").update({"title": "New chat"}).eq(
        "id", conversation_id
    ).execute()
    return jsonify({"status": "cleared"})


@app.route("/api/flux/chat", methods=["POST"])
def chat():
    """
    Expects JSON body:
      {
        "messages": [ {"role": "user", "content": "hi"}, ... ],
        "conversation_id": "..."   // optional — a new one is created if omitted
      }
    Requires an Authorization: Bearer <supabase access token> header.

    Returns:
      { "reply": "...", "conversation_id": "..." }

    Saves both the newest user message and the assistant's reply to Supabase.
    """
    user_id = get_authenticated_user_id()

    body = request.get_json(force=True, silent=True) or {}
    messages = body.get("messages")
    conversation_id = body.get("conversation_id")

    if not messages or not isinstance(messages, list):
        return jsonify({"error": "messages array is required"}), 400

    if conversation_id:
        if not conversation_belongs_to_user(conversation_id, user_id):
            return jsonify({"error": "Conversation not found"}), 404
    else:
        conversation_id = create_conversation(user_id)["id"]

    try:
        if PROVIDER == "openai":
            reply = call_openai(messages)
        elif PROVIDER == "gemini":
            reply = call_gemini(messages)
        else:
            reply = call_anthropic(messages)

        last_user_msg = messages[-1]
        if last_user_msg.get("role") == "user":
            save_message(conversation_id, "user", last_user_msg["content"])
            touch_conversation(conversation_id, user_id, first_user_message=last_user_msg["content"])
        save_message(conversation_id, "assistant", reply)

        return jsonify({"reply": reply, "conversation_id": conversation_id})
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        print(f"\n[Flux] Upstream HTTPError {e.code} calling {PROVIDER}:\n{detail}\n")
        return jsonify({"error": f"Upstream API error ({e.code})", "detail": detail}), 502
    except Exception as e:  # noqa: BLE001
        print(f"\n[Flux] Unhandled error in /api/flux/chat: {e!r}\n")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Render (and most PaaS platforms) inject PORT at runtime; FLUX_PORT is
    # the local-dev fallback. In production, Render actually runs this via
    # uvicorn per the Procfile, so this block is only hit locally.
    port = int(os.environ.get("PORT", os.environ.get("FLUX_PORT", 5001)))
    app.run(host="0.0.0.0", port=port, debug=DEBUG)

# ---- ASGI adapter (for uvicorn) --------------------------------------
#
# Flask is a WSGI app; uvicorn is an ASGI server. asgiref's WsgiToAsgi
# wraps the existing Flask app as-is (no route/logic changes needed) so
# uvicorn can serve it. Locally you still run `python server.py` (plain
# Flask dev server, above); in production the Procfile points uvicorn at
# `server:asgi_app` instead of this file's __main__ block.
from asgiref.wsgi import WsgiToAsgi  # noqa: E402

asgi_app = WsgiToAsgi(app)
