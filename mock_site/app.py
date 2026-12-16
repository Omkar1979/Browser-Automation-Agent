"""Local mock community & demo web app (user search, posts, comments, login, FAQ)."""

from __future__ import annotations

import copy
from html import escape
from typing import Any

from urllib.parse import parse_qs

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse


_INITIAL_USERS: dict[str, dict[str, Any]] = {
    "alice": {
        "username": "alice",
        "full_name": "Alice Sharma",
        "city": "Pune",
        "bio": "AI systems engineer researching tool-calling browser agents.",
        "posts": [
            {
                "id": 101,
                "title": "Building Reliable Browser Agents",
                "body": "Numbered DOM elements and human-in-the-loop approvals make web agents predictable.",
                "comments": [{"author": "bob", "text": "Great writeup on safety hooks!"}],
            },
            {
                "id": 102,
                "title": "Playwright vs Legacy Scripts",
                "body": "Auto-waiting in Playwright eliminates flaky sleep calls in dynamic UIs.",
                "comments": [],
            },
        ],
    },
    "bob": {
        "username": "bob",
        "full_name": "Bob Patel",
        "city": "Bengaluru",
        "bio": "Backend architect working on FastAPI WebSockets and SQLite pipelines.",
        "posts": [
            {
                "id": 201,
                "title": "Streaming Agent Telemetry",
                "body": "WebSockets let the UI render each step and screenshot in real time.",
                "comments": [],
            }
        ],
    },
    "charlie": {
        "username": "charlie",
        "full_name": "Charlie Verma",
        "city": "Mumbai",
        "bio": "UI designer building clean accessible forms.",
        "posts": [
            {
                "id": 301,
                "title": "Accessible Labels Help Humans and Agents",
                "body": "Adding aria-label and clear button text helps both screen readers and AI agents.",
                "comments": [],
            }
        ],
    },
    "diana": {
        "username": "diana",
        "full_name": "Diana Rao",
        "city": "Hyderabad",
        "bio": "Application security engineer focused on prompt injection defense.",
        "posts": [
            {
                "id": 401,
                "title": "Defending Against Indirect Prompt Injection",
                "body": "Always wrap untrusted webpage text in delimiters and require user approval for writes.",
                "comments": [],
            }
        ],
    },
}


def _layout(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{escape(title)} - MockCommunity</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; color: #1e293b; }}
    nav {{ display: flex; gap: 1rem; border-bottom: 1px solid #cbd5e1; padding-bottom: 0.75rem; margin-bottom: 1.5rem; }}
    nav a {{ color: #2563eb; text-decoration: none; font-weight: 600; }}
    .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; background: #f8fafc; }}
    input, textarea {{ width: 100%; max-width: 480px; padding: 0.5rem; margin: 0.25rem 0 0.75rem; border: 1px solid #94a3b8; border-radius: 6px; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; }}
    .badge {{ display: inline-block; background: #e2e8f0; padding: 0.15rem 0.5rem; border-radius: 4px; font-size: 0.85rem; }}
  </style>
</head>
<body>
  <nav>
    <a href="/">Home</a>
    <a href="/users">Users</a>
    <a href="/login">Login</a>
    <a href="/contact">Contact</a>
    <a href="/faq">FAQ</a>
  </nav>
  {body}
</body>
</html>"""


def create_mock_app() -> FastAPI:
    app = FastAPI(title="MockCommunity Site")
    state: dict[str, Any] = {
        "users": copy.deepcopy(_INITIAL_USERS),
        "messages": [],
    }

    def _find_post(post_id: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        for user in state["users"].values():
            for post in user["posts"]:
                if post["id"] == post_id:
                    return user, post
        return None

    @app.post("/api/reset")
    async def reset_state() -> dict[str, str]:
        state["users"] = copy.deepcopy(_INITIAL_USERS)
        state["messages"] = []
        return {"status": "reset"}

    @app.get("/api/users")
    async def api_users(q: str = Query(default="")) -> list[dict[str, Any]]:
        query = q.strip().lower()
        results = []
        for u in state["users"].values():
            if not query or query in u["username"].lower() or query in u["full_name"].lower() or query in u["city"].lower():
                results.append(u)
        return results

    @app.get("/", response_class=HTMLResponse)
    async def home(q: str = Query(default="")) -> str:
        query = q.strip().lower()
        matches = [
            u
            for u in state["users"].values()
            if not query or query in u["username"].lower() or query in u["full_name"].lower() or query in u["city"].lower()
        ]
        cards = "".join(
            f"""<div class="card">
              <h3><a href="/user/{escape(u['username'])}">{escape(u['full_name'])} (@{escape(u['username'])})</a></h3>
              <p><span class="badge">{escape(u['city'])}</span> {escape(u['bio'])}</p>
              <a href="/user/{escape(u['username'])}">View profile ({len(u['posts'])} posts)</a>
            </div>"""
            for u in matches
        ) or "<p>No matching users found.</p>"

        body = f"""
        <h1>MockCommunity Directory</h1>
        <p>Search for a community member to read their posts or leave a comment.</p>
        <form action="/" method="get">
          <input type="text" name="q" value="{escape(q)}" placeholder="Search users by name, handle, or city" aria-label="Search users" />
          <button type="submit">Find User</button>
        </form>
        <h2>Members</h2>
        {cards}
        """
        return _layout("Home", body)

    @app.get("/users", response_class=HTMLResponse)
    async def users_page(q: str = Query(default="")) -> str:
        return await home(q=q)

    @app.get("/user/{username}", response_class=HTMLResponse)
    async def user_profile(username: str) -> HTMLResponse:
        user = state["users"].get(username.lower())
        if user is None:
            return HTMLResponse(_layout("Not Found", "<h1>User not found</h1>"), status_code=404)
        posts_html = "".join(
            f"""<div class="card">
              <h3><a href="/post/{p['id']}">{escape(p['title'])}</a></h3>
              <p>{escape(p['body'])}</p>
              <p class="badge">{len(p['comments'])} comments</p>
              <a href="/post/{p['id']}">Open post</a>
            </div>"""
            for p in user["posts"]
        )
        body = f"""
        <h1>{escape(user['full_name'])} (@{escape(user['username'])})</h1>
        <p><span class="badge">{escape(user['city'])}</span></p>
        <p>{escape(user['bio'])}</p>
        <h2>Posts</h2>
        {posts_html}
        """
        return HTMLResponse(_layout(user["full_name"], body))

    @app.get("/post/{post_id}", response_class=HTMLResponse)
    async def post_detail(post_id: int) -> HTMLResponse:
        found = _find_post(post_id)
        if found is None:
            return HTMLResponse(_layout("Not Found", "<h1>Post not found</h1>"), status_code=404)
        user, post = found
        comments_html = "".join(
            f"<li><strong>@{escape(c['author'])}:</strong> {escape(c['text'])}</li>"
            for c in post["comments"]
        ) or "<li>No comments yet.</li>"

        body = f"""
        <p><a href="/user/{escape(user['username'])}">&larr; Back to @{escape(user['username'])}</a></p>
        <h1>{escape(post['title'])}</h1>
        <div class="card"><p>{escape(post['body'])}</p></div>
        <h2>Comments</h2>
        <ul id="comments-list">{comments_html}</ul>
        <h3>Add a Comment</h3>
        <form action="/post/{post['id']}/comment" method="post">
          <textarea name="comment" placeholder="Write a comment..." aria-label="Write a comment"></textarea>
          <br />
          <button type="submit">Post Comment</button>
        </form>
        """
        return HTMLResponse(_layout(post["title"], body))

    async def _read_form(request: Request) -> dict[str, str]:
        raw = (await request.body()).decode("utf-8")
        parsed = parse_qs(raw, keep_blank_values=True)
        return {k: v[0] if v else "" for k, v in parsed.items()}

    @app.post("/post/{post_id}/comment")
    async def add_comment(post_id: int, request: Request) -> RedirectResponse:
        form = await _read_form(request)
        comment = form.get("comment", "")
        found = _find_post(post_id)
        if found is not None and comment.strip():
            _, post = found
            post["comments"].append({"author": "agent_tester", "text": comment.strip()})
        return RedirectResponse(url=f"/post/{post_id}", status_code=303)

    @app.get("/login", response_class=HTMLResponse)
    async def login_page(error: str = Query(default="")) -> str:
        err_html = f'<p style="color:#dc2626;">{escape(error)}</p>' if error else ""
        body = f"""
        <h1>Member Login</h1>
        {err_html}
        <form action="/login" method="post">
          <label>Username</label><br />
          <input type="text" name="username" placeholder="Username" aria-label="Username" /><br />
          <label>Password</label><br />
          <input type="password" name="password" placeholder="Password" aria-label="Password" /><br />
          <button type="submit">Log In</button>
        </form>
        <p class="badge">Demo credentials: demo / demo123</p>
        """
        return _layout("Login", body)

    @app.post("/login")
    async def login_submit(request: Request) -> RedirectResponse:
        form = await _read_form(request)
        username = form.get("username", "")
        password = form.get("password", "")
        if username.strip() == "demo" and password.strip() == "demo123":
            return RedirectResponse(url="/dashboard", status_code=303)
        return RedirectResponse(url="/login?error=Invalid+credentials", status_code=303)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> str:
        body = """
        <h1>Member Dashboard</h1>
        <div class="card">
          <p>Authentication successful!</p>
          <p>Verification Token: <strong id="token">WELCOME-AGENT-2026</strong></p>
        </div>
        """
        return _layout("Dashboard", body)

    @app.get("/contact", response_class=HTMLResponse)
    async def contact_page(sent: str = Query(default="")) -> str:
        banner = '<div class="card" style="border-color:#16a34a;">Feedback received! Thank you.</div>' if sent else ""
        body = f"""
        <h1>Contact Support</h1>
        {banner}
        <form action="/contact" method="post">
          <input type="text" name="name" placeholder="Your name" aria-label="Your name" /><br />
          <input type="email" name="email" placeholder="Your email" aria-label="Your email" /><br />
          <textarea name="message" placeholder="Write your message..." aria-label="Message"></textarea><br />
          <button type="submit">Send Message</button>
        </form>
        """
        return _layout("Contact", body)

    @app.post("/contact")
    async def contact_submit(request: Request) -> RedirectResponse:
        form = await _read_form(request)
        state["messages"].append(
            {
                "name": form.get("name", ""),
                "email": form.get("email", ""),
                "message": form.get("message", ""),
            }
        )
        return RedirectResponse(url="/contact?sent=1", status_code=303)

    @app.get("/faq", response_class=HTMLResponse)
    async def faq_page() -> str:
        filler = "".join(
            f"<div class='card'><h3>Question {i}</h3><p>MockCommunity helps test safe web automation workflows step by step.</p></div>"
            for i in range(1, 12)
        )
        body = f"""
        <h1>Frequently Asked Questions</h1>
        {filler}
        <div class="card" id="bottom-answer">
          <h3>Final Support Code</h3>
          <p>The official sandbox support code is <strong>MOCK-FAQ-9042</strong>.</p>
        </div>
        """
        return _layout("FAQ", body)

    return app


app = create_mock_app()
