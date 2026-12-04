import json
import os
import re
import secrets
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

DATA_DIR = os.getenv("DATA_DIR", "data").strip()
CONTACTS_PATH = os.path.join(DATA_DIR, "contacts.json")
DEBT_COLLECTORS_PATH = os.path.join(DATA_DIR, "debt_collectors.json")
LOOKUP_CACHE_PATH = os.path.join(DATA_DIR, "lookup_cache.json")
VOICEMAIL_LOG_PATH = os.getenv("VOICEMAIL_LOG_PATH", os.path.join(DATA_DIR, "voicemails.jsonl")).strip()
PRANK_LOG_PATH = os.path.join(DATA_DIR, "prank_transcripts.jsonl")

router = APIRouter()
security = HTTPBasic(auto_error=False)


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    if phone.strip().startswith("+"):
        return f"+{digits}"
    return phone.strip()


def load_json(path: str) -> dict:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_jsonl(path: str, limit: int = 100) -> list[dict]:
    try:
        with open(path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        items = []
        for line in reversed(lines[-limit:]):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return items
    except FileNotFoundError:
        return []


def require_auth(credentials: Optional[HTTPBasicCredentials] = Depends(security)):
    password = os.getenv("DASHBOARD_PASSWORD", "").strip()
    if not password:
        return True
    if not credentials or not secrets.compare_digest(credentials.password, password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    return True


class ContactIn(BaseModel):
    phone: str
    name: str
    notes: str = ""


class CollectorIn(BaseModel):
    phone: str
    agency: str = "Manual Flag"
    reason: str = "Added via dashboard"


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(_: bool = Depends(require_auth)):
    has_pw = bool(os.getenv("DASHBOARD_PASSWORD", "").strip())
    warn_banner = (
        ""
        if has_pw
        else '<div class="warn">Set <code>DASHBOARD_PASSWORD</code> in <code>.env</code> to protect this dashboard.</div>'
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alston AI Line — Dashboard</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a23; --border:#262b38; --text:#e6e8ef; --muted:#9aa3b2; --accent:#4f8cff; --danger:#ef4444; --ok:#22c55e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; max-width:1100px; margin:0 auto; }}
  h1 {{ font-size:1.4rem; margin:0 0 6px; }}
  .sub {{ color:var(--muted); font-size:.9rem; margin-bottom:20px; }}
  .warn {{ background:#3b2608; border:1px solid #92400e; color:#fde68a; padding:10px 14px; border-radius:8px; margin-bottom:16px; font-size:.88rem; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }}
  .tab {{ background:var(--card); border:1px solid var(--border); color:var(--muted); padding:8px 14px; border-radius:8px; cursor:pointer; font-size:.9rem; }}
  .tab.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .panel {{ display:none; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .panel.active {{ display:block; }}
  form {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
  input {{ background:#0f1117; border:1px solid var(--border); color:var(--text); padding:8px 10px; border-radius:6px; font-size:.88rem; flex:1; min-width:150px; }}
  button {{ background:var(--accent); color:#fff; border:none; padding:8px 14px; border-radius:6px; cursor:pointer; font-size:.88rem; }}
  button.del {{ background:transparent; border:1px solid var(--danger); color:var(--danger); padding:4px 10px; font-size:.8rem; }}
  button.del:hover {{ background:var(--danger); color:#fff; }}
  table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; font-size:.8rem; text-transform:uppercase; }}
  pre {{ white-space:pre-wrap; margin:0; font-family:ui-monospace,monospace; font-size:.8rem; color:#cbd5e1; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:.75rem; background:#1e293b; color:#93c5fd; }}
  .badge.spam {{ background:#3f1515; color:#fca5a5; }}
</style>
</head>
<body>
  <h1>Alston AI Line — Call &amp; Screening Dashboard</h1>
  <div class="sub">Manage trusted contacts, flagged debt collectors, Telnyx lookup cache, voicemails, and prank transcripts.</div>
  {warn_banner}
  <div class="tabs">
    <button class="tab active" onclick="showTab('contacts', this)">Contacts (<span id="cnt-contacts">0</span>)</button>
    <button class="tab" onclick="showTab('collectors', this)">Debt Collectors (<span id="cnt-collectors">0</span>)</button>
    <button class="tab" onclick="showTab('voicemails', this)">Voicemails (<span id="cnt-voicemails">0</span>)</button>
    <button class="tab" onclick="showTab('pranks', this)">Prank Transcripts (<span id="cnt-pranks">0</span>)</button>
    <button class="tab" onclick="showTab('cache', this)">Lookup Cache (<span id="cnt-cache">0</span>)</button>
  </div>

  <div id="contacts" class="panel active">
    <form onsubmit="addContact(event)">
      <input id="c-phone" placeholder="Phone (+18085551234)" required>
      <input id="c-name" placeholder="Name (e.g. Mom)" required>
      <input id="c-notes" placeholder="Notes (optional, e.g. Best friend)">
      <button type="submit">Add / Update Contact</button>
    </form>
    <table><thead><tr><th>Phone</th><th>Name</th><th>Notes</th><th></th></tr></thead><tbody id="tb-contacts"></tbody></table>
  </div>

  <div id="collectors" class="panel">
    <form onsubmit="addCollector(event)">
      <input id="d-phone" placeholder="Phone (+18005551234)" required>
      <input id="d-agency" placeholder="Agency (e.g. PRA Group)">
      <input id="d-reason" placeholder="Reason">
      <button type="submit">Flag Collector</button>
    </form>
    <table><thead><tr><th>Phone</th><th>Agency</th><th>Reason</th><th>Flagged At</th><th></th></tr></thead><tbody id="tb-collectors"></tbody></table>
  </div>

  <div id="voicemails" class="panel">
    <table><thead><tr><th>Time</th><th>Caller</th><th>Number</th><th>Urgency</th><th>Summary</th></tr></thead><tbody id="tb-voicemails"></tbody></table>
  </div>

  <div id="pranks" class="panel">
    <table><thead><tr><th>Time</th><th>Agency</th><th>Number</th><th>Transcript</th></tr></thead><tbody id="tb-pranks"></tbody></table>
  </div>

  <div id="cache" class="panel">
    <table><thead><tr><th>Phone</th><th>CNAM</th><th>Carrier</th><th>Collector?</th><th></th></tr></thead><tbody id="tb-cache"></tbody></table>
  </div>

<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function esc(s) {{ return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}

async function loadAll() {{
  const data = await (await fetch('/api/dashboard/data')).json();

  const cEntries = Object.entries(data.contacts || {{}});
  document.getElementById('cnt-contacts').textContent = cEntries.length;
  document.getElementById('tb-contacts').innerHTML = cEntries.map(([phone, c]) =>
    `<tr><td><code>${{esc(phone)}}</code></td><td>${{esc(c.name)}}</td><td>${{esc(c.notes)}}</td><td><button class="del" onclick="delItem('contacts','${{encodeURIComponent(phone)}}')">Delete</button></td></tr>`
  ).join('') || '<tr><td colspan="4" style="color:var(--muted)">No contacts yet.</td></tr>';

  const dEntries = Object.entries(data.debt_collectors || {{}});
  document.getElementById('cnt-collectors').textContent = dEntries.length;
  document.getElementById('tb-collectors').innerHTML = dEntries.map(([phone, d]) =>
    `<tr><td><code>${{esc(phone)}}</code></td><td>${{esc(d.agency)}}</td><td>${{esc(d.reason)}}</td><td>${{esc((d.flagged_at||'').slice(0,19))}}</td><td><button class="del" onclick="delItem('collectors','${{encodeURIComponent(phone)}}')">Unflag</button></td></tr>`
  ).join('') || '<tr><td colspan="5" style="color:var(--muted)">No flagged debt collectors.</td></tr>';

  const vms = data.voicemails || [];
  document.getElementById('cnt-voicemails').textContent = vms.length;
  document.getElementById('tb-voicemails').innerHTML = vms.map(v =>
    `<tr><td>${{esc((v.timestamp||'').slice(0,19))}}</td><td>${{esc(v.caller_name)}}</td><td><code>${{esc(v.caller_id)}}</code></td><td><span class="badge">${{esc(v.urgency)}}</span></td><td>${{esc(v.summary)}}</td></tr>`
  ).join('') || '<tr><td colspan="5" style="color:var(--muted)">No voicemails yet.</td></tr>';

  const pranks = data.pranks || [];
  document.getElementById('cnt-pranks').textContent = pranks.length;
  document.getElementById('tb-pranks').innerHTML = pranks.map(p =>
    `<tr><td>${{esc((p.timestamp||'').slice(0,19))}}</td><td><span class="badge spam">${{esc(p.agency)}}</span></td><td><code>${{esc(p.caller_id)}}</code></td><td><pre>${{esc(p.transcript)}}</pre></td></tr>`
  ).join('') || '<tr><td colspan="4" style="color:var(--muted)">No prank transcripts yet.</td></tr>';

  const cacheEntries = Object.entries(data.lookup_cache || {{}});
  document.getElementById('cnt-cache').textContent = cacheEntries.length;
  document.getElementById('tb-cache').innerHTML = cacheEntries.map(([phone, l]) =>
    `<tr><td><code>${{esc(phone)}}</code></td><td>${{esc(l.cnam)}}</td><td>${{esc(l.carrier_type)}}</td><td>${{l.is_collector ? '<span class="badge spam">Yes</span>' : 'No'}}</td><td><button class="del" onclick="delItem('cache','${{encodeURIComponent(phone)}}')">Clear</button></td></tr>`
  ).join('') || '<tr><td colspan="5" style="color:var(--muted)">Cache is empty.</td></tr>';
}}

async function addContact(e) {{
  e.preventDefault();
  await fetch('/api/dashboard/contacts', {{
    method:'POST', headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify({{ phone: document.getElementById('c-phone').value, name: document.getElementById('c-name').value, notes: document.getElementById('c-notes').value }})
  }});
  e.target.reset();
  loadAll();
}}

async function addCollector(e) {{
  e.preventDefault();
  await fetch('/api/dashboard/collectors', {{
    method:'POST', headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify({{ phone: document.getElementById('d-phone').value, agency: document.getElementById('d-agency').value || 'Manual Flag', reason: document.getElementById('d-reason').value || 'Added via dashboard' }})
  }});
  e.target.reset();
  loadAll();
}}

async function delItem(kind, phone) {{
  await fetch(`/api/dashboard/${{kind}}/${{phone}}`, {{ method:'DELETE' }});
  loadAll();
}}

loadAll();
</script>
</body>
</html>"""
    return HTMLResponse(html)


@router.get("/api/dashboard/data")
async def get_dashboard_data(_: bool = Depends(require_auth)):
    return {
        "contacts": load_json(CONTACTS_PATH),
        "debt_collectors": load_json(DEBT_COLLECTORS_PATH),
        "lookup_cache": load_json(LOOKUP_CACHE_PATH),
        "voicemails": load_jsonl(VOICEMAIL_LOG_PATH),
        "pranks": load_jsonl(PRANK_LOG_PATH),
    }


@router.post("/api/dashboard/contacts")
async def upsert_contact(item: ContactIn, _: bool = Depends(require_auth)):
    phone = normalize_phone(item.phone)
    contacts = load_json(CONTACTS_PATH)
    contacts[phone] = {
        "name": item.name.strip(),
        "notes": item.notes.strip(),
        "updated_at": datetime.now().isoformat(),
    }
    save_json(CONTACTS_PATH, contacts)
    return {"status": "ok", "phone": phone}


@router.delete("/api/dashboard/contacts/{phone}")
async def delete_contact(phone: str, _: bool = Depends(require_auth)):
    contacts = load_json(CONTACTS_PATH)
    norm = normalize_phone(phone)
    removed = contacts.pop(phone, None) or contacts.pop(norm, None)
    save_json(CONTACTS_PATH, contacts)
    return {"status": "ok", "removed": bool(removed)}


@router.post("/api/dashboard/collectors")
async def upsert_collector(item: CollectorIn, _: bool = Depends(require_auth)):
    phone = normalize_phone(item.phone)
    collectors = load_json(DEBT_COLLECTORS_PATH)
    collectors[phone] = {
        "agency": item.agency.strip(),
        "reason": item.reason.strip(),
        "flagged_at": datetime.now().isoformat(),
    }
    save_json(DEBT_COLLECTORS_PATH, collectors)
    return {"status": "ok", "phone": phone}


@router.delete("/api/dashboard/collectors/{phone}")
async def delete_collector(phone: str, _: bool = Depends(require_auth)):
    collectors = load_json(DEBT_COLLECTORS_PATH)
    norm = normalize_phone(phone)
    removed = collectors.pop(phone, None) or collectors.pop(norm, None)
    save_json(DEBT_COLLECTORS_PATH, collectors)
    return {"status": "ok", "removed": bool(removed)}


@router.delete("/api/dashboard/cache/{phone}")
async def delete_cache_entry(phone: str, _: bool = Depends(require_auth)):
    cache = load_json(LOOKUP_CACHE_PATH)
    norm = normalize_phone(phone)
    removed = cache.pop(phone, None) or cache.pop(norm, None)
    save_json(LOOKUP_CACHE_PATH, cache)
    return {"status": "ok", "removed": bool(removed)}
