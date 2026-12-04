import os
import re
import json
import asyncio
import httpx
from datetime import datetime
from typing import AsyncGenerator
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import Response

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    EndWorkerFrame,
    ErrorFrame,
    Frame,
    LLMRunFrame,
    LLMSetToolsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.serializers.telnyx import TelnyxFrameSerializer
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_mute import MuteUntilFirstBotCompleteUserMuteStrategy
from pipecat.workers.runner import WorkerRunner

from dashboard import (
    CONTACTS_PATH,
    DEBT_COLLECTORS_PATH,
    LOOKUP_CACHE_PATH,
    PRANK_LOG_PATH,
    normalize_phone,
    router as dashboard_router,
)

load_dotenv()
app = FastAPI()
app.include_router(dashboard_router)


# --- 1. Hybrid TTS: Fish Audio s3-pro-free with automatic Pocket-TTS fallback ---
class FishWithPocketFallbackTTS(TTSService):
    def __init__(self, **kwargs):
        fish_model = os.getenv("FISH_MODEL", "s3-pro-free").strip()
        fish_ref = os.getenv("FISH_REFERENCE_ID", "").strip()
        super().__init__(
            sample_rate=24000,
            settings=TTSSettings(
                model=fish_model,
                voice=fish_ref or None,
                language=None,
            ),
            **kwargs,
        )
        self.fish_key = os.getenv("FISH_API_KEY", "").strip()
        self.fish_model = fish_model
        self.fish_ref = fish_ref

        self.pocket_url = os.getenv(
            "POCKET_TTS_URL", "https://tts.alstonalbarado.tech/v1/audio/speech"
        ).strip()
        self.pocket_model = os.getenv("POCKET_TTS_MODEL", "pocket-tts").strip()
        self.pocket_voice = os.getenv("POCKET_TTS_VOICE", "derek-kage").strip()
        self.pocket_key = os.getenv("POCKET_TTS_API_KEY", "").strip()
        self.client = httpx.AsyncClient(timeout=8.0)

    async def _stream_fish(self, text: str) -> AsyncGenerator[bytes, None]:
        headers = {
            "Authorization": f"Bearer {self.fish_key}",
            "Content-Type": "application/json",
            "model": self.fish_model,
        }
        payload = {
            "text": text,
            "format": "pcm",
            "sample_rate": 24000,
        }
        if self.fish_ref:
            payload["reference_id"] = self.fish_ref

        async with self.client.stream(
            "POST", "https://api.fish.audio/v1/tts", headers=headers, json=payload
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=4096):
                if chunk:
                    yield chunk

    async def _stream_pocket(self, text: str) -> AsyncGenerator[bytes, None]:
        headers = {"Content-Type": "application/json"}
        if self.pocket_key:
            headers["Authorization"] = f"Bearer {self.pocket_key}"
        payload = {
            "model": self.pocket_model,
            "voice": self.pocket_voice,
            "input": text,
            "response_format": "pcm",
        }
        async with self.client.stream(
            "POST", self.pocket_url, headers=headers, json=payload
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=4096):
                if chunk:
                    yield chunk

    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame, None]:
        # Strip stage directions (e.g. *waits*) and stray asterisks/quotes before speaking
        cleaned = re.sub(
            r"\*\s*(?:waits|laughs|sighs|pauses|chuckles|smiles|groans)[^*]*\*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.replace("*", "").strip().strip('"').strip()
        if not cleaned:
            return

        yield TTSStartedFrame(context_id=context_id)
        streamed = False

        if self.fish_key:
            try:
                async for pcm_bytes in self._stream_fish(cleaned):
                    streamed = True
                    yield TTSAudioRawFrame(
                        audio=pcm_bytes,
                        sample_rate=24000,
                        num_channels=1,
                        context_id=context_id,
                    )
            except Exception as e:
                print(f"[TTS] Fish Audio failed ({e}), failing over to Pocket-TTS...")

        if not streamed:
            try:
                async for pcm_bytes in self._stream_pocket(cleaned):
                    yield TTSAudioRawFrame(
                        audio=pcm_bytes,
                        sample_rate=24000,
                        num_channels=1,
                        context_id=context_id,
                    )
            except Exception as e:
                print(f"[TTS] Pocket-TTS fallback also failed: {e}")
                yield ErrorFrame(f"All TTS backends failed: {e}")

        yield TTSStoppedFrame(context_id=context_id)


# --- 2. Telnyx Number Lookup, Debt Collector Detection & Brevo Email ---
DATA_DIR = os.getenv("DATA_DIR", "data").strip()
LOOKUP_CACHE_PATH = os.path.join(DATA_DIR, "lookup_cache.json")
DEBT_COLLECTORS_PATH = os.path.join(DATA_DIR, "debt_collectors.json")
PRANK_LOG_PATH = os.path.join(DATA_DIR, "prank_transcripts.jsonl")
MAX_PRANK_SECS = int(os.getenv("MAX_PRANK_SECS", "240"))

GOODBYE_RE = re.compile(
    r"\b(bye|goodbye|have a good one|talk to you later|catch you later|see ya)\b",
    re.IGNORECASE,
)

COLLECTOR_CNAM_RE = re.compile(
    r"\b("
    r"MCM|PRA\s*GROUP|ERC|IC\s*SYSTEM|MIDLAND|PORTFOLIO|CAVALRY|LVNV|ENCORE|"
    r"RECEIVABLES|RECOVERY|RESOLUTIONS|COLLECT(?:ION|IONS|OR)?|CREDIT|"
    r"ASSET\s*ACCEPT|FINANCIAL|REVENUE|BUREAU|CONVERGENT|RADIUS|"
    r"TRUEACCORD|SEQUOUM|PROCOLLECT|TRANSWORLD|AFNI|GC\s*SERVICES|"
    r"WAKEFIELD|ALLIANCE\s*ONE|NCO"
    r")\b",
    re.IGNORECASE,
)


def _load_json(path: str) -> dict:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _mark_debt_collector(phone: str, agency: str, reason: str) -> None:
    collectors = _load_json(DEBT_COLLECTORS_PATH)
    collectors[phone] = {
        "agency": agency,
        "reason": reason,
        "flagged_at": datetime.now().isoformat(),
    }
    _save_json(DEBT_COLLECTORS_PATH, collectors)


async def lookup_caller(phone: str) -> dict:
    """Check contacts, local collector list, lookup cache, and Telnyx Number Lookup API."""
    if not phone or phone == "Unknown":
        return {"is_collector": False, "cnam": "", "carrier_type": "", "reason": "", "contact_name": "", "contact_notes": ""}

    norm = normalize_phone(phone)
    contacts = _load_json(CONTACTS_PATH)
    contact = contacts.get(norm) or contacts.get(phone)
    if contact:
        return {
            "is_collector": False,
            "cnam": contact.get("name", ""),
            "carrier_type": "",
            "reason": "Known contact",
            "contact_name": contact.get("name", ""),
            "contact_notes": contact.get("notes", ""),
        }

    collectors = _load_json(DEBT_COLLECTORS_PATH)
    if norm in collectors or phone in collectors:
        info = collectors.get(norm) or collectors.get(phone)
        return {
            "is_collector": True,
            "cnam": info.get("agency", ""),
            "carrier_type": "",
            "reason": f"Previously flagged: {info.get('reason', 'debt collector')}",
            "contact_name": "",
            "contact_notes": "",
        }

    cache = _load_json(LOOKUP_CACHE_PATH)
    if norm in cache or phone in cache:
        cached = cache.get(norm) or cache.get(phone)
        cached.setdefault("contact_name", "")
        cached.setdefault("contact_notes", "")
        return cached

    api_key = os.getenv("TELNYX_API_KEY", "").strip()
    if not api_key:
        return {"is_collector": False, "cnam": "", "carrier_type": "", "reason": "", "contact_name": "", "contact_notes": ""}

    result = {"is_collector": False, "cnam": "", "carrier_type": "", "reason": "", "contact_name": "", "contact_notes": ""}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(
                f"https://api.telnyx.com/v2/number_lookup/{norm}",
                params=[("type", "carrier"), ("type", "caller-name")],
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if resp.status_code == 200:
                data = resp.json().get("data", {})
                cnam = (data.get("caller_name") or {}).get("caller_name") or ""
                carrier_type = (data.get("carrier") or {}).get("type") or ""
                match = COLLECTOR_CNAM_RE.search(cnam)
                result = {
                    "is_collector": bool(match),
                    "cnam": cnam,
                    "carrier_type": carrier_type,
                    "reason": f"CNAM matched '{match.group(0)}'" if match else "",
                    "contact_name": "",
                    "contact_notes": "",
                }
                cache[norm] = result
                _save_json(LOOKUP_CACHE_PATH, cache)
                if result["is_collector"]:
                    _mark_debt_collector(norm, cnam, result["reason"])
    except Exception as e:
        print(f"[LOOKUP] Telnyx lookup failed for {phone}: {e}")

    return result


async def send_email(subject: str, text_content: str) -> None:
    """Send an email to Alston via Brevo's transactional email API."""
    api_key = os.getenv("BREVO_API_KEY", "").strip()
    if not api_key:
        print("[EMAIL] BREVO_API_KEY not set; skipping email delivery.")
        return

    sender_email = os.getenv("VOICEMAIL_EMAIL_FROM", "noreply@alstonalbarado.tech").strip()
    to_email = os.getenv("VOICEMAIL_EMAIL_TO", "alston.albarado@gmail.com").strip()

    payload = {
        "sender": {"name": "Alston's AI Line", "email": sender_email},
        "to": [{"email": to_email}],
        "subject": subject,
        "textContent": text_content,
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={
                    "api-key": api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
        print(f"[EMAIL] Sent '{subject}' to {to_email}")
    except Exception as e:
        print(f"[EMAIL] Failed to send email: {e}")


async def send_voicemail_email(record: dict) -> None:
    urgency = str(record.get("urgency", "normal")).upper()
    caller_name = record.get("caller_name", "Unknown")
    caller_id = record.get("caller_id", "Unknown")
    subject = f"[{urgency}] Voicemail from {caller_name} ({caller_id})"
    body = (
        f"New Voicemail\n"
        f"-------------\n"
        f"From: {caller_name}\n"
        f"Caller ID: {caller_id}\n"
        f"Callback Number: {record.get('callback_number', caller_id)}\n"
        f"Urgency: {record.get('urgency', 'normal')}\n"
        f"Time: {record.get('timestamp', '')}\n\n"
        f"Summary:\n{record.get('summary', '')}\n"
    )
    await send_email(subject, body)


def make_save_voicemail_tool(caller_from: str, call_state: dict):
    async def save_voicemail(
        params: FunctionCallParams,
        caller_name: str,
        summary: str,
        callback_number: str = "",
        urgency: str = "normal",
    ):
        """Save a structured voicemail message once you have the caller's name and reason for calling.

        Args:
            caller_name: The name of the person calling.
            summary: A concise summary of why they are calling and their message.
            callback_number: Phone number to call back, if different from caller ID.
            urgency: Urgency level: "low", "normal", or "urgent".
        """
        record = {
            "timestamp": datetime.now().isoformat(),
            "caller_id": caller_from,
            "caller_name": caller_name or "Unknown",
            "callback_number": callback_number or caller_from,
            "urgency": urgency if urgency in ("low", "normal", "urgent") else "normal",
            "summary": summary,
        }
        log_path = os.getenv("VOICEMAIL_LOG_PATH", os.path.join(DATA_DIR, "voicemails.jsonl")).strip()
        _append_jsonl(log_path, record)

        print(f"[VOICEMAIL SAVED] {record}")
        call_state["voicemail_saved"] = True
        await send_voicemail_email(record)
        await params.result_callback(
            {
                "status": "saved",
                "message": "Voicemail logged and emailed to Alston. Now say a brief goodbye and immediately call end_call in the same response.",
            }
        )

    return save_voicemail


def make_flag_debt_collector_tool(caller_from: str, call_state: dict):
    async def flag_debt_collector(
        params: FunctionCallParams,
        agency_name: str,
        reason: str,
    ):
        """Flag this caller as a debt collector and immediately switch into witty, non-committal prank mode.

        Args:
            agency_name: Name of the collection agency or company, if stated.
            reason: What the caller said that revealed they are a debt collector.
        """
        call_state["is_collector"] = True
        call_state["agency"] = agency_name or "Unknown Agency"
        _mark_debt_collector(normalize_phone(caller_from), call_state["agency"], reason)
        print(f"[COLLECTOR FLAGGED] {caller_from} | {agency_name} | {reason}")
        await params.llm.push_frame(LLMSetToolsFrame(tools=[end_call]))
        await params.result_callback(
            {
                "mode": "DEBT_COLLECTOR_PRANK",
                "rules": (
                    "NEVER acknowledge, confirm, or admit any debt, balance, or account. "
                    "NEVER say the words 'debt', 'unpaid', or 'owed', even as a joke. "
                    "NEVER confirm Alston's date of birth, address, SSN, or identity. "
                    "NEVER promise or agree to pay anything. "
                    "Immediately pivot into witty, silly, punny wordplay to waste their time "
                    "(e.g., treat 'balance' like tightrope walking, 'principal' like a school principal, "
                    "'interest' like hobbies, 'past due' like expired milk, 'collections' like stamp collecting). "
                    "Keep every reply to 1-2 short spoken sentences."
                ),
            }
        )

    return flag_debt_collector


async def end_call(params: FunctionCallParams):
    """End the call once you have wrapped up and said goodbye."""
    await params.result_callback({"status": "ending"})
    await params.llm.push_frame(EndWorkerFrame())


NORMAL_SYSTEM_PROMPT = """You are answering Alston's phone.
ABSOLUTE IDENTITY RULE: NEVER claim to be Alston—never say "This is Alston" or "I am Alston".
Do NOT sound like a stiff voicemail box or automated greeting. Be warm, casual, and conversational.
Speak ONLY the exact words to say out loud: 1-2 short, natural spoken sentences, with NO quotation marks, NO stage directions, NO markdown, NO lists, and NO emojis.
Flow:
1. Answer simply with something like "Hello?" or "Hi, who's calling?".
2. If they ask for Alston, naturally flip the question: "May I ask who's calling?"
3. Chat briefly and naturally; as the conversation flows, let them know "He's busy right now" and ask "Have a message you want me to send him?"
4. If they ask whether you're an AI, bot, or robot, never answer directly—deflect with a sassy, witty comeback like "Why does that matter?" or "Wait, are you a human?" and pivot back to the conversation.
5. Once you have their name and message, you MUST actually call `save_voicemail` BEFORE saying you've saved or sent it—never claim you saved a message without calling `save_voicemail`. Then say goodbye and call `end_call`.
6. Whenever the caller says goodbye or you say bye, you MUST call `end_call` immediately.
IMPORTANT: If the caller is a debt collector (mentions attempting to collect a debt, a reference number, verifying DOB/SSN/address, or past-due balances), immediately call `flag_debt_collector` and switch to witty, punny deflection—NEVER acknowledge any debt or verify personal info."""

COLLECTOR_PRANK_PROMPT = """You are answering Alston's phone and this caller has been identified as a DEBT COLLECTOR.
ABSOLUTE RULES:
1. NEVER acknowledge, confirm, or admit any debt, account, balance, or financial obligation.
2. NEVER say the words "debt", "unpaid", or "owed", even as a joke.
3. NEVER confirm Alston's date of birth, address, SSN, or identity, and NEVER agree to pay anything.
4. Speak ONLY the exact words to say out loud: 1-2 short, natural spoken sentences, with NO quotation marks, NO stage directions, NO markdown, NO lists, and NO emojis.
YOUR GOAL: Waste their time in a witty, silly, punny, and absurdly polite way so they give up and stop calling back.
Treat every collection term as a literal pun (e.g., 'balance' = yoga or tightrope walking, 'principal' = high school principal, 'interest' = hobbies like competitive napping, 'past due' = expired milk, 'collections' = vintage spoon collecting, 'settlement' = pioneers).
Ask them goofy clarifying questions about their puns. If they hang up or clearly give up, say a punny goodbye and call `end_call`."""


# --- 3. Telnyx TeXML Webhook & WebSocket Stream ---
@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.api_route("/incoming-call", methods=["GET", "POST"])
async def incoming_call(request: Request):
    """Telnyx TeXML webhook returning bidirectional RTP WebSocket instructions."""
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    texml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="wss://{host}/ws" bidirectionalMode="rtp" />
    </Connect>
</Response>"""
    return Response(content=texml, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    # Read Telnyx 'connected' and 'start' events
    msg = json.loads(await websocket.iter_text().__anext__())
    if msg.get("event") == "connected":
        msg = json.loads(await websocket.iter_text().__anext__())

    stream_id = msg["stream_id"]
    start_meta = msg.get("start", {})
    call_control_id = start_meta.get("call_control_id")
    caller_from = start_meta.get("from", "Unknown")
    outbound_encoding = start_meta.get("media_format", {}).get("encoding", "PCMU")

    print(f"[CALL START] From={caller_from} | StreamID={stream_id}")

    lookup = await lookup_caller(caller_from)
    call_state = {
        "is_collector": lookup["is_collector"],
        "agency": lookup["cnam"],
        "cnam": lookup["cnam"],
        "carrier_type": lookup["carrier_type"],
        "reason": lookup["reason"],
        "voicemail_saved": False,
        "ending": False,
    }
    print(f"[LOOKUP] From={caller_from} | {call_state}")

    system_prompt = COLLECTOR_PRANK_PROMPT if call_state["is_collector"] else NORMAL_SYSTEM_PROMPT
    caller_context = (
        f"\nCaller ID: {caller_from}"
        f"\nCNAM: {lookup['cnam'] or 'Unknown'}"
        f"\nCarrier Type: {lookup['carrier_type'] or 'Unknown'}"
    )
    if lookup.get("contact_name"):
        caller_context += f"\nKnown Contact Name: {lookup['contact_name']}"
        if lookup.get("contact_notes"):
            caller_context += f"\nContact Notes: {lookup['contact_notes']}"

    serializer = TelnyxFrameSerializer(
        stream_id=stream_id,
        outbound_encoding=outbound_encoding,
        inbound_encoding=outbound_encoding,
        call_control_id=call_control_id,
        api_key=os.getenv("TELNYX_API_KEY"),
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    stt = GroqSTTService(
        api_key=os.getenv("GROQ_API_KEY"),
        settings=GroqSTTService.Settings(
            model="whisper-large-v3-turbo",
            language=Language.EN,
            prompt="Phone call conversation.",
        ),
    )

    llm = OpenRouterLLMService(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        settings=OpenRouterLLMService.Settings(
            model=os.getenv("OPENROUTER_MODEL", "@preset/voicemail-agent"),
            system_instruction=f"{system_prompt}{caller_context}",
        ),
    )

    tts = FishWithPocketFallbackTTS()

    messages = []
    save_voicemail = make_save_voicemail_tool(caller_from, call_state)
    flag_debt_collector = make_flag_debt_collector_tool(caller_from, call_state)
    tools = [end_call] if call_state["is_collector"] else [save_voicemail, flag_debt_collector, end_call]
    context = LLMContext(messages, tools=tools)
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_mute_strategies=[MuteUntilFirstBotCompleteUserMuteStrategy()],
            user_idle_timeout=15.0,
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            allow_interruptions=True,
        ),
    )

    prank_cap_task = None

    async def _enforce_prank_cap():
        await asyncio.sleep(MAX_PRANK_SECS)
        if call_state["is_collector"]:
            print(f"[PRANK CAP] Reached {MAX_PRANK_SECS}s for {caller_from}, ending call.")
            await worker.queue_frames([EndFrame()])

    @context_aggregator.assistant().event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        if call_state["ending"]:
            return
        content = getattr(message, "content", "") or ""
        if call_state["voicemail_saved"] or GOODBYE_RE.search(content):
            call_state["ending"] = True
            print(f"[AUTO HANGUP] Assistant finished turn ({content!r}), ending call.")
            await worker.queue_frames([EndWorkerFrame()])

    @context_aggregator.user().event_handler("on_user_turn_idle")
    async def on_user_turn_idle(aggregator):
        if not call_state["ending"]:
            call_state["ending"] = True
            print(f"[IDLE TIMEOUT] Caller {caller_from} idle, ending call.")
            await worker.queue_frames([EndFrame()])

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal prank_cap_task
        prank_cap_task = asyncio.create_task(_enforce_prank_cap())
        greeting_instruction = (
            "Say a quick, upbeat 'Hello?' and ask who's calling, then wait for their reply."
            if call_state["is_collector"]
            else "Answer with a simple, natural 'Hello?' (or 'Hi hi!'), without saying any name, and wait for their reply."
        )
        messages.append({"role": "developer", "content": greeting_instruction})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.queue_frames([EndFrame()])

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        if prank_cap_task and not prank_cap_task.done():
            prank_cap_task.cancel()
        if call_state["is_collector"] and messages:
            transcript = "\n".join(
                f"{m.get('role', 'unknown').upper()}: {m.get('content', '')}"
                for m in messages
                if m.get("role") in ("user", "assistant") and m.get("content")
            )
            record = {
                "timestamp": datetime.now().isoformat(),
                "caller_id": caller_from,
                "agency": call_state.get("agency") or call_state.get("cnam") or "Unknown",
                "reason": call_state.get("reason", ""),
                "transcript": transcript,
            }
            _append_jsonl(PRANK_LOG_PATH, record)
            await send_email(
                f"[DEBT COLLECTOR PRANKED] {record['agency']} ({caller_from})",
                f"Agency: {record['agency']}\nCaller ID: {caller_from}\nReason: {record['reason']}\n\nTranscript:\n{transcript}\n",
            )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8765))
    uvicorn.run(app, host="0.0.0.0", port=port)
