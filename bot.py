import os
import json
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
from pipecat.workers.runner import WorkerRunner

load_dotenv()
app = FastAPI()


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
        yield TTSStartedFrame(context_id=context_id)
        streamed = False

        if self.fish_key:
            try:
                async for pcm_bytes in self._stream_fish(text):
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
                async for pcm_bytes in self._stream_pocket(text):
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


# --- 2. Agentic Voicemail Tool & Brevo Email Delivery ---
async def send_voicemail_email(record: dict) -> None:
    """Send a saved voicemail record to Alston via Brevo's transactional email API."""
    api_key = os.getenv("BREVO_API_KEY", "").strip()
    if not api_key:
        print("[EMAIL] BREVO_API_KEY not set; skipping email delivery.")
        return

    sender_email = os.getenv("VOICEMAIL_EMAIL_FROM", "noreply@alstonalbarado.tech").strip()
    to_email = os.getenv("VOICEMAIL_EMAIL_TO", "alston.albarado@gmail.com").strip()
    urgency = str(record.get("urgency", "normal")).upper()
    caller_name = record.get("caller_name", "Unknown")
    caller_id = record.get("caller_id", "Unknown")

    payload = {
        "sender": {"name": "Alston's AI Voicemail", "email": sender_email},
        "to": [{"email": to_email}],
        "subject": f"[{urgency}] Voicemail from {caller_name} ({caller_id})",
        "textContent": (
            f"New Voicemail\n"
            f"-------------\n"
            f"From: {caller_name}\n"
            f"Caller ID: {caller_id}\n"
            f"Callback Number: {record.get('callback_number', caller_id)}\n"
            f"Urgency: {record.get('urgency', 'normal')}\n"
            f"Time: {record.get('timestamp', '')}\n\n"
            f"Summary:\n{record.get('summary', '')}\n"
        ),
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
        print(f"[EMAIL] Voicemail sent to {to_email}")
    except Exception as e:
        print(f"[EMAIL] Failed to send voicemail email: {e}")


def make_save_voicemail_tool(caller_from: str):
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
        log_path = os.getenv("VOICEMAIL_LOG_PATH", "data/voicemails.jsonl").strip()
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        print(f"[VOICEMAIL SAVED] {record}")
        await send_voicemail_email(record)
        await params.result_callback(
            {"status": "saved", "message": "Voicemail logged and emailed to Alston."}
        )

    return save_voicemail


async def end_call(params: FunctionCallParams):
    """End the call once you have confirmed the voicemail is saved and said goodbye."""
    await params.result_callback({"status": "ending"})
    await params.llm.push_frame(EndWorkerFrame())


SYSTEM_PROMPT = """You are Alston's personal AI voicemail assistant.
Alston is unavailable to take the call right now. Keep every reply to 1-2 short, natural spoken sentences—never use markdown, lists, or emojis.
Ask who is calling and what they're calling about. Once you have their name and message, call `save_voicemail`, confirm you've passed the message along, say goodbye, and call `end_call`."""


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
        ),
    )

    llm = OpenRouterLLMService(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        settings=OpenRouterLLMService.Settings(
            model=os.getenv("OPENROUTER_MODEL", "@preset/voicemail-agent"),
            system_instruction=f"{SYSTEM_PROMPT}\nCaller ID phone number: {caller_from}",
        ),
    )

    tts = FishWithPocketFallbackTTS()

    messages = []
    save_voicemail = make_save_voicemail_tool(caller_from)
    context = LLMContext(messages, tools=[save_voicemail, end_call])
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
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

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        messages.append(
            {
                "role": "developer",
                "content": "Greet the caller briefly, let them know they've reached Alston's AI assistant, and ask who is calling and how you can help.",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.queue_frames([EndFrame()])

    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8765))
    uvicorn.run(app, host="0.0.0.0", port=port)
