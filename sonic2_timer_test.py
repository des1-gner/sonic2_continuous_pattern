"""
Nova Sonic 2 Timer Test — With Session Continuation
=====================================================
Reproduces the ~24 minute audio degradation issue (AWS RequestID: 026a02e1-ba3e-4c55-b070-0ed00d791926).

This script automatically reconnects sessions every ~6 minutes (before the 8-min
AWS limit) so the conversation can run indefinitely. A live timer tracks elapsed
time so you can observe when audio quality degrades.

Usage:
    python sonic2_timer_test.py

Prerequisites:
    - AWS credentials configured (Isengard, env vars, or ~/.aws/credentials)
    - pip install aws-sdk-bedrock-runtime smithy-aws-core pyaudio boto3

Press Enter at any time to stop the session.
"""

import os
import asyncio
import base64
import json
import uuid
import time
import sys
import pyaudio
import boto3
from collections import deque
from aws_sdk_bedrock_runtime.client import (
    BedrockRuntimeClient,
    InvokeModelWithBidirectionalStreamOperationInput,
)
from aws_sdk_bedrock_runtime.models import (
    InvokeModelWithBidirectionalStreamInputChunk,
    BidirectionalInputPayloadPart,
)
from aws_sdk_bedrock_runtime.config import Config, HTTPAuthSchemeResolver, SigV4AuthScheme
from smithy_aws_core.identity import AWSCredentialsIdentity

# Audio configuration
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK_SIZE = 1024

# Session continuation config
TRANSITION_THRESHOLD_SECONDS = 360  # Start transition at 6 minutes
AUDIO_BUFFER_DURATION_SECONDS = 3   # Buffer 3s of audio during transition


class Boto3CredentialsResolver:
    """
    IdentityResolver that sources AWS credentials from boto3's credential chain.
    Picks up Isengard-assumed roles, env vars, ~/.aws/credentials, instance profiles, etc.
    """

    def __init__(self):
        self._session = boto3.Session()

    async def get_identity(self, **kwargs):
        credentials = self._session.get_credentials()
        if credentials is None:
            raise ValueError("No AWS credentials found via boto3 session")
        frozen = credentials.get_frozen_credentials()
        return AWSCredentialsIdentity(
            access_key_id=frozen.access_key,
            secret_access_key=frozen.secret_key,
            session_token=frozen.token,
        )


class AudioBuffer:
    """Circular buffer for storing audio chunks during session transitions."""

    def __init__(self, max_duration_seconds=3, sample_rate=16000, sample_width=2):
        self.max_buffer_size = int(max_duration_seconds * sample_rate * sample_width)
        self.buffer = deque()
        self.total_size = 0

    def add_chunk(self, audio_chunk):
        self.buffer.append(audio_chunk)
        self.total_size += len(audio_chunk)
        while self.total_size > self.max_buffer_size and self.buffer:
            removed = self.buffer.popleft()
            self.total_size -= len(removed)

    def get_all_chunks(self):
        return list(self.buffer)

    def clear(self):
        self.buffer.clear()
        self.total_size = 0

    def is_empty(self):
        return len(self.buffer) == 0


class ConversationHistory:
    """Tracks conversation text for replay on session transitions."""

    def __init__(self, max_messages=50):
        self.messages = deque(maxlen=max_messages)

    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})

    def get_history_events(self, prompt_name):
        """Generate Bedrock events to replay conversation history."""
        events = []

        # Find the first USER message — Nova Sonic requires history to start with USER
        messages_list = list(self.messages)
        first_user_idx = None
        for i, msg in enumerate(messages_list):
            if msg["role"] == "USER":
                first_user_idx = i
                break

        # If no user message found, skip history replay entirely
        if first_user_idx is None:
            return events

        # Only replay from the first USER message onward
        for msg in messages_list[first_user_idx:]:
            content_name = str(uuid.uuid4())
            role = msg["role"].upper()
            content = msg["content"]

            events.append(json.dumps({
                "event": {
                    "contentStart": {
                        "promptName": prompt_name,
                        "contentName": content_name,
                        "type": "TEXT",
                        "role": role,
                        "interactive": False,
                        "textInputConfiguration": {"mediaType": "text/plain"},
                    }
                }
            }))
            events.append(json.dumps({
                "event": {
                    "textInput": {
                        "promptName": prompt_name,
                        "contentName": content_name,
                        "content": content,
                    }
                }
            }))
            events.append(json.dumps({
                "event": {
                    "contentEnd": {
                        "promptName": prompt_name,
                        "contentName": content_name,
                    }
                }
            }))
        return events


class NovaSonicSession:
    """A single Nova Sonic 2 streaming session."""

    def __init__(self, region="us-east-1", model_id="amazon.nova-2-sonic-v1:0"):
        self.model_id = model_id
        self.region = region
        self.client = None
        self.stream = None
        self.is_active = False
        self.prompt_name = str(uuid.uuid4())
        self.content_name = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())
        self.audio_queue = asyncio.Queue()
        self.start_time = None
        self.response_task = None
        self.display_assistant_text = False
        self.role = None

    def _initialize_client(self):
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{self.region}.amazonaws.com",
            region=self.region,
            aws_credentials_identity_resolver=Boto3CredentialsResolver(),
            auth_scheme_resolver=HTTPAuthSchemeResolver(),
            auth_schemes={"aws.auth#sigv4": SigV4AuthScheme(service="bedrock")},
        )
        self.client = BedrockRuntimeClient(config=config)

    async def send_event(self, event_json):
        if not self.stream or not self.is_active:
            return
        event = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode("utf-8"))
        )
        await self.stream.input_stream.send(event)

    async def start(self, system_prompt, conversation_history=None):
        """Start the session, optionally replaying conversation history."""
        if not self.client:
            self._initialize_client()

        self.stream = await self.client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
        )
        self.is_active = True
        self.start_time = time.time()

        # Session start
        await self.send_event(json.dumps({
            "event": {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": 1024,
                        "topP": 0.9,
                        "temperature": 0.7,
                    },
                    "turnDetectionConfiguration": {
                        "endpointingSensitivity": "HIGH"
                    },
                }
            }
        }))

        # Prompt start
        await self.send_event(json.dumps({
            "event": {
                "promptStart": {
                    "promptName": self.prompt_name,
                    "textOutputConfiguration": {"mediaType": "text/plain"},
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 24000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": "matthew",
                        "encoding": "base64",
                        "audioType": "SPEECH",
                    },
                }
            }
        }))

        # System prompt
        await self.send_event(json.dumps({
            "event": {
                "contentStart": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name,
                    "type": "TEXT",
                    "interactive": True,
                    "role": "SYSTEM",
                    "textInputConfiguration": {"mediaType": "text/plain"},
                }
            }
        }))
        await self.send_event(json.dumps({
            "event": {
                "textInput": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name,
                    "content": system_prompt,
                }
            }
        }))
        await self.send_event(json.dumps({
            "event": {
                "contentEnd": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name,
                }
            }
        }))

        # Replay conversation history if provided
        if conversation_history:
            history_events = conversation_history.get_history_events(self.prompt_name)
            for event_json_str in history_events:
                await self.send_event(event_json_str)
                await asyncio.sleep(0.01)

    async def start_audio_input(self):
        await self.send_event(json.dumps({
            "event": {
                "contentStart": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name,
                    "type": "AUDIO",
                    "interactive": True,
                    "role": "USER",
                    "audioInputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 16000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "audioType": "SPEECH",
                        "encoding": "base64",
                    },
                }
            }
        }))

    async def send_audio_chunk(self, audio_bytes):
        if not self.is_active:
            return
        blob = base64.b64encode(audio_bytes)
        await self.send_event(json.dumps({
            "event": {
                "audioInput": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name,
                    "content": blob.decode("utf-8"),
                }
            }
        }))

    async def end_audio_input(self):
        await self.send_event(json.dumps({
            "event": {
                "contentEnd": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name,
                }
            }
        }))

    async def end_session(self):
        if not self.is_active:
            return
        self.is_active = False
        try:
            await self.send_event(json.dumps({
                "event": {"promptEnd": {"promptName": self.prompt_name}}
            }))
            await self.send_event(json.dumps({"event": {"sessionEnd": {}}}))
            await self.stream.input_stream.close()
        except Exception:
            pass

    def get_duration(self):
        if not self.start_time:
            return 0
        return time.time() - self.start_time


class NovaSonicTimerTest:
    """
    Manages Nova Sonic 2 sessions with automatic continuation and a live timer.
    Sessions are recycled every ~6 minutes to stay under the 8-minute AWS limit.
    """

    def __init__(self, region="us-east-1"):
        self.region = region
        self.is_active = False
        self.current_session = None
        self.audio_queue = asyncio.Queue()
        self.conversation_history = ConversationHistory()
        self.audio_buffer = AudioBuffer(max_duration_seconds=AUDIO_BUFFER_DURATION_SECONDS)

        # Global timer
        self.global_start_time = None

        # Stats
        self.audio_chunks_sent = 0
        self.audio_chunks_received = 0
        self.total_bytes_sent = 0
        self.total_bytes_received = 0
        self.session_count = 0
        self.transition_count = 0

        self.system_prompt = (
            "You are a friendly assistant. The user and you will engage in a spoken "
            "dialog exchanging the transcripts of a natural real-time conversation. "
            "Keep your responses short, generally two or three sentences for chatty scenarios."
        )

    async def start(self):
        """Start the first session."""
        self.is_active = True
        self.global_start_time = time.time()
        await self._create_new_session(replay_history=False)

    async def _create_new_session(self, replay_history=True):
        """Create a new session, optionally replaying conversation history."""
        self.session_count += 1
        session = NovaSonicSession(region=self.region)

        history = self.conversation_history if replay_history else None
        await session.start(self.system_prompt, conversation_history=history)

        # Start audio input on the new session
        await session.start_audio_input()

        # Start response processing
        session.response_task = asyncio.create_task(
            self._process_responses(session)
        )

        self.current_session = session

    async def _transition_session(self):
        """Seamlessly transition to a new session."""
        self.transition_count += 1
        old_session = self.current_session

        print(f"\n🔄 [Session transition #{self.transition_count}] "
              f"Creating new session (old session ran {old_session.get_duration():.0f}s)...")

        # Start buffering audio
        self.audio_buffer.clear()
        is_buffering = True

        # Create new session with history
        new_session = NovaSonicSession(region=self.region)
        self.session_count += 1

        await new_session.start(self.system_prompt, conversation_history=self.conversation_history)
        await new_session.start_audio_input()

        # Send buffered audio to new session
        for chunk in self.audio_buffer.get_all_chunks():
            await new_session.send_audio_chunk(chunk)

        # Start response processing for new session
        new_session.response_task = asyncio.create_task(
            self._process_responses(new_session)
        )

        # Swap sessions
        self.current_session = new_session

        # Close old session in background
        asyncio.create_task(self._close_session(old_session))

        print(f"✅ [Session transition #{self.transition_count}] "
              f"New session active. Total sessions: {self.session_count}")

    async def _close_session(self, session):
        """Close a session gracefully in the background."""
        session.is_active = False
        if session.response_task and not session.response_task.done():
            session.response_task.cancel()
            try:
                await session.response_task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await session.end_audio_input()
            await session.end_session()
        except Exception:
            pass

    async def send_audio_chunk(self, audio_bytes):
        """Send audio to the current session, handling transitions."""
        if not self.is_active or not self.current_session:
            return

        self.audio_chunks_sent += 1
        self.total_bytes_sent += len(audio_bytes)

        # Buffer audio (always keep a rolling buffer for transitions)
        self.audio_buffer.add_chunk(audio_bytes)

        # Check if we need to transition
        if (self.current_session.get_duration() >= TRANSITION_THRESHOLD_SECONDS
                and self.current_session.is_active):
            await self._transition_session()

        # Send to current session
        if self.current_session and self.current_session.is_active:
            try:
                await self.current_session.send_audio_chunk(audio_bytes)
            except Exception:
                pass

    async def _process_responses(self, session):
        """Process responses from a specific session."""
        try:
            while session.is_active and self.is_active:
                try:
                    output = await session.stream.await_output()
                    result = await output[1].receive()
                except Exception as e:
                    if session.is_active and self.is_active:
                        error_str = str(e)
                        if "timed out" in error_str.lower():
                            print(f"\n⚠️  Session timed out after {session.get_duration():.0f}s — reconnecting...")
                            if session == self.current_session:
                                asyncio.create_task(self._transition_session())
                        elif "ValidationException" not in error_str:
                            print(f"\nSession error: {e}")
                    break

                if not result.value or not result.value.bytes_:
                    continue

                response_data = result.value.bytes_.decode("utf-8")
                try:
                    json_data = json.loads(response_data)
                except json.JSONDecodeError:
                    continue

                if "event" not in json_data:
                    continue

                event_data = json_data["event"]

                # Handle content start
                if "contentStart" in event_data:
                    content_start = event_data["contentStart"]
                    session.role = content_start.get("role")
                    if self.audio_chunks_received == 0 and self.session_count == 1:
                        print(f"\n📡 First response event received from model")
                    if "additionalModelFields" in content_start:
                        try:
                            additional_fields = json.loads(content_start["additionalModelFields"])
                            session.display_assistant_text = (
                                additional_fields.get("generationStage") == "SPECULATIVE"
                            )
                        except json.JSONDecodeError:
                            session.display_assistant_text = False

                # Handle text output
                elif "textOutput" in event_data:
                    text = event_data["textOutput"]["content"]
                    role = event_data["textOutput"].get("role", session.role)

                    # Skip interrupted markers
                    if '{ "interrupted" : true }' in text:
                        continue

                    elapsed = self._get_elapsed()

                    if role == "ASSISTANT" and session.display_assistant_text:
                        print(f"\n[{elapsed}] Assistant: {text}")
                        self.conversation_history.add_message("ASSISTANT", text)
                    elif role == "USER":
                        print(f"\n[{elapsed}] User: {text}")
                        self.conversation_history.add_message("USER", text)

                # Handle audio output
                elif "audioOutput" in event_data:
                    # Only play audio from the current session
                    if session == self.current_session:
                        audio_content = event_data["audioOutput"]["content"]
                        audio_bytes = base64.b64decode(audio_content)
                        self.audio_chunks_received += 1
                        self.total_bytes_received += len(audio_bytes)
                        await self.audio_queue.put(audio_bytes)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            if session.is_active and self.is_active:
                print(f"\nResponse processing error: {e}")

    async def stop(self):
        """Stop everything."""
        self.is_active = False
        if self.current_session:
            await self._close_session(self.current_session)

    def _get_elapsed(self):
        if not self.global_start_time:
            return "00:00:00"
        elapsed = time.time() - self.global_start_time
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    async def display_timer(self):
        """Display a live elapsed timer and session stats."""
        while self.is_active:
            elapsed = self._get_elapsed()
            elapsed_secs = time.time() - self.global_start_time if self.global_start_time else 0
            session_duration = self.current_session.get_duration() if self.current_session else 0

            stats = (
                f"\r⏱  Elapsed: {elapsed} | "
                f"Session: {session_duration:.0f}s (#{self.session_count}) | "
                f"Sent: {self.audio_chunks_sent} ({self.total_bytes_sent / 1024:.0f} KB) | "
                f"Recv: {self.audio_chunks_received} ({self.total_bytes_received / 1024:.0f} KB)"
            )
            sys.stdout.write(stats)
            sys.stdout.flush()

            # Warn as we approach the known degradation window
            if 1380 <= elapsed_secs < 1382:  # ~23 minutes
                print("\n⚠️  Approaching 24-minute mark — watch for audio degradation!")
            elif 1440 <= elapsed_secs < 1442:  # 24 minutes
                print("\n🔴 24 minutes reached — this is where degradation has been reported!")
            elif 1800 <= elapsed_secs < 1802:  # 30 minutes
                print("\n📍 30 minutes reached — still running.")

            await asyncio.sleep(1)


async def main():
    print("=" * 65)
    print("  Nova Sonic 2 — Timer Degradation Test (Session Continuation)")
    print("=" * 65)
    print()
    print("This test streams a live conversation with Nova Sonic 2 while")
    print("tracking elapsed time. Sessions auto-reconnect every ~6 min")
    print("to stay under the 8-min AWS limit.")
    print()
    print(f"  Session transition threshold: {TRANSITION_THRESHOLD_SECONDS}s")
    print(f"  Audio buffer during transition: {AUDIO_BUFFER_DURATION_SECONDS}s")
    print()
    print("AWS Request ID from original report:")
    print("  026a02e1-ba3e-4c55-b070-0ed00d791926")
    print()
    print("Press Enter at any time to stop the session.")
    print("-" * 65)

    # Create client
    nova_client = NovaSonicTimerTest()

    # Start session
    await nova_client.start()
    print("✅ Session started. Speak into your microphone...")
    print()

    # Audio playback task
    async def play_audio():
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=OUTPUT_SAMPLE_RATE,
            output=True,
        )
        try:
            while nova_client.is_active:
                try:
                    audio_data = await asyncio.wait_for(
                        nova_client.audio_queue.get(), timeout=0.1
                    )
                    stream.write(audio_data)
                except asyncio.TimeoutError:
                    continue
        except Exception as e:
            if nova_client.is_active:
                print(f"\nPlayback error: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    # Audio capture task — uses a callback to avoid blocking the event loop
    audio_input_queue = asyncio.Queue()

    def audio_input_callback(in_data, frame_count, time_info, status):
        """PyAudio callback — runs in a separate thread, pushes to queue."""
        if nova_client.is_active and in_data:
            audio_input_queue.put_nowait(in_data)
        return (None, pyaudio.paContinue)

    async def capture_audio():
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=INPUT_SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=audio_input_callback,
        )
        stream.start_stream()
        try:
            while nova_client.is_active:
                try:
                    audio_data = await asyncio.wait_for(
                        audio_input_queue.get(), timeout=0.1
                    )
                    await nova_client.send_audio_chunk(audio_data)
                except asyncio.TimeoutError:
                    continue
        except Exception as e:
            if nova_client.is_active:
                print(f"\nCapture error: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    # Start tasks
    playback_task = asyncio.create_task(play_audio())
    capture_task = asyncio.create_task(capture_audio())
    timer_task = asyncio.create_task(nova_client.display_timer())

    # Wait for user to press Enter
    await asyncio.get_event_loop().run_in_executor(None, input)

    # Stop
    print("\n\nStopping session...")
    nova_client.is_active = False

    tasks = [playback_task, capture_task, timer_task]
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    await nova_client.stop()

    # Print summary
    elapsed = nova_client._get_elapsed()
    print()
    print("=" * 65)
    print("  Session Summary")
    print("=" * 65)
    print(f"  Total Duration:          {elapsed}")
    print(f"  Total Sessions Used:     {nova_client.session_count}")
    print(f"  Session Transitions:     {nova_client.transition_count}")
    print(f"  Audio Chunks Sent:       {nova_client.audio_chunks_sent}")
    print(f"  Audio Chunks Received:   {nova_client.audio_chunks_received}")
    print(f"  Total Bytes Sent:        {nova_client.total_bytes_sent / 1024:.1f} KB")
    print(f"  Total Bytes Received:    {nova_client.total_bytes_received / 1024:.1f} KB")
    print("=" * 65)
    print("Session ended.")


if __name__ == "__main__":
    asyncio.run(main())
