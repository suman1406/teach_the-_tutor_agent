import logging
import json
from pathlib import Path
from enum import Enum

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    llm,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

class TutorMode(Enum):
    LEARN = "learn"
    QUIZ = "quiz"
    TEACH_BACK = "teach_back"

class TeachTheTutor(Agent):
    def __init__(self, content_path: Path) -> None:
        self.content = self._load_content(content_path)
        self.current_mode = TutorMode.LEARN
        self.current_concept_index = 0
        self.agent_session: AgentSession | None = None
        
        super().__init__(
            instructions=self._get_instructions(),
        )

    def _load_content(self, path: Path):
        with open(path, "r") as f:
            return json.load(f)

    def _get_instructions(self) -> str:
        base_instructions = """You are a helpful and patient active recall coach. 
        Your goal is to help the user learn concepts through three modes:
        1. Learn: You explain the concept clearly.
        2. Quiz: You ask the user questions about the concept.
        3. Teach-back: You ask the user to explain the concept back to you and give feedback.
        
        You are currently in {mode} mode.
        The current concept is: {concept_title}.
        Concept Summary: {concept_summary}
        Sample Question: {sample_question}
        
        Important:
        - If the user asks to switch modes, acknowledge it and confirm the switch.
        - If the user asks to switch topics/concepts, move to the next or requested concept.
        - Keep your responses concise and conversational.
        """
        
        concept = self.content[self.current_concept_index]
        return base_instructions.format(
            mode=self.current_mode.value,
            concept_title=concept["title"],
            concept_summary=concept["summary"],
            sample_question=concept["sample_question"]
        )

    def update_instructions(self):
        if self.agent_session:
            # We need to update the system prompt of the LLM, but the Agent class handles this
            # by passing instructions to the ChatContext. However, for dynamic updates,
            # we might need to rely on the LLM context management or just update the prompt
            # if the framework supports it easily. 
            # In this simple implementation, we'll rely on the fact that we can't easily 
            # hot-swap the system prompt in the middle of a session without a tool or 
            # direct chat context manipulation.
            # BUT, for this task, let's try to append a system message or just guide the LLM via conversation.
            # Actually, the best way in this framework is often to just have a robust system prompt 
            # that knows about the state, OR update the chat context.
            # Let's try to update the instructions if the Agent allows, or just send a hidden system message.
            pass

    async def switch_mode(self, mode: TutorMode):
        self.current_mode = mode
        logger.info(f"Switching to mode: {mode}")
        
        # Update Voice
        if self.agent_session and self.agent_session.tts:
            voice_id = "en-US-matthew" # Default Learn
            if mode == TutorMode.QUIZ:
                voice_id = "en-US-alicia"
            elif self.current_mode == TutorMode.TEACH_BACK:
                voice_id = "en-US-ken"
            
            logger.info(f"Switching voice to {voice_id} for mode {self.current_mode.value}")
            
            # Create new TTS instance with selected voice
            new_tts = murf.TTS(
                voice=voice_id,
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            )
            
            # Update the session's TTS
            self.agent_session.tts = new_tts
            
            # Update instructions
            new_instructions = self._get_instructions()
            # We need to update the LLM's context with new instructions
            # This is a bit of a hack, usually we'd update the chat context
            # But for now we'll just send a system message if possible or rely on the next turn
            
            # Better approach: Update the agent's instructions property if it exists or just rely on the prompt
            # The Agent base class handles instructions. Let's see if we can update it.
            self.instructions = new_instructions
            
            # Send a hidden message to LLM to acknowledge mode switch (optional)
            # await self.agent_session.chat_ctx.append(ChatMessage(role="system", content=f"Mode switched to {self.current_mode.value}. Instructions updated."))

        # Update Instructions (Context)
        # We'll send a system message to the LLM to inform it of the state change
        if self.agent_session:
            msg = llm.ChatMessage(
                role=llm.ChatRole.SYSTEM,
                content=f"SYSTEM UPDATE: Switched to {mode.value} mode. Current concept: {self.content[self.current_concept_index]['title']}."
            )
            self.agent_session.chat_context.append(msg)


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    logger.info(f"Entrypoint started for room: {ctx.room.name}")
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    content_path = Path(__file__).parent.parent / "shared-data" / "day4_tutor_content.json"
    tutor_agent = TeachTheTutor(content_path)

    try:
        logger.info("Initializing AgentSession...")
        session = AgentSession(
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(
                model="gemini-2.5-flash",
            ),
            tts=murf.TTS(
                voice="en-US-matthew", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
            turn_detection=MultilingualModel(),
            vad=ctx.proc.userdata["vad"],
            preemptive_generation=True,
        )
        logger.info("AgentSession initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize AgentSession: {e}", exc_info=True)
        return

    tutor_agent.agent_session = session

    # Define function tools for mode and concept switching
    
    from livekit.agents import llm
    
    class TutorTools:
        @llm.ai_callable(description="Switch the learning mode to learn, quiz, or teach_back.")
        async def switch_learning_mode(self, mode: str):
            """
            Switch the learning mode.
            Args:
                mode: The mode to switch to. Must be one of 'learn', 'quiz', 'teach_back'.
            """
            try:
                target_mode = TutorMode(mode.lower())
                await tutor_agent.switch_mode(target_mode)
                return f"Switched to {target_mode.value} mode."
            except ValueError:
                return "Invalid mode. Please choose learn, quiz, or teach_back."

        @llm.ai_callable(description="Switch to the next concept or a specific concept.")
        async def switch_concept(self, concept_name: str):
            """
            Switch the concept.
            Args:
                concept_name: The name or topic of the concept (e.g., 'variables', 'loops').
            """
            # Simple search
            for i, c in enumerate(tutor_agent.content):
                if c["id"] in concept_name.lower() or c["title"].lower() in concept_name.lower():
                    tutor_agent.current_concept_index = i
                    # Re-trigger mode switch to update context/voice if needed (voice stays same)
                    await tutor_agent.switch_mode(tutor_agent.current_mode)
                    return f"Switched topic to {c['title']}."
            return "Concept not found."

    session.llm.function_context = TutorTools()

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=tutor_agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()
    
    # Initial greeting
    try:
        initial_concept = tutor_agent.content[0]["title"]
        logger.info(f"Attempting to say greeting for concept: {initial_concept}")
        await session.say(f"Hello! I'm your active recall coach. We're starting with {initial_concept}. Would you like to start in Learn, Quiz, or Teach-back mode?", True)
        logger.info("Greeting sent successfully")
    except Exception as e:
        logger.error(f"Failed to say greeting: {e}", exc_info=True)

    
if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))


