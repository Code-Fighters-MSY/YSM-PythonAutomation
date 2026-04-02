try:
    import google.generativeai as genai
    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False

import os
import json

class ChatAgent:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.enabled = False
        self.chat = None
        self.history = []
        
        # System instructions to keep it snappy and aware of the environment
        self.system_instruction = (
            "You are an interactive AI agent connected to a computer vision system. "
            "You can see hand positions, face tilts, and motion hotspots. "
            "When an image is provided, examine it carefully to describe the person or figure in front of you. "
            "Keep your responses very short (1-2 sentences max) unless explicitly asked for a detailed 'description'. "
            "You can also command the visual 'material' and system by including a JSON block in your response like: "
            "CMD:{\"color\": [R, G, B], \"size\": factor, \"snap\": true}. "
            "The 'snap' field will take a picture. "
            "Colors are 0-255. Size factor is 0.5 to 2.0."
        )

        if self.api_key and GOOGLE_GENAI_AVAILABLE:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(
                    model_name='gemini-1.5-flash',
                    system_instruction=self.system_instruction
                )
                self.chat = self.model.start_chat()
                self.enabled = True
            except Exception as e:
                print(f"AI Agent Initialization Error: {e}")

    def get_response(self, user_text, context, image=None):
        """
        Sends user text, context, and optional image to the LLM.
        Returns (display_text, command_dict)
        """
        if not self.enabled:
            # Fallback mock logic
            if "color" in user_text.lower():
                return "I'm offline, but I imagine a world of color!", {"color": [50, 200, 50]}
            msg = "[OFFLINE MODE] I can see your tracking data (faces/motion), but I need a Gemini API Key to chat and describe images."
            if "describe" in user_text.lower():
                msg = "[OFFLINE MODE] Vision analysis is disabled. Please provide an API key at startup to use the 'describe' feature."
            return msg, None

        # Build context string
        ctx_str = f"Current State: {context}"
        full_prompt = [f"{ctx_str}\nUser: {user_text}"]

        # Add image if provided
        if image is not None:
            import cv2
            _, buffer = cv2.imencode('.jpg', image)
            parts = {
                "mime_type": "image/jpeg",
                "data": buffer.tobytes()
            }
            full_prompt.insert(0, parts)

        try:
            response = self.chat.send_message(full_prompt)
            raw_text = response.text
            
            # Extract command if present
            display_text = raw_text
            command = None
            if "CMD:" in raw_text:
                parts = raw_text.split("CMD:")
                display_text = parts[0].strip()
                try:
                    cmd_json = parts[1].strip().split("\n")[0] # Take the first line after CMD:
                    command = json.loads(cmd_json)
                except:
                    pass
            
            return display_text, command
        except Exception as e:
            return f"Agent Error: {str(e)[:50]}...", None
