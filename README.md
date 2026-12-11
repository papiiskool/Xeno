# Xeno

A lightweight desktop AI assistant with a translucent UI, voice recognition, long-term memory, and a built-in planner.

It uses a local model (the Logic Node) to handle routing, simple questions, calendar math, web search, and planner updates for free, and only calls your cloud API key when a prompt actually needs heavy thinking.

Works on Windows, macOS, and Linux. You just need a PC with around 8GB of free RAM/VRAM to run the local Logic Node.

## How to Run

1. Install Python 3.11+ and Ollama.
2. Pull the local Logic Node model via ollama. For the model used in test : "`ollama pull qwen2.5:7b`" (requires 8gb ram free)
   
3. Download this repo, open a terminal inside the folder, and install the packages or simply install the compiled executable:
   `pip install -r requirements.txt`
4. Run Xeno:
   `python Xeno.py`

On first launch, Xeno creates its own local databases and config file automatically. Click the gear icon (`⚙`) to add your API key (Gemini, OpenAI, Groq, xAI, OpenRouter, DeepInfra, or local Ollama), pin your main model, and enroll your voiceprint.

## License
Personal, non-commercial use only. See `LICENSE`.
