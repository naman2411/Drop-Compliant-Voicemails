# Intelligent Voicemail Dropper

**An intent-aware answering machine detection engine that fuses Deepgram (WebSocket) with Spectral Signal Processing to mimic human intuition.**

---

## 🧐 The Problem: "Dumb" Detection
Traditional answering machine detectors are rigid—they simply wait for a fixed 2 seconds of silence. This leads to two major failures:
1.  **Inefficiency:** Recording seconds of dead air after a clear "Goodbye."
2.  **Interruptions:** Rudely cutting off users who pause to think ("I will call you back, but...").

## 💡 The Solution: Traffic Light Logic
I built a real-time decision engine that categorizes conversation state into three "lights" based on user intent. **Crucially, this logic only engages once a silence period begins (200ms). If any speech breaks the silence, the timer performs a Hard Reset to zero.**

### 🟢 Green Light (Fast Drop)
* **Trigger:** Terminal phrases like *"Goodbye," "Hang up,"* or *"Leave a message."*
* **Behavior:** The patience threshold drops to just **0.6 seconds**. This aggressively cuts costs by ending finished calls instantly.
* **Safety:** The "Silence Reset" is vital here. If a user says "Goodbye" but adds "...wait!" the system detects the break in silence and resets the drop timer immediately.

### 🔴 Red Light (High Patience)
* **Trigger:** Connector words like *"but," "and,"* or *"if."*
* **Behavior:** The system extends the timeout to **1.8 seconds**. This ensures we capture the complete thought without interrupting a user who is pausing to think.

### 🟡 Yellow Light (Standard)
* **Trigger:** Neutral sentences (e.g., *"I am not available"*).
* **Behavior:** Defaults to a standard **1.2-second** safety wait.
## 🚀 Setup & Usage

### 1. Prerequisites
* **Python 3.8** or higher is required.
* You need a valid **Deepgram API Key**.

### 2. Installation
Install the dependencies:
```bash
pip install numpy scipy deepgram-sdk
```
### 3. Set API Key
You must set your Deepgram API key as an environment variable before running the script.

**Windows (PowerShell):**
```powershell
$env:DEEPGRAM_API_KEY="your_actual_api_key_here"
```
### 4. Run the Engine
Make sure you have a folder named `audio_files` containing your `.wav` files, then run:

```bash
python code.py
