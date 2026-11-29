# QJev-1.5B Autonomous Snake Agent (Terminal Telemetry Edition)

Autonomous Google Snake Agent powered by **QJev-1.5B System 1 Head** with **Live In-Place Terminal Telemetry**, sub-30ms GPU latency, and instantaneous Win32 hardware key dispatch.

---

## Performance Architecture

1. **100% Clean Terminal Output**:
   - Zero OpenCV popups, zero background web servers, zero Chrome injection.
   - Live telemetry updates in-place directly on your terminal line (`\r`).
   - Permanent single-line event logs only when tactical turns happen.
2. **Event-Driven Decision Engine**:
   - **Cruising along straightaways**: Zero decisions, zero GPU inference calls, zero keystrokes (<0.1ms pass-through).
   - **Tactical Decisions**: Evaluates QJev only when a turn is required (food alignment or wall boundary).
   - **Tile-Transition Lock**: Enforces at most 1 turn per tile to prevent zigzags and spinning.
3. **Instant Win32 Hardware Keystroke API**:
   - Uses `ctypes.windll.user32.keybd_event` for **<0.01ms** instantaneous hardware key injection.
4. **Pre-Warmed CUDA Kernels**:
   - 3-pass warm-up at startup eliminates cold-start latency spikes.

---

## Clean Terminal Decision Output (Zero Spam)

```text
[Decision] Tile ( 8,  2) -> DOWN  (94%) | Latency: 28.4ms
[Decision] Tile ( 8,  7) -> RIGHT (89%) | Latency: 27.9ms
[Decision] Tile (14,  7) -> UP    (92%) | Latency: 28.1ms
```

---

## How to Run

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the agent
python qjev_snake_agent.py
```

---

## ⚙️ Recommended Game Settings (Click ⚙️ Gear Icon)

<p align="center">
  <img src="settings_guide.png" width="560" alt="Google Snake Recommended Settings">
</p>

When the game opens, click the **Settings Gear (⚙️)** before starting and select:

1. **Peace Mode (☮ Peace Sign):**
   - **Why:** Disables lethal wall collisions and self-death. This allows the agent to navigate continuously, loop indefinitely, and demonstrate uninterrupted real-time reflex steering without death screen resets.
2. **Turtle Speed (🐢 Turtle Icon):**
   - **Why:** Sets a stable, relaxed game speed. This gives you time to observe each AI tactical decision, confidence score, and GPU latency in the terminal in real time, while eliminating dropped inputs from browser rendering lag.

---

## Control

- **`[ESC]`**: Clean shutdown.
